"""Collect basis-native labels from molecular PySCF and GPU4PySCF calculations."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np

from . import all_electron as ae
from .archive import SpinDensity, Step, Trace

BASIS = "gth-tzvp"
PSEUDO = "gth-pbe"
XC = "PBE"
GRID_LEVEL = 3
CONV_TOL = 1e-10
DENSITY_RESIDUAL_TOL = 1e-4
DIIS_MAX_CYCLE = 100
NEWTON_MAX_CYCLE = 50
DENSITY_PROJECTIONS = ("charge", "field_preserving")
RECOVERY_SMEARING_WIDTHS = (0.02, 0.005, 0.001)
RECOVERY_SMEARING_MAX_CYCLE = 65


def _array_module(array):
    if isinstance(array, np.ndarray):
        return np
    import cupy

    return cupy


def _host(array):
    return np.asarray(array) if not hasattr(array, "get") else array.get()


def _validate_device(device, all_electron):
    if device not in ("cpu", "gpu"):
        raise ValueError(f"Unknown device {device!r}. Choose cpu or gpu.")
    if device == "cpu" and not all_electron:
        raise ValueError("CPU trace generation requires --all-electron. Use --device gpu for GTH.")


def _spin_matrices(matrix, restricted):
    if restricted:
        return np.stack((matrix * 0.5, matrix * 0.5))
    return matrix


def _factors(coefficients, occupations, restricted):
    if restricted:
        occupied = occupations > 0
        factor = coefficients[:, occupied] * np.sqrt(occupations[occupied] * 0.5)
        return SpinDensity(factor, factor)

    factors = []
    for coeff, occ in zip(coefficients, occupations, strict=True):
        occupied = occ > 0
        factors.append(coeff[:, occupied] * np.sqrt(occ[occupied]))
    return SpinDensity(*factors)


def _broken_symmetry_guess(mol, overlap):
    """Seed a stretched H2 singlet with opposite spins on opposite atoms."""
    if mol.elements != ["H", "H"] or mol.nelec != (1, 1):
        raise ValueError("The broken-symmetry guess supports neutral singlet H2")
    ao_starts = mol.aoslice_by_atom()[:, 2]
    guess = np.zeros((2, mol.nao, mol.nao))
    guess[[0, 1], ao_starts, ao_starts] = 1.0 / overlap[ao_starts, ao_starts]
    return guess


def _solver_density(spin_density, n_ao, restricted, xp):
    density_in = xp.asarray(spin_density.matrices(n_ao))
    return density_in.sum(axis=0) if restricted else density_in


def _raw_solve(mf, hcore, overlap, orthogonalizer, density_in, potential=None):
    if potential is None:
        potential = mf.get_veff(mf.mol, dm=density_in)
    fock = hcore + potential
    eigenvalues, coefficients = mf.eig(fock, overlap, x=orthogonalizer)
    occupations = mf.get_occ(eigenvalues, coefficients)
    return fock, eigenvalues, coefficients, occupations


def _density_residual(mf, hcore, overlap, orthogonalizer, density, restricted):
    xp = _array_module(overlap)
    _, _, coeff, occ = _raw_solve(mf, hcore, overlap, orthogonalizer, density)
    delta_s = (mf.make_rdm1(coeff, occ) - density) @ overlap
    # The squared orthonormal AO norm is sum_spin Tr[(delta_D @ S)^2].
    squared_norm = xp.sum(delta_s * delta_s.swapaxes(-2, -1))
    if restricted:
        squared_norm *= 0.5  # Two equal channels each carry half the density.
    return float(xp.sqrt(xp.maximum(squared_norm, 0)))


def _make_step(
    mf, hcore, overlap, orthogonalizer, spin_density, index, restricted, save_fock, potential=None
):
    xp = _array_module(overlap)
    n_ao = mf.mol.nao
    density_in = _solver_density(spin_density, n_ao, restricted, xp)
    fock, eigenvalues, coefficients, occupations = _raw_solve(
        mf, hcore, overlap, orthogonalizer, density_in, potential
    )
    occupied_sums = _host(xp.sum(eigenvalues * occupations, axis=-1))
    if restricted:
        band_energy = np.repeat(0.5 * occupied_sums, 2)
        fock_by_spin = xp.stack((fock, fock))
    else:
        band_energy = occupied_sums
        fock_by_spin = fock

    density_out = _factors(_host(coefficients), _host(occupations), restricted)
    dm_out = xp.asarray(density_out.matrices(n_ao))
    counts = _host(xp.einsum("sij,ji->s", dm_out, overlap))
    band_trace = _host(xp.einsum("sij,sji->s", dm_out, fock_by_spin))
    if not np.allclose(counts, mf.mol.nelec, rtol=0, atol=1e-7):
        raise RuntimeError(f"Spin electron count check failed at SCF step {index}")
    if not np.allclose(band_trace, band_energy, rtol=0, atol=1e-7):
        raise RuntimeError(f"Raw-Fock band sum check failed at SCF step {index}")
    return Step(
        index,
        spin_density,
        density_out,
        band_energy,
        _host(fock_by_spin) if save_fock else None,
    )


def _resolve_projection(density_projection, *, all_electron, gaussian_coefficients=True):
    """Choose the reference-specific fit only when Gaussian labels are enabled."""
    if density_projection is None:
        return "field_preserving" if all_electron and gaussian_coefficients else "charge"
    if density_projection not in DENSITY_PROJECTIONS:
        raise ValueError(
            f"Unknown density_projection {density_projection!r}, expected one of {DENSITY_PROJECTIONS}"
        )
    if not gaussian_coefficients and density_projection != "charge":
        raise ValueError("field_preserving density projection requires Gaussian coefficients")
    return density_projection


def _validate_limits(label_every, max_cycle, newton_max_cycle, recover=False):
    if label_every < 1 or max_cycle < 1:
        raise ValueError("label_every and max_cycle must be positive")
    if newton_max_cycle < 0:
        raise ValueError("newton_max_cycle must be nonnegative")
    if recover and not newton_max_cycle:
        raise ValueError("Recovery requires a positive Newton cycle budget")


def _converged(solver, residual):
    return bool(solver.converged and residual <= DENSITY_RESIDUAL_TOL)


@dataclass
class _NewtonRun:
    solver: object
    residual: float
    cycles: int
    inputs: list[tuple[int, SpinDensity]]


def _run_newton(
    mf,
    restricted,
    coeff,
    occ,
    *,
    hcore,
    overlap,
    orthogonalizer,
    max_cycle,
    offset,
    label_every,
    conv_tol_grad=None,
):
    inputs = []
    macrocycles = 0
    next_input = _factors(_host(coeff), _host(occ), restricted)

    def capture(state):
        nonlocal macrocycles, next_input
        macro = state["imacro"] + 1
        if macro == macrocycles:
            return  # GPU4PySCF repeats the last callback after the loop.
        index = offset + macro
        if (index - 1) % label_every == 0:
            inputs.append((index, next_input))
        # dm_last can come from inside the augmented Hessian solve.
        next_input = _factors(_host(state["mo_coeff"]), _host(state["mo_occ"]), restricted)
        macrocycles = macro

    newton = mf.newton()
    newton.max_cycle = max_cycle
    newton.callback = capture
    if conv_tol_grad is not None:
        newton.conv_tol_grad = conv_tol_grad
    newton.kernel(coeff, occ)
    if not np.isfinite(newton.e_tot):
        raise RuntimeError("Newton returned a non-finite total energy")
    residual = _density_residual(mf, hcore, overlap, orthogonalizer, newton.make_rdm1(), restricted)
    return _NewtonRun(newton, residual, macrocycles, inputs)


def _recover(
    mf, restricted, failed_density, *, hcore, overlap, orthogonalizer, max_cycle, offset, label_every
):
    xp = _array_module(overlap)
    if xp is np:
        from pyscf.scf.smearing import smearing
    else:
        from gpu4pyscf.scf.smearing import smearing

    attempts = []

    def dense_seed(density):
        # Diagonalizing -S D S in the AO metric orders the natural orbitals
        # by decreasing occupation. Fill the requested integer populations.
        order, coeff = mf.eig(-overlap @ density @ overlap, overlap, x=orthogonalizer)
        return coeff, mf.get_occ(order, coeff)

    def try_newton(method, seed):
        info = {"method": method}
        attempts.append(info)
        try:
            coeff, occ = seed()
            trial = _run_newton(
                mf,
                restricted,
                coeff,
                occ,
                hcore=hcore,
                overlap=overlap,
                orthogonalizer=orthogonalizer,
                max_cycle=max_cycle,
                offset=offset,
                label_every=label_every,
                conv_tol_grad=2e-6,
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            info["error"] = f"{type(error).__name__}: {error}"
            return None
        passed = _converged(trial.solver, trial.residual)
        info.update(
            cycles=trial.cycles,
            solver_converged=bool(trial.solver.converged),
            terminal_density_residual=trial.residual if np.isfinite(trial.residual) else None,
            converged=passed,
        )
        return trial if passed else None

    result = try_newton(
        "aufbau_restart",
        lambda: _raw_solve(mf, hcore, overlap, orthogonalizer, failed_density)[2:],
    )
    if result is not None:
        return result, attempts

    warmed_density = None
    last_converged = None
    density = failed_density
    for width in RECOVERY_SMEARING_WIDTHS:
        info = {"method": "smearing", "width_ha": width}
        attempts.append(info)
        try:
            warm_start = _make_solver(
                mf.mol,
                restricted,
                density_fit=getattr(mf, "with_df", None) is not None,
                device="cpu" if xp is np else "gpu",
            )
            smeared = smearing(warm_start, sigma=width, fix_spin=True)
            smeared.max_cycle = RECOVERY_SMEARING_MAX_CYCLE
            smeared.kernel(dm0=density)
            candidate = smeared.make_rdm1()
            counts = _host(xp.einsum("...ij,ji->...", candidate, overlap))
            if restricted:
                counts = np.repeat(0.5 * counts, 2)
            if not np.isfinite(smeared.e_tot) or not np.allclose(counts, mf.mol.nelec, atol=1e-6, rtol=0):
                raise RuntimeError("Smearing returned an invalid energy or spin population")
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            info["error"] = f"{type(error).__name__}: {error}"
            break
        info.update(cycles=smeared.cycles, solver_converged=bool(smeared.converged))
        density = warmed_density = candidate
        if smeared.converged:
            last_converged = candidate

    if warmed_density is not None:
        result = try_newton("annealed_restart", lambda: dense_seed(warmed_density))
    if result is None and last_converged is not None and last_converged is not warmed_density:
        result = try_newton("last_converged_smearing_restart", lambda: dense_seed(last_converged))
    return result, attempts


def _reference_level(all_electron, basis):
    if all_electron:
        return ae.basis_name(basis), None
    if basis not in (None, BASIS):
        raise ValueError("Use --all-electron (all_electron=True) to select an orbital basis")
    return BASIS, PSEUDO


def _make_molecule(atoms, charge, spin, verbose, *, basis=BASIS, pseudo=PSEUDO, device="gpu"):
    from pyscf import gto

    if device == "gpu":
        try:
            import cupy as cp
        except (ImportError, OSError) as error:
            raise RuntimeError(
                f"GPU4PySCF could not load. Check the CUDA setup in README.md. {error}"
            ) from error
        if not cp.cuda.is_available():
            raise RuntimeError("GPU4PySCF requires a working CUDA device")

    return gto.M(
        atom=atoms,
        unit="Angstrom",
        charge=charge,
        spin=spin,
        basis=ae.orbital_basis(basis, atoms),
        pseudo=pseudo,
        verbose=verbose,
    )


def run_scf(
    atoms: list[tuple[str, tuple[float, float, float]]],
    *,
    charge: int = 0,
    spin: int = 0,
    mode: str = "auto",
    broken_symmetry: bool = False,
    fragments: list[tuple[int, int]] | None = None,
    label_every: int = 1,
    max_cycle: int = DIIS_MAX_CYCLE,
    newton_max_cycle: int = NEWTON_MAX_CYCLE,
    recover: bool = False,
    density_fit: bool = True,
    all_electron: bool = False,
    device: str = "gpu",
    basis: str | None = None,
    on_terminal=None,
    gaussian_coefficients: bool = True,
    density_projection: str | None = None,
    save_fock: bool = False,
    verbose: int = 0,
) -> Trace:
    """Label one molecule. Optional on_terminal(trace, solver) runs on the live solver."""
    _validate_device(device, all_electron)
    density_projection = _resolve_projection(
        density_projection, all_electron=all_electron, gaussian_coefficients=gaussian_coefficients
    )
    if mode not in {"auto", "rks", "uks"}:
        raise ValueError(f"Unknown reference mode {mode!r}")
    _validate_limits(label_every, max_cycle, newton_max_cycle, recover)
    if fragments is not None and (broken_symmetry or mode == "rks"):
        raise ValueError("Fragment guesses require UKS and a single guess specification")
    restricted = mode == "rks" or (mode == "auto" and spin == 0 and not broken_symmetry and fragments is None)
    if restricted and (spin != 0 or broken_symmetry):
        raise ValueError("RKS requires zero spin and a spin-symmetric initial guess")
    basis, pseudo = _reference_level(all_electron, basis)
    mol = _make_molecule(atoms, charge, spin, verbose, basis=basis, pseudo=pseudo, device=device)
    mf = _make_solver(mol, restricted, density_fit=density_fit, device=device)
    guess = _broken_symmetry_guess(mol, _host(mf.get_ovlp())) if broken_symmetry else None
    guess_name = "broken_symmetry" if broken_symmetry else None
    if fragments is not None:
        from .fragments import fragment_density

        guess = fragment_density(mol, fragments, basis=basis, pseudo=pseudo)
        guess_name = "atomic_fragments"
    trace, _ = _run_reference(
        mf,
        restricted,
        guess=guess,
        guess_name=guess_name,
        basis=basis,
        pseudo=pseudo,
        device=device,
        on_terminal=on_terminal,
        label_every=label_every,
        max_cycle=max_cycle,
        newton_max_cycle=newton_max_cycle,
        save_fock=save_fock,
        recover=recover,
        gaussian_coefficients=gaussian_coefficients,
        density_projection=density_projection,
    )
    if fragments is not None:
        trace.metadata["fragment_charge_and_spin"] = [list(pair) for pair in fragments]
    return trace


def _make_solver(mol, restricted, *, density_fit=True, device="gpu"):
    if device == "cpu":
        from pyscf.dft import rks, uks
    else:
        try:
            from gpu4pyscf.dft import rks, uks
        except (ImportError, OSError) as error:
            raise RuntimeError(
                f"GPU4PySCF could not load. Check the CUDA setup in README.md. {error}"
            ) from error
    mf = rks.RKS(mol, xc=XC) if restricted else uks.UKS(mol, xc=XC)
    if density_fit:
        mf = mf.density_fit() if mol._pseudo else mf.density_fit(auxbasis=ae.AUXBASIS)
    mf.chkfile = None
    mf.grids.level = GRID_LEVEL
    mf.conv_tol = CONV_TOL
    if device == "cpu":
        # Match GPU4PySCF without level shifting. Do not replace the converged
        # DIIS state with an extra unmixed update before our residual check.
        mf.conv_check = False
    return mf


def _run_reference(
    mf,
    restricted,
    *,
    label_every,
    max_cycle,
    newton_max_cycle,
    basis,
    pseudo,
    density_projection,
    device,
    on_terminal=None,
    save_fock,
    guess=None,
    guess_name=None,
    recover=False,
    gaussian_coefficients=True,
):
    import pyscf
    from pyscf.data.elements import charge as atomic_number

    versions = {"scf-traces": version("scf-traces"), "pyscf": pyscf.__version__}
    if device == "gpu":
        import cupy as xp
        import gpu4pyscf

        versions.update(
            gpu4pyscf=gpu4pyscf.__version__,
            cupy=xp.__version__,
            cuda_runtime=xp.cuda.runtime.runtimeGetVersion(),
        )
    else:
        xp = np
        from pyscf import lib

        versions["numpy"] = np.__version__
    mol = mf.mol
    mf.max_cycle = max_cycle
    inputs = []
    previous_factors = None
    orthogonalizer = None
    hcore = None
    cache = None

    def capture(state):
        nonlocal previous_factors, orthogonalizer, hcore
        cycle = state["cycle"]
        if cycle == 0:
            orthogonalizer = state["x_orth"]
            hcore = state["h1e"]
        if cycle % label_every == 0:
            if cache is not None:
                cache.save(cycle + 1, state["dm_last"])
            matrix = _spin_matrices(_host(state["dm_last"]), restricted)
            if previous_factors is not None and np.allclose(
                previous_factors.matrices(mol.nao), matrix, rtol=0, atol=1e-12
            ):
                density = previous_factors
            else:
                density = SpinDensity.pack(matrix)
            inputs.append((cycle + 1, density))
        previous_factors = _factors(_host(state["mo_coeff"]), _host(state["mo_occ"]), restricted)

    mf.callback = capture
    overlap = mf.get_ovlp()
    if device == "cpu" and guess is None:
        guess = ae.atomic_minao(mol, restricted)
    elif device == "gpu" and isinstance(guess, np.ndarray):
        guess = xp.asarray(guess)
    if device == "cpu" and getattr(mf, "with_df", None) is not None:
        # Cache the three-center integrals for both SCF and label replay when
        # they fit in the PySCF memory budget. Otherwise use direct DF-J.
        from pyscf import df

        from .cpu_projection import CPUFields

        naux = df.addons.make_auxmol(mol, mf.with_df.auxbasis).nao
        storage_mb = 8 * naux * mol.nao * (mol.nao + 1) / 2e6
        if storage_mb < 0.75 * (mf.max_memory - lib.current_memory()[0]):
            mf.with_df.build()
        if not mf.direct_scf:
            cache = CPUFields(mf, restricted, gaussian_coefficients)
    with cache.during_scf() if cache is not None else nullcontext():
        mf.kernel(dm0=guess)
    cached = cache.saved if cache is not None else {}
    cache = None
    n_cached = len(cached)
    if not inputs or mf.mo_coeff is None:
        raise RuntimeError("The reference solver produced no SCF trajectory")

    terminal = mf
    diis_cycles = mf.cycles
    newton_cycles = 0
    newton_error = None
    recovery_cycles = 0
    recovery_attempts = []
    terminal_residual = _density_residual(mf, hcore, overlap, orthogonalizer, mf.make_rdm1(), restricted)
    newton_controls = dict(
        hcore=hcore,
        overlap=overlap,
        orthogonalizer=orthogonalizer,
        label_every=label_every,
        max_cycle=newton_max_cycle,
    )
    if newton_max_cycle and not _converged(mf, terminal_residual):
        try:
            # Step 1 always records the original MINAO or explicit spin guess.
            initial_density = _solver_density(inputs[0][1], mol.nao, restricted, xp)
            _, _, coeff, occ = _raw_solve(mf, hcore, overlap, orthogonalizer, initial_density)
            trial = _run_newton(mf, restricted, coeff, occ, offset=diis_cycles, **newton_controls)
        except (RuntimeError, np.linalg.LinAlgError) as error:
            newton_error = f"{type(error).__name__}: {error}"
        else:
            terminal = trial.solver
            terminal_residual = trial.residual
            newton_cycles = trial.cycles
            inputs.extend(trial.inputs)

    if recover and not _converged(terminal, terminal_residual):
        trial, recovery_attempts = _recover(
            mf,
            restricted,
            terminal.make_rdm1(),
            offset=diis_cycles + newton_cycles,
            **newton_controls,
        )
        if trial is not None:
            terminal = trial.solver
            terminal_residual = trial.residual
            recovery_cycles = trial.cycles
            inputs.extend(trial.inputs)

    projector = None
    if gaussian_coefficients:
        if device == "cpu":
            from .cpu_projection import CPUGaussianProjection as GaussianProjection
        else:
            from .gaussian import GaussianProjection

        projector = GaussianProjection(mf, restricted)
    steps = []
    captured = []
    for index, density in inputs:
        potential, fields = cached.pop(index, (None, None))
        if potential is None and projector is not None:
            fields = projector.capture()
        with fields.during_solve() if fields is not None and potential is None else nullcontext():
            step = _make_step(
                mf, hcore, overlap, orthogonalizer, density, index, restricted, save_fock, potential
            )
        steps.append(step)
        if fields is not None:
            captured.append((step.index, fields))
            if len(captured) >= projector.batch_size:
                projector.reduce(captured)
                captured.clear()
    if captured:
        projector.reduce(captured)
        captured.clear()
    trace = Trace(
        metadata={
            "basis": basis,
            "pseudopotential": pseudo,
            "xc": XC,
            "coordinates_unit": "bohr",
            "energies_unit": "hartree",
            "ao_labels": mol.ao_labels(),
            "valence_charges": mol.atom_charges().tolist(),
            "charge": mol.charge,
            "spin": mol.spin,
            "spin_electrons": list(mol.nelec),
            "mode": "rks" if restricted else "uks",
            "initial_guess": guess_name or mf.init_guess,
            "grid_level": mf.grids.level,
            "conv_tol_ha": mf.conv_tol,
            "density_residual_tol": DENSITY_RESIDUAL_TOL,
            "max_cycle": max_cycle,
            "newton_max_cycle": newton_max_cycle,
            "label_every": label_every,
            "scf_cycles": diis_cycles + newton_cycles + recovery_cycles,
            "diis_cycles": diis_cycles,
            "newton_cycles": newton_cycles,
            "newton_error": newton_error,
            "solver_converged": bool(terminal.converged),
            "terminal_density_residual": terminal_residual if np.isfinite(terminal_residual) else None,
            "converged": _converged(terminal, terminal_residual),
            "versions": versions,
            "device": device,
        },
        atomic_numbers=np.asarray([atomic_number(symbol) for symbol in mol.elements], dtype=np.int64),
        coordinates_bohr=mol.atom_coords(),
        overlap=_host(overlap),
        steps=steps,
        final_density=_factors(_host(terminal.mo_coeff), _host(terminal.mo_occ), restricted),
        total_energy_ha=float(terminal.e_tot),
    )
    if pseudo is None:
        trace.metadata.update(all_electron=True, **ae.provenance(basis))
    if device == "cpu":
        trace.metadata.update(cached_potential_steps=n_cached, cpu_threads=lib.num_threads())
    if projector is not None:
        trace.gaussian, trace.metadata["gaussian_projection"] = projector.finish(
            steps, trace.final_density, density_projection=density_projection
        )
    fitting = getattr(mf, "with_df", None)
    trace.metadata["density_fit"] = fitting is not None
    if fitting is not None:
        trace.metadata.update(auxbasis=fitting.auxmol.basis, n_aux=fitting.auxmol.nao)
    if recover:
        trace.metadata.update(recovery_cycles=recovery_cycles, recovery_attempts=recovery_attempts)
    if on_terminal is not None:
        on_terminal(trace, terminal)
    return trace, terminal


def run_stability_scf(
    atoms: list[tuple[str, tuple[float, float, float]]],
    *,
    charge: int = 0,
    label_every: int = 1,
    max_cycle: int = DIIS_MAX_CYCLE,
    newton_max_cycle: int = NEWTON_MAX_CYCLE,
    recover: bool = False,
    density_fit: bool = True,
    all_electron: bool = False,
    device: str = "gpu",
    basis: str | None = None,
    on_terminal=None,
    gaussian_coefficients: bool = True,
    density_projection: str | None = None,
    save_fock: bool = False,
    verbose: int = 0,
) -> tuple[Trace, Trace | None]:
    """Return the RKS trace and a separate UKS trace if RKS is spin-unstable."""
    _validate_device(device, all_electron)
    density_projection = _resolve_projection(
        density_projection, all_electron=all_electron, gaussian_coefficients=gaussian_coefficients
    )
    _validate_limits(label_every, max_cycle, newton_max_cycle, recover)
    basis, pseudo = _reference_level(all_electron, basis)
    mol = _make_molecule(atoms, charge, 0, verbose, basis=basis, pseudo=pseudo, device=device)
    controls = dict(
        label_every=label_every,
        max_cycle=max_cycle,
        basis=basis,
        pseudo=pseudo,
        device=device,
        on_terminal=on_terminal,
        newton_max_cycle=newton_max_cycle,
        save_fock=save_fock,
        recover=recover,
        gaussian_coefficients=gaussian_coefficients,
        density_projection=density_projection,
    )
    rks_trace, terminal = _run_reference(
        _make_solver(mol, True, density_fit=density_fit, device=device), True, **controls
    )
    if not rks_trace.metadata["converged"]:
        rks_trace.metadata["rks_stability"] = "rks_unconverged"
        return rks_trace, None

    rks_trace.metadata["rks_stability"] = "error"
    try:
        _, orbitals, _, stable = terminal.stability(internal=False, external=True, return_status=True)
        rks_trace.metadata["rks_stability"] = "stable" if stable else "unstable"
        if stable:
            rks_trace.metadata["lowest_energy_branch"] = "rks"
            return rks_trace, None

        uks_solver = _make_solver(mol, False, density_fit=density_fit, device=device)
        occupations = (terminal.mo_occ[None, :] * 0.5).repeat(2, axis=0)
        guess = uks_solver.make_rdm1(orbitals, occupations)
        uks_trace, _ = _run_reference(
            uks_solver, False, guess=guess, guess_name="rks_instability", **controls
        )
    except (RuntimeError, np.linalg.LinAlgError) as error:
        rks_trace.metadata["stability_error"] = f"{type(error).__name__}: {error}"
        return rks_trace, None

    if uks_trace.metadata["converged"]:
        branch = "uks" if uks_trace.total_energy_ha < rks_trace.total_energy_ha else "rks"
        rks_trace.metadata["lowest_energy_branch"] = branch
        uks_trace.metadata["lowest_energy_branch"] = branch
    return rks_trace, uks_trace
