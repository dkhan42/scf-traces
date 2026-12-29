"""Terminal-state diagnostics, electrostatic forces and CPU analytic gradients.

GPU4PySCF 1.9.3 has no molecular GTH-pseudopotential gradients. The reference
settings are therefore rebuilt in CPU PySCF, the SCF restarts from the archived
terminal density, and the analytic gradient is taken at the restarted state.
Forces are kept only if the restart reproduces the archived total energy.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from .scf import NEWTON_MAX_CYCLE

ENERGY_TOLERANCE_HA = 1e-8
GRID_RESPONSE = True
FORCE_METHODS = ("hellmann-feynman", "analytic")


def resolve_force_method(all_electron, method=None):
    if method is None:
        return "hellmann-feynman" if all_electron else "analytic"
    if method not in FORCE_METHODS:
        raise ValueError(f"Unknown force method {method!r}")
    if method == "hellmann-feynman" and not all_electron:
        raise ValueError("Hellmann-Feynman forces require --all-electron. Use analytic for GTH.")
    return method


def check_force_method(trace, method):
    """Prevent a resumed dataset from mixing force definitions."""
    info = trace.metadata.get("forces", {})
    stored = info.get("method")
    if stored in ("gpu4pyscf-analytic", "pyscf-analytic-cpu"):
        stored = "analytic"
    if stored != method or (trace.forces_ha_bohr is None and not info.get("error")):
        raise ValueError(
            f"Existing output has force method {stored!r}, requested {method!r}. "
            "Use a separate output path for each force method."
        )


@dataclass
class TerminalState:
    """The archive fields that define a terminal SCF state."""

    atomic_numbers: np.ndarray
    coordinates_bohr: np.ndarray
    metadata: dict
    final_alpha: np.ndarray
    final_beta: np.ndarray
    total_energy_ha: float
    overlap: np.ndarray | None = None

    @classmethod
    def from_trace(cls, trace):
        return cls(
            trace.atomic_numbers,
            trace.coordinates_bohr,
            trace.metadata,
            trace.final_density.alpha,
            trace.final_density.beta,
            trace.total_energy_ha,
            trace.overlap,
        )

    def densities(self):
        return np.stack((self.final_alpha @ self.final_alpha.T, self.final_beta @ self.final_beta.T))


def molecule(atomic_numbers, coordinates_bohr, metadata):
    from pyscf import gto

    from .all_electron import orbital_basis

    atoms = [
        (int(z), tuple(float(x) for x in r)) for z, r in zip(atomic_numbers, coordinates_bohr, strict=True)
    ]
    return gto.M(
        atom=atoms,
        unit="Bohr",
        charge=metadata["charge"],
        spin=metadata["spin"],
        basis=orbital_basis(metadata["basis"], atoms),
        pseudo=metadata["pseudopotential"],
        verbose=0,
    )


def cpu_solver(mol, restricted, metadata, *, auxbasis=None):
    """CPU PySCF solver with the archive's functional, Coulomb method and quadrature."""
    from pyscf import dft

    mf = dft.RKS(mol, xc=metadata["xc"]) if restricted else dft.UKS(mol, xc=metadata["xc"])
    # Archives predating the density_fit field used direct integrals.
    if metadata.get("density_fit", False):
        mf = mf.density_fit(auxbasis=auxbasis or metadata.get("auxbasis"))
    mf.chkfile = None
    mf.verbose = 0
    mf.grids.level = metadata["grid_level"]
    mf.conv_tol = metadata["conv_tol_ha"]
    return mf


def _restricted(mf):
    from pyscf import dft

    return isinstance(mf, dft.rks.RKS)


def spin_densities(mf, dm):
    """Alpha and beta AO density matrices of a CPU solver density."""
    dm = np.asarray(dm)
    return np.stack((0.5 * dm, 0.5 * dm)) if dm.ndim == 2 else dm


def density_residual(first, second, overlap):
    """Combined orthonormal-AO Frobenius norm of a spin density difference."""
    delta_s = (first - second) @ overlap
    return float(np.sqrt(max(np.einsum("sij,sji->", delta_s, delta_s), 0.0)))


@contextmanager
def _projector_free_guard(mol):
    """Skip the GTH nonlocal gradient term for molecules without projectors.

    PySCF 2.15.1 ``vppnl_nuc_grad`` fails with a TypeError when no atom has a
    nonlocal projector (for example H and He only). The term is zero there.
    """
    from pyscf.gto import pp_int
    from pyscf.pbc.gto.pseudo import pp_int as pbc_pp_int

    if mol._pseudo and not pbc_pp_int.fake_cell_vnl(mol)[1]:
        original = pp_int.vppnl_nuc_grad
        pp_int.vppnl_nuc_grad = lambda mol, dm: np.zeros((mol.natm, 3))
        try:
            yield
        finally:
            pp_int.vppnl_nuc_grad = original
    else:
        yield


def analytic_forces(mf, grid_response=GRID_RESPONSE):
    """Negative analytic nuclear gradient of a converged CPU solver in Hartree/bohr."""
    gradient = mf.nuc_grad_method()
    gradient.grid_response = grid_response
    gradient.verbose = 0
    with _projector_free_guard(mf.mol):
        forces = -np.asarray(gradient.kernel(), dtype=np.float64)
    if forces.shape != (mf.mol.natm, 3) or not np.isfinite(forces).all():
        raise RuntimeError("The analytic gradient is not a finite atom-by-axis array")
    return forces


def restart(mf, archived, total_energy_ha):
    """Restart a CPU solver from alpha and beta densities and compare energies.

    Returns the converged solver and the restart record. PySCF's DIIS ends
    with a check that rediagonalizes the Fock matrix. In a nearly degenerate
    channel that step can swap orbitals and fail the check although the
    iterations had converged. The restart then continues with second-order
    Newton orbital optimization from the DIIS orbitals, which converges to
    the stationary state without a final diagonalization.
    """
    start = time.perf_counter()
    mf.kernel(dm0=archived.sum(axis=0) if _restricted(mf) else archived)
    info = {
        "restart_path": "diis",
        "restart_cycles": int(mf.cycles),
        "restart_diis_converged": bool(mf.converged),
    }
    solver = mf
    if not mf.converged:
        solver = mf.newton()
        solver.max_cycle = NEWTON_MAX_CYCLE
        solver.verbose = 0
        solver.kernel(mf.mo_coeff, mf.mo_occ)
        info["restart_path"] = "newton"
        info["restart_diis_de_ha"] = float(mf.e_tot - total_energy_ha)
    restarted = spin_densities(solver, solver.make_rdm1())
    info.update(
        restart_de_ha=float(solver.e_tot - total_energy_ha),
        restart_density_residual=density_residual(restarted, archived, solver.get_ovlp()),
        restart_converged=bool(solver.converged),
        scf_wall_s=time.perf_counter() - start,
    )
    return solver, info


def parse_fragments(spec: str, natm: int | None = None) -> list[list[int]]:
    """Parse zero-based atom groups such as ``"0-12;13-40"`` or ``"0,2,4-6;1,3"``."""
    fragments = []
    for group in spec.split(";"):
        atoms = []
        for item in group.split(","):
            first, _, last = item.strip().partition("-")
            try:
                lo, hi = int(first), int(last or first)
            except ValueError as error:
                raise ValueError(f"Invalid fragment atom range {item.strip()!r} in {spec!r}") from error
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid fragment atom range {item.strip()!r} in {spec!r}")
            atoms.extend(range(lo, hi + 1))
        fragments.append(atoms)
    if natm is not None:
        validate_fragments(fragments, natm)
    return fragments


def validate_fragments(fragments, natm):
    flat = [atom for atoms in fragments for atom in atoms]
    if not all(fragments) or len(set(flat)) != len(flat):
        raise ValueError("Fragments must be nonempty and disjoint")
    if min(flat) < 0 or max(flat) >= natm:
        raise ValueError(f"Fragment atom indices must lie in 0..{natm - 1}")


def _frontier(energies, count):
    homo = float(energies[count - 1]) if count > 0 else None
    lumo = float(energies[count]) if count < len(energies) else None
    return homo, lumo, None if homo is None or lumo is None else lumo - homo


def fragment_populations(densities, overlap, ao_atom, valence_charges, fragments):
    """Mulliken and Lowdin charges and spin populations of atom groups."""
    values, vectors = np.linalg.eigh(overlap)
    root = (vectors * np.sqrt(values)) @ vectors.T
    populations = {
        "mulliken": np.einsum("sij,ji->si", densities, overlap),
        "lowdin": np.einsum("ij,sjk,ki->si", root, densities, root),
    }
    charges, spins = {}, {}
    for name, ao_population in populations.items():
        atom_population = np.zeros((2, len(valence_charges)))
        np.add.at(atom_population, (slice(None), ao_atom), ao_population)
        charges[name] = [
            float(sum(valence_charges[a] for a in atoms) - atom_population[:, atoms].sum())
            for atoms in fragments
        ]
        spins[name] = [
            float(atom_population[0, atoms].sum() - atom_population[1, atoms].sum()) for atoms in fragments
        ]
    return charges, spins


def diagnostics(mf, densities, fragments=None):
    """Orbital energies of the raw Fock at the archived density and fragment charges."""
    mol = mf.mol
    restricted = _restricted(mf)
    dm = densities.sum(axis=0) if restricted else densities
    overlap = mf.get_ovlp()
    fock = mf.get_hcore() + mf.get_veff(mol, dm)
    energies = np.asarray(mf.eig(fock, overlap)[0], dtype=np.float64)
    return orbital_diagnostics(mol, restricted, energies, overlap, densities, fragments)


def orbital_diagnostics(mol, restricted, energies, overlap, densities, fragments):
    """Summarize terminal raw-Fock eigenvalues and optional populations on the host."""
    energies = np.stack((energies, energies)) if restricted else energies
    frontier = [_frontier(e, n) for e, n in zip(energies, mol.nelec, strict=True)]
    gaps = [gap for _, _, gap in frontier if gap is not None]
    info = {
        "mo_energy_source": "raw_fock_of_terminal_density",
        "homo_ha": [homo for homo, _, _ in frontier],
        "lumo_ha": [lumo for _, lumo, _ in frontier],
        "gap_ha": [gap for _, _, gap in frontier],
        "gap_ha_min": min(gaps) if gaps else None,
        "fragments": fragments,
        "fragment_charges": None,
        "fragment_spins": None,
    }
    if fragments:
        ao_atom = np.concatenate(
            [np.full(stop - begin, atom) for atom, (_, _, begin, stop) in enumerate(mol.aoslice_by_atom())]
        )
        info["fragment_charges"], info["fragment_spins"] = fragment_populations(
            densities, overlap, ao_atom, mol.atom_charges(), fragments
        )
    return {"final_mo_energy_alpha": energies[0], "final_mo_energy_beta": energies[1]}, info


def _strict_json(info):
    for key, value in info.items():
        if isinstance(value, float) and not np.isfinite(value):
            info[key] = None  # Keep metadata_json strict JSON.
    return info


def terminal_labels(
    state: TerminalState,
    *,
    forces: bool = True,
    terminal_diagnostics: bool = False,
    fragments: list[list[int]] | None = None,
    grid_response: bool = GRID_RESPONSE,
    source: str = "inline",
    force_method: str | None = None,
) -> tuple[dict, dict]:
    """Return new archive arrays and metadata entries for one terminal state.

    Failures are recorded in the ``error`` entry of ``metadata["forces"]`` or
    ``metadata["terminal_diagnostics"]`` and leave the matching arrays out.
    """
    import pyscf
    from pyscf import lib

    start = time.perf_counter()
    metadata = state.metadata
    hf = (
        forces
        and resolve_force_method(metadata.get("pseudopotential", "") is None, force_method)
        == "hellmann-feynman"
    )
    restricted = metadata["mode"] == "rks"
    arrays, additions = {}, {}
    setup_error = None
    mol = None
    try:
        if fragments:
            validate_fragments(fragments, len(state.atomic_numbers))
        mol = molecule(state.atomic_numbers, state.coordinates_bohr, metadata)
        if list(mol.nelec) != list(metadata["spin_electrons"]):
            raise ValueError("Rebuilt molecule spin populations differ from the archive")
        if hf and not (terminal_diagnostics or fragments):
            overlap = mol.intor_symmetric("int1e_ovlp")
        else:
            mf = cpu_solver(mol, restricted, metadata)
            overlap = mf.get_ovlp()
        if state.overlap is not None and not np.allclose(overlap, state.overlap, rtol=0, atol=1e-8):
            raise ValueError("Rebuilt AO overlap differs from the archived overlap")
        counts = np.einsum("sij,ji->s", state.densities(), overlap)
        if not np.allclose(counts, mol.nelec, rtol=0, atol=1e-6):
            raise ValueError("Archived terminal factors do not hold the spin populations")
    except Exception as error:  # noqa: BLE001 - recorded in the archive and the exit status
        setup_error = f"{type(error).__name__}: {error}"

    if terminal_diagnostics or fragments:
        info = {"error": setup_error}
        if setup_error is None:
            try:
                energies, info = diagnostics(mf, state.densities(), fragments)
                info["error"] = None
                arrays.update(energies)
            except Exception as error:  # noqa: BLE001
                info = {"error": f"{type(error).__name__}: {error}"}
        additions["terminal_diagnostics"] = info

    if hf:
        from .all_electron import hellmann_feynman_label

        values, info = hellmann_feynman_label(mol, state, source=source, setup_error=setup_error)
        arrays.update(values)
        additions.update(info)
    elif forces:
        info = {
            "method": "pyscf-analytic-cpu",
            "grid_response": grid_response,
            "pyscf": pyscf.__version__,
            "source": source,
            "threads": lib.num_threads(),
            "energy_tolerance_ha": ENERGY_TOLERANCE_HA,
            "error": setup_error,
        }
        if setup_error is None:
            try:
                if not metadata.get("converged"):
                    raise ValueError("The archived SCF is not converged")
                solver, restarted = restart(mf, state.densities(), state.total_energy_ha)
                info.update(restarted)
                if not info["restart_converged"]:
                    raise RuntimeError("The CPU restart did not converge")
                if not abs(info["restart_de_ha"]) <= ENERGY_TOLERANCE_HA:
                    raise RuntimeError(
                        f"The CPU restart energy differs from total_energy_ha by {info['restart_de_ha']:.3e} Ha"
                    )
                gradient_start = time.perf_counter()
                forces_ha_bohr = analytic_forces(solver, grid_response)
                info["gradient_wall_s"] = time.perf_counter() - gradient_start
                info["net_force_ha_bohr"] = forces_ha_bohr.sum(axis=0).tolist()
                info["max_abs_ha_bohr"] = float(np.abs(forces_ha_bohr).max())
                arrays["forces_ha_bohr"] = forces_ha_bohr
            except Exception as error:  # noqa: BLE001 - recorded in the archive and the exit status
                info["error"] = f"{type(error).__name__}: {error}"
        info["wall_s"] = time.perf_counter() - start
        additions["forces"] = _strict_json(info)
    return arrays, additions
