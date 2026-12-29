"""Compare analytic terminal forces with central differences of reconverged energies."""

from __future__ import annotations

import time

import numpy as np

from . import all_electron as ae
from .scf import CONV_TOL, DIIS_MAX_CYCLE, GRID_LEVEL, NEWTON_MAX_CYCLE, XC, _reference_level
from .terminal import analytic_forces, cpu_solver, density_residual, restart, spin_densities


def _plain(value):
    """Convert PySCF basis containers with NumPy scalars to JSON values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class _Device:
    """Build solvers for one device and return host densities and energies."""

    def __init__(self, device, restricted, settings):
        self.device = device
        self.restricted = restricted
        self.settings = settings

    def molecule(self, atoms, charge, spin):
        basis, pseudo = self.settings["basis"], self.settings["pseudopotential"]
        if self.device == "gpu":
            from .scf import _make_molecule

            return _make_molecule(atoms, charge, spin, 0, basis=basis, pseudo=pseudo)
        from pyscf import gto

        return gto.M(
            atom=atoms,
            unit="Angstrom",
            charge=charge,
            spin=spin,
            basis=ae.orbital_basis(basis, atoms),
            pseudo=pseudo,
            verbose=0,
        )

    def solve(self, mol, dm0=None):
        if self.device == "gpu":
            import cupy as cp

            from .scf import _make_solver

            mf = _make_solver(mol, self.restricted, density_fit=self.settings["density_fit"])
            mf.conv_tol = self.settings["conv_tol_ha"]
            dm0 = None if dm0 is None else cp.asarray(dm0)
        else:
            mf = cpu_solver(mol, self.restricted, self.settings)
        # Same solver sequence as the generator: DIIS, then Newton if DIIS fails.
        mf.max_cycle = DIIS_MAX_CYCLE
        mf.kernel(dm0=dm0)
        newton = not mf.converged
        if newton:
            mf = mf.newton()
            mf.max_cycle = NEWTON_MAX_CYCLE
            mf.kernel(mf.mo_coeff, mf.mo_occ)
        dm, overlap = mf.make_rdm1(), mf.get_ovlp()
        if self.device == "gpu":
            dm, overlap = dm.get(), overlap.get()
        auxbasis = mf.with_df.auxmol.basis if getattr(mf, "with_df", None) is not None else None
        return mf, np.asarray(dm), overlap, auxbasis, newton


def fd_check(
    atoms,
    *,
    charge=0,
    spin=0,
    mode="auto",
    atom_indices=None,
    step_bohr=1e-3,
    device="cpu",
    density_fit=True,
    conv_tol=CONV_TOL,
    tolerance=1e-5,
    grid_response=None,
    reference_density=None,
    all_electron=False,
    basis=None,
) -> dict:
    """Return a JSON-ready report for one XYZ geometry.

    The reference SCF starts from the default guess. Every displaced SCF
    restarts from the reference density so that all energies follow the same
    electronic branch. ``reference_density`` (alpha and beta AO density
    matrices, for example an archive's terminal state) seeds the reference
    SCF to select its branch. Analytic forces come from the CPU restart used
    for archived force labels, seeded with the reference density of
    ``device``.
    """
    from .terminal import GRID_RESPONSE

    if mode not in {"auto", "rks", "uks"}:
        raise ValueError(f"Unknown reference mode {mode!r}")
    if step_bohr <= 0:
        raise ValueError("The finite-difference step must be positive")
    restricted = mode == "rks" or (mode == "auto" and spin == 0)
    if restricted and spin:
        raise ValueError("RKS requires zero spin")
    grid_response = GRID_RESPONSE if grid_response is None else grid_response
    natm = len(atoms)
    selected = list(range(natm)) if atom_indices is None else sorted(set(atom_indices))
    if not selected or min(selected) < 0 or max(selected) >= natm:
        raise ValueError(f"Atom indices must lie in 0..{natm - 1}")
    basis, pseudo = _reference_level(all_electron, basis)
    settings = dict(
        basis=basis,
        pseudopotential=pseudo,
        xc=XC,
        grid_level=GRID_LEVEL,
        conv_tol_ha=conv_tol,
        density_fit=density_fit,
    )
    if all_electron and density_fit:
        settings["auxbasis"] = ae.AUXBASIS
    solver = _Device(device, restricted, settings)
    timings = {}

    start = time.perf_counter()
    mol = solver.molecule(atoms, charge, spin)
    seed = None
    if reference_density is not None:
        seed = reference_density.sum(axis=0) if restricted else reference_density
    reference, dm_ref, _, auxbasis, reference_newton = solver.solve(mol, dm0=seed)
    timings["reference_scf_s"] = time.perf_counter() - start
    if not reference.converged:
        raise RuntimeError("The reference SCF did not converge")
    energy = float(reference.e_tot)

    # Analytic forces: the same CPU route as the archived labels.
    start = time.perf_counter()
    cpu = cpu_solver(mol.copy(), restricted, settings, auxbasis=auxbasis)
    ref_spin = spin_densities(cpu, dm_ref)
    cpu, restarted = restart(cpu, ref_spin, energy)
    timings["cpu_restart_s"] = time.perf_counter() - start
    analytic = {}
    for response in (False, True):
        start = time.perf_counter()
        analytic[response] = analytic_forces(cpu, response)
        timings[f"gradient_grid_response_{str(response).lower()}_s"] = time.perf_counter() - start

    coords = mol.atom_coords()
    energies = np.zeros((len(selected), 3, 2))
    displacements = []
    start = time.perf_counter()
    for row, atom in enumerate(selected):
        for axis in range(3):
            for column, sign in enumerate((1, -1)):
                moved = coords.copy()
                moved[atom, axis] += sign * step_bohr
                displaced = mol.set_geom_(moved, unit="Bohr", inplace=False)
                mf, dm, overlap, _, newton = solver.solve(displaced, dm0=dm_ref)
                energies[row, axis, column] = mf.e_tot
                linear = energy - sign * step_bohr * analytic[grid_response][atom, axis]
                displacements.append(
                    {
                        "atom": atom,
                        "axis": axis,
                        "sign": sign,
                        "energy_ha": float(mf.e_tot),
                        "converged": bool(mf.converged),
                        "cycles": getattr(mf, "cycles", None),
                        "newton": newton,
                        "second_order_ha": float(mf.e_tot - linear),
                        "density_change": density_residual(spin_densities(mf, dm), ref_spin, overlap),
                    }
                )
    timings["displaced_scf_s"] = time.perf_counter() - start
    finite_difference = -(energies[..., 0] - energies[..., 1]) / (2 * step_bohr)
    differences = {
        f"grid_response_{str(response).lower()}": float(np.abs(forces[selected] - finite_difference).max())
        for response, forces in analytic.items()
    }
    key = f"grid_response_{str(grid_response).lower()}"
    converged = all(d["converged"] for d in displacements)
    failures = []
    if not converged:
        failures.append("a displaced SCF did not converge")
    if not restarted["restart_converged"]:
        # PySCF's final convergence check rediagonalizes the Fock matrix. A
        # Newton solution that is not the aufbau state of its own Fock fails it.
        failures.append("the CPU restart from the reference density did not converge")
    if differences[key] > tolerance:
        failures.append(f"max force difference {differences[key]:.3g} Ha/bohr exceeds {tolerance:.3g}")
    return {
        "settings": {
            **settings,
            "charge": charge,
            "spin": spin,
            "mode": "rks" if restricted else "uks",
            "device": device,
            "auxbasis": _plain(auxbasis),
            "step_bohr": step_bohr,
            "tolerance_ha_bohr": tolerance,
            "grid_response": grid_response,
        },
        "atoms": selected,
        "reference_energy_ha": energy,
        "reference_seed": "default" if reference_density is None else "density",
        "reference_newton": reference_newton,
        "cpu_restart": restarted,
        "analytic_forces_ha_bohr": {
            f"grid_response_{str(r).lower()}": f[selected].tolist() for r, f in analytic.items()
        },
        "net_force_ha_bohr": {
            f"grid_response_{str(r).lower()}": f.sum(axis=0).tolist() for r, f in analytic.items()
        },
        "finite_difference_forces_ha_bohr": finite_difference.tolist(),
        "max_abs_difference_ha_bohr": differences,
        "displacements": displacements,
        "displaced_converged": converged,
        "max_abs_second_order_ha": max(abs(d["second_order_ha"]) for d in displacements),
        "max_density_change": max(d["density_change"] for d in displacements),
        "timings_s": timings,
        "failures": failures,
        "passed": not failures,
    }
