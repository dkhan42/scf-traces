"""All-electron orbital bases and the bare nuclear part of local KS labels."""

from __future__ import annotations

import hashlib
import time
from functools import lru_cache
from importlib.resources import files

import numpy as np

BASIS = "sigma-tzhf"
AUXBASIS = "def2-universal-jkfit"


def basis_name(name):
    if name is None or name.lower().replace("-", "") == "sigmatzhf":
        return BASIS
    if not name.strip() or name.lower().startswith("gth"):
        raise ValueError("Choose an all-electron orbital basis, e.g. sigma-tzhf")
    return name


@lru_cache(maxsize=1)
def _sigma():
    from pyscf.gto.basis import parse_gaussian

    data = files(__package__).joinpath("data/sigmaTZHF.gbs").read_bytes()
    basis = {}
    for block in data.decode("ascii").split("****"):
        if block.strip():
            basis[block.split()[0]] = parse_gaussian.parse(block.strip())
    return basis, hashlib.sha256(data).hexdigest()


def orbital_basis(name, atoms):
    """Expand the packaged Gaussian94 basis for just the requested elements."""
    if name != BASIS:
        return name
    from pyscf.gto.mole import _std_symbol

    basis, _ = _sigma()
    elements = {_std_symbol(symbol) for symbol, _ in atoms}
    missing = elements.difference(basis)
    if missing:
        raise ValueError(
            f"Missing sigma-tzhf basis for {', '.join(sorted(missing))}. "
            f"Available elements are {', '.join(basis)}"
        )
    return {s: shells for s, shells in basis.items() if s in elements}


def provenance(name):
    if name != BASIS:
        return {}
    return {"basis_source": "Basis Set Exchange sigmaTZHF v1", "basis_sha256": _sigma()[1]}


def atomic_minao(mol, restricted):
    """Match GPU4PySCF's atom-local MINAO projection on CPU.

    PySCF normally projects MINAO onto the whole molecule. Project each
    neutral atom separately so a trace starts at the same potential on
    both devices, including the neutral-atom RKS guess for charged chains.
    """
    from pyscf import gto, scf
    from scipy.linalg import block_diag

    blocks = {}
    for symbol in set(mol.elements):
        atom = gto.M(
            atom=[(symbol, (0, 0, 0))],
            basis={symbol: mol._basis[symbol]},
            spin=gto.charge(symbol) % 2,
            verbose=0,
        )
        blocks[symbol] = np.asarray(scf.hf.init_guess_by_minao(atom))
    dm = block_diag(*(blocks[s] for s in mol.elements))
    if restricted:
        return dm
    return dm[None] * (np.asarray(mol.nelec) / mol.atom_charges().sum())[:, None, None]


def nuclear_moments(mol, aux):
    """Return integral b_i(r) * (-sum_A Z_A / |r-R_A|) in native shell order.

    Use libcint two-center Coulomb integrals with PySCF's normalized point
    probes (exponent 1e16). This quantity is independent of density and spin.
    """
    from pyscf import gto

    probes = gto.fakemol_for_charges(mol.atom_coords())
    return -mol.atom_charges() @ gto.intor_cross("int2c2e", probes, aux)


def nuclear_potential(points, centers, charges, *, xp=np):
    """Bare potential for the scalar gauge on the original molecular grid."""
    v = xp.zeros(len(points))
    for center, charge in zip(centers, charges, strict=True):
        r = xp.linalg.norm(points - center, axis=1)
        # PySCF can pad quadrature tiles with zero-weight points at the origin.
        v -= charge / xp.where(r == 0, xp.inf, r)
    return v


def electronic_field(mol, dm):
    """Electronic field at nuclei for real symmetric AO densities (..., nao, nao).

    Integration by parts gives two equal contributions from differentiating
    the two AOs. Share each site's integrals across steps and spin channels.
    """
    field = np.empty((*dm.shape[:-2], mol.natm, 3))
    for atom, center in enumerate(mol.atom_coords()):
        with mol.with_rinv_origin(center):
            v = mol.intor("int1e_iprinv", comp=3)
        field[..., atom, :] = 2 * np.einsum("xij,...ij->...x", v, dm)
    return field


def hellmann_feynman_label(mol, state, *, source, setup_error=None):
    """Bare electrostatic forces from the converged AO density, in Ha/bohr."""
    from pyscf.grad.rhf import grad_nuc

    start = time.perf_counter()
    arrays = {}
    info = dict(method="hellmann-feynman", source=source, error=setup_error)
    if setup_error is None:
        try:
            if mol._pseudo or mol._ecp:
                raise ValueError("Hellmann-Feynman labels require all-electron point nuclei")
            if not state.metadata.get("converged"):
                raise ValueError("The archived SCF is not converged")
            projection = state.metadata.get("gaussian_projection", {})
            cached = projection.get("final_electronic_field_au")
            if projection.get("density_projection") == "field_preserving" and cached is not None:
                field = np.asarray(cached, dtype=np.float64)
                info["field_source"] = "ao_projection_target"
            else:
                field = electronic_field(mol, state.densities().sum(axis=0))
                info["field_source"] = "ao_density"
            if field.shape != (mol.natm, 3):
                raise ValueError("Invalid electronic field shape")
            value = mol.atom_charges()[:, None] * field - grad_nuc(mol)
            if not np.isfinite(value).all():
                raise RuntimeError("Non-finite Hellmann-Feynman forces")
            info.update(
                net_force_ha_bohr=value.sum(axis=0).tolist(), max_abs_ha_bohr=float(np.abs(value).max())
            )
            arrays["forces_ha_bohr"] = value
        except Exception as error:
            info["error"] = f"{type(error).__name__}: {error}"
    info["wall_s"] = time.perf_counter() - start
    return arrays, {"forces": info}


def inline_terminal_labels(
    trace, solver, *, forces, grid_response, fragments, force_method=None, terminal_diagnostics=False
):
    """Label the live solver state. Only analytic gradients imply diagnostics."""

    from .scf import _host
    from .terminal import TerminalState, orbital_diagnostics, resolve_force_method

    start = time.perf_counter()
    arrays, metadata = {}, {}
    mol = solver.mol
    hf = forces and resolve_force_method(True, force_method) == "hellmann-feynman"
    if hf:
        arrays, metadata = hellmann_feynman_label(mol, TerminalState.from_trace(trace), source="inline")
        if not (terminal_diagnostics or fragments):
            return arrays, metadata
    try:
        dm = solver.make_rdm1()
        fock = solver.get_hcore() + solver.get_veff(mol, dm=dm)
        energies = _host(solver.eig(fock, solver.get_ovlp())[0])
        if not np.isfinite(energies).all():
            raise RuntimeError("Non-finite terminal orbital energies")
        densities = trace.final_density.matrices(mol.nao) if fragments else None
        diagnostics, info = orbital_diagnostics(
            mol, trace.metadata["mode"] == "rks", energies, trace.overlap, densities, fragments
        )
        arrays.update(diagnostics)
        metadata["terminal_diagnostics"] = dict(info, error=None)
    except Exception as error:
        metadata["terminal_diagnostics"] = {"error": f"{type(error).__name__}: {error}"}

    if forces and not hf:
        method = "pyscf-analytic-cpu" if trace.metadata.get("device") == "cpu" else "gpu4pyscf-analytic"
        info = dict(method=method, source="inline", grid_response=grid_response, error=None)
        try:
            if not trace.metadata["converged"]:
                raise ValueError("The archived SCF is not converged")
            gradient_start = time.perf_counter()
            gradient = solver.nuc_grad_method()
            gradient.grid_response = grid_response
            if getattr(solver, "with_df", None) is not None:
                gradient.auxbasis_response = True
            value = -_host(gradient.kernel())
            if value.shape != (mol.natm, 3) or not np.isfinite(value).all():
                raise RuntimeError("Invalid all-electron analytic gradient")
            info.update(
                gradient_wall_s=time.perf_counter() - gradient_start,
                net_force_ha_bohr=value.sum(axis=0).tolist(),
                max_abs_ha_bohr=float(np.abs(value).max()),
            )
            arrays["forces_ha_bohr"] = value
        except Exception as error:
            info["error"] = f"{type(error).__name__}: {error}"
        info["wall_s"] = time.perf_counter() - start
        metadata["forces"] = info
    return arrays, metadata


# Keep the original helper available to callers using a GPU solver directly.
gpu_terminal_labels = inline_terminal_labels
