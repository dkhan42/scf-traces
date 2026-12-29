"""Small converged traces built with CPU PySCF for tests without a GPU."""

from functools import lru_cache

import numpy as np

from scf_traces.archive import SpinDensity, Step, Trace

HEH_PLUS = [("He", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.85))]
H2_PLUS = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.1))]
WATER = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.76, 0.59)), ("H", (0.0, -0.76, 0.59))]


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


@lru_cache(maxsize=None)
def _solve(atoms, charge, spin, density_fit):
    from pyscf import dft, gto

    mol = gto.M(atom=list(atoms), charge=charge, spin=spin, basis="gth-tzvp", pseudo="gth-pbe", verbose=0)
    restricted = spin == 0
    mf = dft.RKS(mol, xc="PBE") if restricted else dft.UKS(mol, xc="PBE")
    if density_fit:
        mf = mf.density_fit()
    mf.grids.level = 3
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    return mol, mf


def cpu_trace(atoms=HEH_PLUS, *, charge=1, spin=0, density_fit=True):
    """Return a single-step trace of a converged CPU SCF and its solver."""
    from pyscf.data.elements import charge as atomic_number

    mol, mf = _solve(tuple(atoms), charge, spin, density_fit)
    restricted = spin == 0
    coeff = np.asarray(mf.mo_coeff)
    occ = np.asarray(mf.mo_occ)
    if restricted:
        factor = coeff[:, occ > 0] * np.sqrt(occ[occ > 0] * 0.5)
        final = SpinDensity(factor, factor)
        band = np.repeat(0.5 * np.sum(mf.mo_energy * occ), 2)
    else:
        final = SpinDensity(*(c[:, o > 0] * np.sqrt(o[o > 0]) for c, o in zip(coeff, occ, strict=True)))
        band = np.sum(mf.mo_energy * occ, axis=-1)
    metadata = {
        "basis": "gth-tzvp",
        "pseudopotential": "gth-pbe",
        "xc": "PBE",
        "coordinates_unit": "bohr",
        "energies_unit": "hartree",
        "ao_labels": mol.ao_labels(),
        "valence_charges": mol.atom_charges().tolist(),
        "charge": charge,
        "spin": spin,
        "spin_electrons": list(mol.nelec),
        "mode": "rks" if restricted else "uks",
        "grid_level": 3,
        "conv_tol_ha": 1e-10,
        "converged": True,
        "solver_converged": True,
        "density_fit": density_fit,
    }
    if density_fit:
        metadata.update(auxbasis=_plain(mf.with_df.auxmol.basis), n_aux=mf.with_df.auxmol.nao)
    trace = Trace(
        metadata=metadata,
        atomic_numbers=np.array([atomic_number(s) for s in mol.elements], dtype=np.int64),
        coordinates_bohr=mol.atom_coords(),
        overlap=mf.get_ovlp(),
        steps=[Step(1, final, final, band)],
        final_density=final,
        total_energy_ha=float(mf.e_tot),
    )
    return trace, mf
