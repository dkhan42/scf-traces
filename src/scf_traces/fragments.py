"""Construct a localized UKS starting determinant from integer atomic occupations."""

from functools import lru_cache

import numpy as np
from scipy.linalg import block_diag, solve_triangular


def orthonormalize(occupied, overlap):
    if occupied.shape[1] == 0:
        return occupied
    lower = np.linalg.cholesky(occupied.T @ overlap @ occupied)
    return solve_triangular(lower, occupied.T, lower=True).T


@lru_cache(maxsize=None)
def _atomic_orbitals(element, basis, pseudo):
    from pyscf import gto
    from pyscf.scf.atom_hf import get_atm_nrhf

    from .all_electron import orbital_basis

    atoms = [(element, (0, 0, 0))]
    atom = gto.M(
        atom=atoms, basis=orbital_basis(basis, atoms), pseudo=pseudo, spin=gto.charge(element) % 2, verbose=0
    )
    _, energies, coefficients, _ = get_atm_nrhf(atom)[element]
    order = np.argsort(energies.round(9), kind="stable")
    return coefficients[:, order], atom.nelectron


def fragment_density(mol, fragments, *, basis, pseudo):
    """Charge and signed alpha-minus-beta count for each atom in XYZ order."""
    if len(fragments) != mol.natm or sum(q for q, _ in fragments) != mol.charge:
        raise ValueError("Fragment count and charges must match the molecule")
    if sum(spin for _, spin in fragments) != mol.spin:
        raise ValueError("Fragment spin projections must sum to the molecular spin")
    alpha, beta = [], []
    for element, (charge, spin) in zip(mol.elements, fragments, strict=True):
        coefficients, neutral_count = _atomic_orbitals(element, basis, pseudo)
        count = neutral_count - charge
        n_alpha, n_beta = (count + spin) // 2, (count - spin) // 2
        if (count + spin) % 2 or min(n_alpha, n_beta) < 0 or max(n_alpha, n_beta) > coefficients.shape[1]:
            raise ValueError(f"Invalid fragment occupation for {element}, charge={charge}, spin={spin}")
        alpha.append(coefficients[:, :n_alpha])
        beta.append(coefficients[:, :n_beta])
    overlap = mol.intor("int1e_ovlp")
    factors = [orthonormalize(block_diag(*blocks), overlap) for blocks in (alpha, beta)]
    return np.stack([f @ f.T for f in factors])
