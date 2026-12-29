"""Atomic occupations, including empty spin channels, must survive molecular embedding."""

import unittest

import numpy as np
from pyscf import gto

from scf_traces.fragments import fragment_density
from scf_traces.scf import BASIS, PSEUDO


class FragmentTests(unittest.TestCase):
    def test_occupations_in_molecular_overlap(self):
        for atoms, charge, spin, fragments in [
            ("H 0 0 0; H 0 0 0.8", 1, 1, [(0, 1), (1, 0)]),
            ("C 0 0 0; N 0 0 1.2", 0, 1, [(0, -2), (0, 3)]),
        ]:
            with self.subTest(atoms=atoms):
                mol = gto.M(atom=atoms, basis=BASIS, pseudo=PSEUDO, charge=charge, spin=spin, verbose=0)
                dm = fragment_density(mol, fragments, basis=BASIS, pseudo=PSEUDO)
                overlap = mol.intor("int1e_ovlp")
                np.testing.assert_allclose(np.einsum("sij,ji->s", dm, overlap), mol.nelec, atol=1e-10)
                np.testing.assert_allclose(dm @ overlap @ dm, dm, atol=1e-10)

    def test_rejects_invalid_atomic_occupations(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1", basis=BASIS, pseudo=PSEUDO, verbose=0)
        with self.assertRaisesRegex(ValueError, "Invalid fragment occupation"):
            fragment_density(mol, [(0, 0), (0, 0)], basis=BASIS, pseudo=PSEUDO)
