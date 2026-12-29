from unittest import TestCase

import numpy as np
from _cpu_trace import H2_PLUS, WATER, cpu_trace

from scf_traces.terminal import (
    TerminalState,
    analytic_forces,
    cpu_solver,
    parse_fragments,
    restart,
    spin_densities,
    terminal_labels,
)


def _axial_fd_force(mf, step=1e-3):
    """Central-difference z force on the second atom from reconverged energies."""
    energies = []
    for sign in (1, -1):
        coords = mf.mol.atom_coords()
        coords[1, 2] += sign * step
        moved = mf.copy().reset(mf.mol.set_geom_(coords, unit="Bohr", inplace=False))
        moved.kernel(dm0=mf.make_rdm1())
        energies.append(moved.e_tot)
    return -(energies[0] - energies[1]) / (2 * step)


class TerminalForcesTest(TestCase):
    def _forces(self, trace, **options):
        return terminal_labels(TerminalState.from_trace(trace), **options)

    def test_restricted_forces_match_the_converged_cpu_gradient(self):
        trace, mf = cpu_trace(WATER, charge=0)
        for response in (False, True):
            with self.subTest(grid_response=response):
                arrays, metadata = self._forces(trace, grid_response=response)
                info = metadata["forces"]
                self.assertIsNone(info["error"])
                self.assertEqual(info["grid_response"], response)
                self.assertLess(abs(info["restart_de_ha"]), 1e-9)
                self.assertLessEqual(info["restart_cycles"], 3)
                gradient = mf.nuc_grad_method()
                gradient.grid_response = response
                gradient.verbose = 0
                np.testing.assert_allclose(arrays["forces_ha_bohr"], -gradient.kernel(), rtol=0, atol=1e-7)
                np.testing.assert_allclose(info["net_force_ha_bohr"], arrays["forces_ha_bohr"].sum(0))
        # With grid response the forces are translation free.
        np.testing.assert_allclose(arrays["forces_ha_bohr"].sum(0), 0, atol=1e-8)

    def test_projector_free_molecule_matches_finite_difference(self):
        # H and He have no GTH nonlocal projectors; PySCF 2.15.1 fails on them.
        trace, mf = cpu_trace()
        reference = _axial_fd_force(mf)
        arrays, metadata = self._forces(trace, grid_response=True)
        self.assertIsNone(metadata["forces"]["error"])
        forces = arrays["forces_ha_bohr"]
        np.testing.assert_allclose(forces[:, :2], 0, atol=1e-8)
        self.assertAlmostEqual(forces[0, 2], -forces[1, 2], places=9)
        self.assertAlmostEqual(forces[1, 2], reference, delta=1e-6)
        # Without the quadrature-weight response compact He misses about 6e-5 Ha/bohr.
        arrays, _ = self._forces(trace, grid_response=False)
        self.assertGreater(abs(arrays["forces_ha_bohr"][1, 2] - reference), 1e-5)

    def test_unrestricted_empty_beta_and_direct_coulomb(self):
        for density_fit in (True, False):
            with self.subTest(density_fit=density_fit):
                trace, mf = cpu_trace(H2_PLUS, charge=1, spin=1, density_fit=density_fit)
                self.assertEqual(trace.final_density.beta.shape[1], 0)
                arrays, metadata = self._forces(trace)
                self.assertIsNone(metadata["forces"]["error"])
                forces = arrays["forces_ha_bohr"]
                np.testing.assert_allclose(forces[:, :2], 0, atol=1e-8)
                self.assertAlmostEqual(forces[0, 2], -forces[1, 2], delta=5e-5)  # Grid translation error.
                self.assertAlmostEqual(forces[1, 2], _axial_fd_force(mf), delta=2e-6)

    def test_restart_falls_back_to_newton_when_diis_fails(self):
        trace, mf = cpu_trace(WATER, charge=0)
        state = TerminalState.from_trace(trace)
        solver = cpu_solver(mf.mol, True, trace.metadata)
        solver.max_cycle = 1  # DIIS cannot converge from the perturbed seed in one cycle.
        seed = state.densities()
        seed[0] += 0.02 * np.eye(len(seed[0])) @ np.linalg.inv(trace.overlap) / len(seed[0])
        solver, info = restart(solver, spin_densities(solver, seed.sum(axis=0)), trace.total_energy_ha)
        self.assertEqual(info["restart_path"], "newton")
        self.assertFalse(info["restart_diis_converged"])
        self.assertTrue(info["restart_converged"])
        self.assertLess(abs(info["restart_de_ha"]), 1e-9)
        gradient = mf.nuc_grad_method()
        gradient.verbose = 0
        np.testing.assert_allclose(analytic_forces(solver, False), -gradient.kernel(), rtol=0, atol=1e-6)

        arrays, metadata = self._forces(trace)
        self.assertEqual(metadata["forces"]["restart_path"], "diis")
        self.assertTrue(metadata["forces"]["restart_diis_converged"])

    def test_energy_mismatch_or_unconverged_source_stores_no_forces(self):
        trace, _ = cpu_trace()
        trace.total_energy_ha += 1e-6
        arrays, metadata = self._forces(trace)
        self.assertEqual(arrays, {})
        self.assertIn("differs from total_energy_ha", metadata["forces"]["error"])
        self.assertAlmostEqual(metadata["forces"]["restart_de_ha"], -1e-6, places=9)

        trace, _ = cpu_trace()
        trace.metadata["converged"] = False
        arrays, metadata = self._forces(trace)
        self.assertEqual(arrays, {})
        self.assertIn("not converged", metadata["forces"]["error"])

    def test_inconsistent_geometry_is_reported(self):
        trace, _ = cpu_trace()
        trace.coordinates_bohr = trace.coordinates_bohr.copy()
        trace.coordinates_bohr[1, 2] += 0.01
        arrays, metadata = self._forces(trace)
        self.assertEqual(arrays, {})
        self.assertIn("overlap", metadata["forces"]["error"])


class TerminalDiagnosticsTest(TestCase):
    def test_parse_fragments(self):
        self.assertEqual(parse_fragments("0-2;3-4"), [[0, 1, 2], [3, 4]])
        self.assertEqual(parse_fragments("0,2,4-5; 1", natm=6), [[0, 2, 4, 5], [1]])
        for spec, message in (
            ("0-2;2-3", "disjoint"),
            ("0;7", "0..5"),
            ("a-b", "Invalid"),
            ("3-1", "Invalid"),
            ("0;;1", "Invalid"),
        ):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, message):
                parse_fragments(spec, natm=6)

    def test_restricted_orbital_energies_and_fragment_charges(self):
        trace, mf = cpu_trace()
        arrays, metadata = terminal_labels(
            TerminalState.from_trace(trace), forces=False, fragments=[[0], [1]]
        )
        self.assertNotIn("forces", metadata)
        info = metadata["terminal_diagnostics"]
        self.assertIsNone(info["error"])
        np.testing.assert_allclose(arrays["final_mo_energy_alpha"], mf.mo_energy, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(arrays["final_mo_energy_alpha"], arrays["final_mo_energy_beta"])
        self.assertAlmostEqual(info["homo_ha"][0], mf.mo_energy[0], places=6)
        self.assertAlmostEqual(info["lumo_ha"][1], mf.mo_energy[1], places=6)
        self.assertAlmostEqual(info["gap_ha_min"], mf.mo_energy[1] - mf.mo_energy[0], places=6)
        for scheme in ("mulliken", "lowdin"):
            charges = info["fragment_charges"][scheme]
            self.assertAlmostEqual(sum(charges), 1.0, places=8)
            self.assertGreater(charges[1], 0)  # The proton carries most of the cation charge.
            np.testing.assert_allclose(info["fragment_spins"][scheme], 0, atol=1e-10)

    def test_empty_beta_channel_has_no_homo_or_gap(self):
        trace, mf = cpu_trace(H2_PLUS, charge=1, spin=1)
        arrays, metadata = terminal_labels(
            TerminalState.from_trace(trace), forces=False, terminal_diagnostics=True, fragments=[[0], [1]]
        )
        info = metadata["terminal_diagnostics"]
        self.assertIsNone(info["error"])
        self.assertIsNone(info["homo_ha"][1])
        self.assertIsNone(info["gap_ha"][1])
        self.assertAlmostEqual(info["lumo_ha"][1], arrays["final_mo_energy_beta"][0])
        self.assertEqual(info["gap_ha_min"], info["gap_ha"][0])
        np.testing.assert_allclose(arrays["final_mo_energy_alpha"], mf.mo_energy[0], rtol=0, atol=1e-6)
        for scheme in ("mulliken", "lowdin"):
            np.testing.assert_allclose(info["fragment_charges"][scheme], [0.5, 0.5], atol=1e-6)
            np.testing.assert_allclose(info["fragment_spins"][scheme], [0.5, 0.5], atol=1e-6)

    def test_fragment_indices_are_checked_against_the_molecule(self):
        trace, _ = cpu_trace()
        arrays, metadata = terminal_labels(TerminalState.from_trace(trace), fragments=[[0], [2]])
        self.assertEqual(arrays, {})
        self.assertIn("0..1", metadata["terminal_diagnostics"]["error"])
        self.assertIn("0..1", metadata["forces"]["error"])
