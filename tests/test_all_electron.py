"""All-electron basis, analytic point charges, and opt-in trace generation."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from pyscf import gto
from scipy.special import erf

from scf_traces import all_electron as ae
from scf_traces.archive import load_trace
from scf_traces.cli import main
from scf_traces.scf import _reference_level
from scf_traces.terminal import TerminalState, molecule, terminal_labels

H2 = [("H", (0, 0, 0)), ("H", (0.2, 0.0, 0.74))]


class AllElectronTest(TestCase):
    def test_basis_and_reconstruction(self):
        self.assertEqual(_reference_level(False, None), ("gth-tzvp", "gth-pbe"))
        self.assertEqual(_reference_level(True, None), ("sigma-tzhf", None))
        self.assertEqual(_reference_level(True, "sigmaTZHF"), ("sigma-tzhf", None))
        with self.assertRaisesRegex(ValueError, "all-electron"):
            _reference_level(False, "sigma-tzhf")
        with self.assertRaisesRegex(ValueError, "all-electron"):
            _reference_level(True, "gth-tzvp")
        with self.assertRaisesRegex(ValueError, "He"):
            ae.orbital_basis(ae.BASIS, [("He", (0, 0, 0))])
        self.assertEqual(ae.orbital_basis("def2-svp", H2), "def2-svp")
        self.assertEqual(
            ae.provenance(ae.BASIS)["basis_sha256"],
            "9c20af814c1a83d9827f8bee807019f6dde029bace67908f2f8f149a1a1b887e",
        )
        atoms = [("C", (0, 0, 0)), ("H", (0, 0, 1.1))]
        mol = gto.M(atom=atoms, basis=ae.orbital_basis(ae.BASIS, atoms), spin=1, verbose=0)
        self.assertEqual(mol.nao, 87 + 46)
        self.assertEqual(mol.nelec, (4, 3))
        restored = molecule(
            [6, 1], mol.atom_coords(), dict(basis=ae.BASIS, pseudopotential=None, charge=0, spin=1)
        )
        np.testing.assert_array_equal(restored.atom_charges(), [6, 1])
        np.testing.assert_allclose(restored.intor("int1e_ovlp"), mol.intor("int1e_ovlp"))

    def test_nuclear_moments(self):
        # Unit-integral s functions give erf(sqrt(alpha) r)/r, including at r=0.
        mol = gto.M(atom="C 0 0 0; H 0 1 0", unit="Bohr", spin=1, basis="sto-3g", verbose=0)
        alpha = np.array([0.25, 3.0, 5000.0])
        sites = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
        probes = gto.fakemol_for_charges(sites, expnt=alpha)
        ref = np.zeros(3)
        for pos, z in zip(mol.atom_coords(), mol.atom_charges()):
            r = np.linalg.norm(sites - pos, axis=1)
            ref -= z * np.divide(erf(np.sqrt(alpha) * r), r, out=2 * np.sqrt(alpha / np.pi), where=r > 0)
        np.testing.assert_allclose(ae.nuclear_moments(mol, probes), ref, rtol=1e-11)
        points = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
        np.testing.assert_allclose(
            ae.nuclear_potential(points, mol.atom_coords(), mol.atom_charges()),
            [-6 - 1 / np.sqrt(2), -3 - 1 / np.sqrt(5)],
        )

    def test_cpu_finite_differences(self):
        with TemporaryDirectory() as d:
            xyz, report = Path(d) / "h2.xyz", Path(d) / "fd.json"
            xyz.write_text("2\nH2\nH 0 0 0\nH 0 0 0.77\n")
            self.assertEqual(
                main(
                    [
                        "fdcheck",
                        str(xyz),
                        "--all-electron",
                        "--atoms",
                        "0",
                        "--device",
                        "cpu",
                        "--output",
                        str(report),
                    ]
                ),
                0,
            )
            result = json.loads(report.read_text())
            self.assertTrue(result["passed"])
            self.assertIsNone(result["settings"]["pseudopotential"])
            self.assertEqual(result["settings"]["basis"], ae.BASIS)
            self.assertEqual(result["settings"]["auxbasis"], ae.AUXBASIS)

    def test_hellmann_feynman_frozen_density(self):
        # Move only the nuclear potential and repulsion. All AO centers stay fixed.
        mol = gto.M(atom="He 0 0 0; H 0.6 0.3 1.4", unit="Bohr", basis="sto-3g", spin=1, verbose=0)
        xyz, z = mol.atom_coords(), mol.atom_charges()
        overlap = mol.intor_symmetric("int1e_ovlp")
        c = np.linalg.inv(np.linalg.cholesky(overlap)).T
        meta = dict(
            mode="uks",
            spin_electrons=[2, 1],
            charge=0,
            spin=1,
            basis="sto-3g",
            pseudopotential=None,
            converged=True,
        )
        state = TerminalState(z, xyz, meta, c, c[:, :1], 0.0, overlap)
        density = state.densities().sum(axis=0)

        def energy(sites):
            e = z[0] * z[1] / np.linalg.norm(sites[0] - sites[1])
            for center, charge in zip(sites, z, strict=True):
                with mol.with_rinv_origin(center):
                    e -= charge * np.sum(density * mol.intor("int1e_rinv"))
            return e

        expected = np.empty_like(xyz)
        for index in np.ndindex(xyz.shape):
            step = np.zeros_like(xyz)
            step[index] = 1e-5
            expected[index] = (energy(xyz - step) - energy(xyz + step)) / 2e-5
        with patch("scf_traces.terminal.cpu_solver", side_effect=AssertionError("unexpected SCF")):
            arrays, labels = terminal_labels(state)
        self.assertEqual(labels["forces"]["method"], "hellmann-feynman")
        self.assertEqual(labels["forces"]["field_source"], "ao_density")
        self.assertNotIn("terminal_diagnostics", labels)
        np.testing.assert_allclose(arrays["forces_ha_bohr"], expected, atol=1e-9, rtol=0)
        meta["converged"] = False
        arrays, labels = terminal_labels(state)
        self.assertNotIn("forces_ha_bohr", arrays)
        self.assertIn("not converged", labels["forces"]["error"])
        meta["pseudopotential"] = "gth-pbe"
        with self.assertRaisesRegex(ValueError, "all-electron"):
            terminal_labels(state, force_method="hellmann-feynman")

    @skipUnless(os.environ.get("SCF_TRACES_TEST_GPU") == "1", "Requires GPU4PySCF")
    def test_default_force_batch_and_resume(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "h2.xyz").write_text("2\nH2\nH 0 0 0\nH 0.2 0 0.82\n")
            manifest = folder / "cases.csv"
            manifest.write_text("id,xyz,charge,spin,mode,output\nh2,h2.xyz,0,0,rks,h2.npz\n")
            args = ["batch", str(manifest), "--all-electron"]
            self.assertEqual(main([*args, "--forces"]), 0)
            trace = load_trace(folder / "h2.npz")
            self.assertEqual(trace.metadata["gaussian_projection"]["density_projection"], "field_preserving")
            self.assertEqual(main([*args, "--density-projection", "field_preserving", "--forces"]), 0)
            self.assertEqual(main([*args, "--density-projection", "charge", "--forces"]), 1)
            self.assertEqual(trace.metadata["forces"]["method"], "hellmann-feynman")
            self.assertEqual(trace.metadata["forces"]["field_source"], "ao_projection_target")
            self.assertNotIn("terminal_diagnostics", trace.metadata)
            self.assertIsNone(trace.final_mo_energy)
            self.assertEqual(main([*args, "--force-method", "hellmann-feynman"]), 0)
            self.assertEqual(main([*args, "--force-method", "analytic"]), 1)
            self.assertEqual(main([*args, "--forces", "--terminal-diagnostics"]), 1)
            # Charge-only data and older archives have no cached AO field.
            del trace.metadata["gaussian_projection"]["final_electronic_field_au"]
            arrays, labels = terminal_labels(TerminalState.from_trace(trace))
            self.assertEqual(labels["forces"]["field_source"], "ao_density")
            np.testing.assert_allclose(arrays["forces_ha_bohr"], trace.forces_ha_bohr, atol=1e-12, rtol=0)

    @skipUnless(os.environ.get("SCF_TRACES_TEST_GPU") == "1", "Requires GPU4PySCF")
    def test_projection_default_preserves_scf_and_ao_only_forces(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            xyz = folder / "h2.xyz"
            xyz.write_text("2\nH2\nH 0 0 0\nH 0.2 0 0.82\n")

            def generate(name, *options):
                path = folder / f"{name}.npz"
                args = ["run", str(xyz), "--all-electron", "--forces", "--output", str(path)]
                self.assertEqual(main([*args, *options]), 0)
                return load_trace(path)

            default = generate("default", "--stability-uks-output", str(folder / "uks.npz"))
            charge = generate("charge", "--density-projection", "charge")
            ao = generate("ao", "--no-gaussian-coefficients")
            self.assertEqual(
                default.metadata["gaussian_projection"]["density_projection"], "field_preserving"
            )
            self.assertEqual(
                charge.metadata["gaussian_projection"].get("density_projection", "charge"), "charge"
            )
            self.assertIsNone(ao.gaussian)
            self.assertNotIn("gaussian_projection", ao.metadata)
            for tr in (charge, ao):
                self.assertEqual(tr.metadata["forces"]["field_source"], "ao_density")
                self.assertAlmostEqual(tr.total_energy_ha, default.total_energy_ha, places=9)
                np.testing.assert_allclose(tr.forces_ha_bohr, default.forces_ha_bohr, rtol=0, atol=1e-9)
            np.testing.assert_allclose(
                charge.gaussian.vks_moments, default.gaussian.vks_moments, rtol=0, atol=1e-9
            )

    @skipUnless(os.environ.get("SCF_TRACES_TEST_GPU") == "1", "Requires GPU4PySCF")
    def test_field_preserving_cli_and_forces(self):
        with TemporaryDirectory() as d:
            xyz, path = Path(d) / "water.xyz", Path(d) / "trace.npz"
            xyz.write_text("3\nH2O\nO 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587\n")
            self.assertEqual(
                main(
                    [
                        "run",
                        str(xyz),
                        "--all-electron",
                        "--force-method",
                        "analytic",
                        "--output",
                        str(path),
                        "--fragment-atoms",
                        "0;1,2",
                    ]
                ),
                0,
            )
            trace = load_trace(path)
            meta = trace.metadata
            self.assertTrue(meta["all_electron"])
            self.assertIsNone(meta["pseudopotential"])
            self.assertEqual(meta["spin_electrons"], [5, 5])
            self.assertEqual(meta["valence_charges"], [8, 1, 1])
            self.assertEqual(meta["auxbasis"], ae.AUXBASIS)
            self.assertEqual(meta["basis"], ae.BASIS)
            self.assertEqual(trace.overlap.shape, (179, 179))
            self.assertEqual(trace.forces_ha_bohr.shape, (3, 3))
            self.assertEqual(meta["forces"]["method"], "gpu4pyscf-analytic")
            self.assertTrue(meta["forces"]["grid_response"])
            self.assertEqual(meta["terminal_diagnostics"]["fragments"], [[0], [1, 2]])
            self.assertAlmostEqual(trace.total_energy_ha, -76.38806157502256, places=7)
            self.assertLess(meta["gaussian_projection"]["max_spin_field_error_au"], 1e-8)
            self.assertEqual(trace.gaussian.vks_moments.shape, (len(trace.steps), 2, 199))
            cpu, checks = terminal_labels(
                TerminalState.from_trace(trace), terminal_diagnostics=True, force_method="analytic"
            )
            self.assertIsNone(checks["forces"]["error"])
            np.testing.assert_allclose(trace.forces_ha_bohr, cpu["forces_ha_bohr"], atol=2e-6, rtol=0)
            np.testing.assert_allclose(
                trace.final_mo_energy[0], cpu["final_mo_energy_alpha"], atol=3e-6, rtol=0
            )

    @skipUnless(os.environ.get("SCF_TRACES_TEST_GPU") == "1", "Requires GPU4PySCF")
    def test_open_shell_batch_and_posthoc(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "oh.xyz").write_text("2\nOH\nO 0 0 0\nH 0 0 0.97\n")
            manifest = folder / "cases.csv"
            manifest.write_text("id,xyz,charge,spin,mode,output\noh,oh.xyz,0,1,uks,oh.npz\n")
            self.assertEqual(
                main(
                    [
                        "batch",
                        str(manifest),
                        "--all-electron",
                        "--basis",
                        "def2-svp",
                    ]
                ),
                0,
            )
            path = folder / "oh.npz"
            trace = load_trace(path)
            self.assertEqual(trace.metadata["spin_electrons"], [5, 4])
            self.assertEqual(trace.metadata["basis"], "def2-svp")
            self.assertIsNone(trace.forces_ha_bohr)
            self.assertEqual(main(["forces", str(path), "--output", str(folder / "copy")]), 0)
            copy = load_trace(folder / "copy" / path.name)
            self.assertEqual(copy.forces_ha_bohr.shape, (2, 3))
            self.assertEqual(copy.metadata["forces"]["source"], "posthoc")
            self.assertEqual(copy.metadata["forces"]["method"], "hellmann-feynman")
            self.assertNotIn("terminal_diagnostics", copy.metadata)
            self.assertEqual(
                main(["forces", str(path), "--output", str(folder / "copy"), "--force-method", "analytic"]), 1
            )
            del trace.metadata["gaussian_projection"]["final_electronic_field_au"]
            arrays, _ = terminal_labels(TerminalState.from_trace(trace))
            np.testing.assert_allclose(copy.forces_ha_bohr, arrays["forces_ha_bohr"], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(copy.gaussian.vks_moments, trace.gaussian.vks_moments)
