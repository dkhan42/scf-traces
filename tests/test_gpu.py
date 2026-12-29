import os
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from scf_traces.archive import load_trace
from scf_traces.cli import main


@skipUnless(
    os.environ.get("SCF_TRACES_TEST_GPU") == "1",
    "set SCF_TRACES_TEST_GPU=1 for GPU tests",
)
class GpuTraceTest(TestCase):
    def _run_case(self, xyz_text, *options, expected_status=0):
        with TemporaryDirectory() as directory:
            xyz = Path(directory) / "molecule.xyz"
            output = Path(directory) / "trace.npz"
            xyz.write_text(xyz_text, encoding="utf-8")
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(["run", str(xyz), "--output", str(output), *options])
            self.assertEqual(status, expected_status, stdout.getvalue() + stderr.getvalue())
            return load_trace(output)

    def test_density_fitting_uses_same_coulomb_build_for_newton_and_labels(self):
        from pyscf import dft, gto

        trace = self._run_case(
            "2\nHeH+\nHe 0 0 0\nH 0 0 0.85\n",
            "--charge",
            "1",
            "--max-cycle",
            "1",
            "--save-fock",
        )
        self.assertTrue(trace.metadata["density_fit"])
        self.assertGreater(trace.metadata["newton_cycles"], 0)
        mol = gto.M(atom="He 0 0 0; H 0 0 0.85", charge=1, basis="gth-tzvp", pseudo="gth-pbe", verbose=0)
        ref = dft.RKS(mol, xc="PBE").density_fit(auxbasis=trace.metadata["auxbasis"])
        ref.grids.level = 3
        ref.conv_tol = 1e-10
        self.assertAlmostEqual(ref.kernel(), trace.total_energy_ha, places=7)
        self.assertEqual(ref.with_df.get_naoaux(), trace.metadata["n_aux"])
        hcore = ref.get_hcore()
        for step in trace.steps:
            density = step.density_in.matrices(mol.nao).sum(axis=0)
            expected = hcore + ref.get_veff(mol, dm=density)
            np.testing.assert_allclose(step.fock_in_ha[0], expected, rtol=0, atol=1e-8)

    def test_restricted_labels_match_independent_raw_fock_solves(self):
        from pyscf import dft, gto

        trace = self._run_case(
            "2\nHeH+\nHe 0 0 0\nH 0 0 0.85\n", "--charge", "1", "--no-density-fit", "--save-fock"
        )
        self.assertFalse(trace.metadata["density_fit"])
        self.assertTrue(trace.metadata["converged"])
        self.assertEqual(trace.metadata["mode"], "rks")
        self.assertEqual(trace.metadata["spin_electrons"], [1, 1])
        self.assertEqual(trace.metadata["basis"], "gth-tzvp")
        self.assertEqual(
            [step.index for step in trace.steps],
            list(range(1, trace.metadata["scf_cycles"] + 1)),
        )

        mol = gto.M(
            atom="He 0 0 0; H 0 0 0.85",
            unit="Angstrom",
            charge=1,
            spin=0,
            basis="gth-tzvp",
            pseudo="gth-pbe",
            verbose=0,
        )
        reference = dft.RKS(mol, xc="PBE")
        reference.chkfile = None
        reference.grids.level = 3
        overlap = reference.get_ovlp()
        hcore = reference.get_hcore()
        np.testing.assert_allclose(trace.overlap, overlap, rtol=0, atol=1e-9)
        np.testing.assert_allclose(trace.coordinates_bohr, mol.atom_coords(), rtol=0, atol=1e-9)

        for step in trace.steps:
            with self.subTest(step=step.index):
                density_in = step.density_in.matrices(mol.nao).sum(axis=0)
                fock = hcore + reference.get_veff(mol, dm=density_in)
                eigenvalues, coeff = reference.eig(fock, overlap)
                density = coeff[:, :1] @ coeff[:, :1].T
                np.testing.assert_allclose(step.fock_in_ha, np.stack((fock, fock)), rtol=0, atol=1e-8)
                np.testing.assert_allclose(step.band_energy_ha, [eigenvalues[0]] * 2, rtol=0, atol=1e-8)
                np.testing.assert_allclose(
                    step.density_out.matrices(mol.nao),
                    np.stack((density, density)),
                    rtol=0,
                    atol=1e-8,
                )

        self.assertTrue(
            any(
                np.linalg.norm(before.density_out.matrices(mol.nao) - after.density_in.matrices(mol.nao))
                > 1e-7
                for before, after in zip(trace.steps, trace.steps[1:])
            ),
            "The test case should exercise a DIIS update that differs from the raw KS update",
        )
        reference.conv_tol = 1e-10
        reference.kernel()
        self.assertTrue(reference.converged)
        self.assertAlmostEqual(trace.total_energy_ha, reference.e_tot, places=8)

    def test_open_shell_stride_keeps_empty_beta_channel(self):
        trace = self._run_case(
            "2\nH2+\nH 0 0 0\nH 0 0 1.2\n",
            "--charge",
            "1",
            "--spin",
            "1",
            "--label-every",
            "2",
        )
        self.assertTrue(trace.metadata["converged"])
        self.assertEqual(trace.metadata["mode"], "uks")
        self.assertEqual(trace.metadata["spin_electrons"], [1, 0])
        self.assertEqual(
            [step.index for step in trace.steps],
            list(range(1, trace.metadata["scf_cycles"] + 1, 2)),
        )
        n_ao = len(trace.overlap)
        for step in trace.steps:
            matrices = step.density_out.matrices(n_ao)
            counts = np.einsum("sij,ji->s", matrices, trace.overlap)
            np.testing.assert_allclose(counts, [1, 0], rtol=0, atol=1e-9)
            self.assertEqual(step.density_out.beta.shape, (n_ao, 0))
            self.assertEqual(step.band_energy_ha[1], 0)
            self.assertIsNone(step.fock_in_ha)
        self.assertEqual(trace.final_density.beta.shape, (n_ao, 0))

    def test_broken_symmetry_allows_distinct_densities_at_equal_spin_counts(self):
        from pyscf import dft, gto

        xyz = "2\nStretched H2\nH 0 0 0\nH 0 0 3.0\n"
        restricted = self._run_case(xyz)
        broken = self._run_case(xyz, "--broken-symmetry", "--save-fock")
        self.assertTrue(restricted.metadata["converged"])
        self.assertTrue(broken.metadata["converged"])
        self.assertEqual(restricted.metadata["spin_electrons"], [1, 1])
        self.assertEqual(broken.metadata["spin_electrons"], [1, 1])
        self.assertEqual(broken.metadata["mode"], "uks")
        self.assertEqual(broken.metadata["initial_guess"], "broken_symmetry")
        rks_alpha, rks_beta = restricted.final_density.matrices(len(restricted.overlap))
        uks_alpha, uks_beta = broken.final_density.matrices(len(broken.overlap))
        np.testing.assert_array_equal(rks_alpha, rks_beta)
        self.assertGreater(np.linalg.norm(uks_alpha - uks_beta), 0.1)

        mol = gto.M(
            atom="H 0 0 0; H 0 0 3.0",
            unit="Angstrom",
            basis="gth-tzvp",
            pseudo="gth-pbe",
            verbose=0,
        )
        reference = dft.UKS(mol, xc="PBE").density_fit(auxbasis=broken.metadata["auxbasis"])
        reference.grids.level = 3
        self._assert_uks_labels(broken, reference)

    def _assert_uks_labels(self, trace, reference):
        mol = reference.mol
        overlap = reference.get_ovlp()
        hcore = reference.get_hcore()
        for step in trace.steps:
            with self.subTest(step=step.index):
                density_in = step.density_in.matrices(mol.nao)
                fock = hcore + reference.get_veff(mol, dm=density_in)
                eigenvalues, coeff = reference.eig(fock, overlap)
                occupied = coeff[:, :, :1]
                density = occupied @ occupied.transpose(0, 2, 1)
                np.testing.assert_allclose(step.fock_in_ha, fock, rtol=0, atol=1e-8)
                np.testing.assert_allclose(step.band_energy_ha, eigenvalues[:, 0], rtol=0, atol=1e-8)
                np.testing.assert_allclose(step.density_out.matrices(mol.nao), density, rtol=0, atol=1e-8)

    def test_rks_stability_seeds_a_separate_uks_trace(self):
        from pyscf import dft, gto

        for distance, stability in ((0.741, "stable"), (3.0, "unstable")):
            with self.subTest(distance=distance), TemporaryDirectory() as directory:
                root = Path(directory)
                xyz = root / "H2.xyz"
                xyz.write_text(f"2\nH2\nH 0 0 0\nH 0 0 {distance}\n", encoding="utf-8")
                rks_path, uks_path = root / "rks.npz", root / "uks.npz"
                stdout, stderr = StringIO(), StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    status = main(
                        [
                            "run",
                            str(xyz),
                            "--output",
                            str(rks_path),
                            "--stability-uks-output",
                            str(uks_path),
                            "--save-fock",
                        ]
                    )
                self.assertEqual(status, 0, stdout.getvalue() + stderr.getvalue())

                rks = load_trace(rks_path)
                self.assertTrue(rks.metadata["density_fit"])
                self.assertTrue(rks.metadata["converged"])
                self.assertEqual(rks.metadata["rks_stability"], stability)
                if stability == "stable":
                    self.assertEqual(rks.metadata["lowest_energy_branch"], "rks")
                    self.assertFalse(uks_path.exists())
                    continue

                uks = load_trace(uks_path)
                self.assertTrue(uks.metadata["density_fit"])
                self.assertEqual(rks.metadata["stability_uks_archive"], uks_path.name)
                self.assertEqual(rks.metadata["lowest_energy_branch"], "uks")
                self.assertEqual(uks.metadata["initial_guess"], "rks_instability")
                self.assertTrue(uks.metadata["converged"])
                self.assertLess(uks.total_energy_ha, rks.total_energy_ha - 0.05)
                self.assertEqual(uks.metadata["spin_electrons"], rks.metadata["spin_electrons"])
                mol = gto.M(
                    atom=f"H 0 0 0; H 0 0 {distance}",
                    basis="gth-tzvp",
                    pseudo="gth-pbe",
                    verbose=0,
                )
                reference = dft.UKS(mol, xc="PBE").density_fit(auxbasis=uks.metadata["auxbasis"])
                reference.grids.level = 3
                self._assert_uks_labels(uks, reference)

    def test_iteration_limit_writes_marked_trace_and_returns_failure(self):
        trace = self._run_case(
            "2\nHeH+\nHe 0 0 0\nH 0 0 0.85\n",
            "--charge",
            "1",
            "--max-cycle",
            "1",
            "--newton-max-cycle",
            "0",
            expected_status=1,
        )
        self.assertFalse(trace.metadata["converged"])
        self.assertEqual(trace.metadata["scf_cycles"], 1)
        self.assertEqual([step.index for step in trace.steps], [1])
        self.assertTrue(np.isfinite(trace.total_energy_ha))

    def test_newton_fallback_labels_use_the_density_entering_each_macrocycle(self):
        from pyscf import dft, gto

        xyz = "2\nStretched H2\nH 0 0 0\nH 0 0 3.0\n"
        options = ("--broken-symmetry", "--max-cycle", "2", "--label-every", "2")
        diis_only = self._run_case(xyz, *options, "--newton-max-cycle", "0", expected_status=1)
        trace = self._run_case(xyz, *options, "--save-fock")
        self.assertTrue(trace.metadata["converged"])
        self.assertEqual(trace.metadata["diis_cycles"], 2)
        self.assertGreater(trace.metadata["newton_cycles"], 0)
        self.assertEqual(trace.metadata["scf_cycles"], 2 + trace.metadata["newton_cycles"])
        self.assertEqual(
            [step.index for step in trace.steps],
            list(range(1, trace.metadata["scf_cycles"] + 1, 2)),
        )
        n_ao = len(trace.overlap)
        self.assertEqual(trace.steps[1].index, 3)
        first_newton_density = trace.steps[1].density_in.matrices(n_ao)
        np.testing.assert_allclose(
            first_newton_density,
            trace.steps[0].density_out.matrices(n_ao),
            rtol=0,
            atol=1e-10,
        )
        self.assertGreater(
            np.linalg.norm(first_newton_density - diis_only.final_density.matrices(n_ao)),
            1e-6,
        )

        mol = gto.M(
            atom="H 0 0 0; H 0 0 3.0",
            unit="Angstrom",
            basis="gth-tzvp",
            pseudo="gth-pbe",
            verbose=0,
        )
        reference = dft.UKS(mol, xc="PBE").density_fit(auxbasis=trace.metadata["auxbasis"])
        reference.grids.level = 3
        self._assert_uks_labels(trace, reference)
        baseline = self._run_case(xyz, "--broken-symmetry", "--newton-max-cycle", "0")
        self.assertAlmostEqual(trace.total_energy_ha, baseline.total_energy_ha, places=8)
        alpha, beta = trace.final_density.matrices(n_ao)
        self.assertGreater(np.linalg.norm(alpha - beta), 0.1)

    def test_newton_stationary_density_can_fail_raw_fock_convergence(self):
        trace = self._run_case(
            "2\nStretched LiF\nLi 0 0 0\nF 0 0 8.0\n",
            "--max-cycle",
            "1",
            "--label-every",
            "5",
            expected_status=1,
        )
        self.assertGreater(trace.metadata["newton_cycles"], 0)
        self.assertTrue(trace.metadata["solver_converged"])
        self.assertFalse(trace.metadata["converged"])
        self.assertGreater(
            trace.metadata["terminal_density_residual"],
            trace.metadata["density_residual_tol"],
        )

    def test_newton_error_preserves_the_diis_archive(self):
        xyz = "2\nHeH+\nHe 0 0 0\nH 0 0 0.85\n"
        with patch("gpu4pyscf.scf.soscf.newton", side_effect=RuntimeError("no response")):
            trace = self._run_case(xyz, "--charge", "1", "--max-cycle", "1", expected_status=1)

        self.assertFalse(trace.metadata["converged"])
        self.assertEqual(trace.metadata["newton_error"], "RuntimeError: no response")
        self.assertEqual(trace.metadata["newton_cycles"], 0)
        self.assertEqual([step.index for step in trace.steps], [1])

    def test_smearing_recovery_inherits_python_api_coulomb_method(self):
        from gpu4pyscf.scf.smearing import smearing

        from scf_traces.scf import run_scf

        atoms = [("He", (0, 0, 0)), ("H", (0, 0, 0.85))]
        for kwargs, fitted in (({}, True), ({"density_fit": False}, False)):
            with (
                self.subTest(fitted=fitted),
                patch("scf_traces.scf._run_newton", side_effect=RuntimeError("force smearing recovery")),
                patch("gpu4pyscf.scf.smearing.smearing", wraps=smearing) as warm_start,
            ):
                trace = run_scf(atoms, charge=1, max_cycle=1, recover=True, **kwargs)
                self.assertEqual(trace.metadata["density_fit"], fitted)
                self.assertGreater(warm_start.call_count, 0)
                for call in warm_start.call_args_list:
                    self.assertEqual(getattr(call.args[0], "with_df", None) is not None, fitted)

    def test_recovery_keeps_integer_raw_fock_labels(self):
        from scipy.linalg import eigh

        from scf_traces import scf

        run_newton = scf._run_newton

        def limit_first_newton(*args, **kwargs):
            # Exercise actual recovery labels even if DIIS/Newton on this GPU
            # would ordinarily converge before reaching the restart.
            if kwargs.get("conv_tol_grad") is None:
                kwargs["max_cycle"] = 1
            return run_newton(*args, **kwargs)

        with patch.object(scf, "_run_newton", limit_first_newton):
            trace = self._run_case(
                "2\nStretched CO+\nC 0 0 -0.892\nO 0 0 0.892\n",
                "--charge",
                "1",
                "--spin",
                "1",
                "--mode",
                "uks",
                "--max-cycle",
                "1",
                "--no-density-fit",
                "--recover",
                "--save-fock",
            )
        meta = trace.metadata
        self.assertTrue(meta["converged"])
        self.assertEqual(meta["spin_electrons"], [5, 4])
        self.assertEqual(meta["recovery_attempts"][-1]["method"], "aufbau_restart")
        self.assertTrue(meta["recovery_attempts"][-1]["converged"])
        offset = meta["diis_cycles"] + meta["newton_cycles"]
        recovery_steps = [step for step in trace.steps if step.index > offset]
        self.assertEqual(len(recovery_steps), meta["recovery_cycles"])
        self.assertGreater(len(recovery_steps), 0)

        for step in recovery_steps:
            for spin, count in enumerate(meta["spin_electrons"]):
                energies, coeff = eigh(step.fock_in_ha[spin], trace.overlap)
                occupied = coeff[:, :count]
                np.testing.assert_allclose(
                    step.density_out.matrices(len(trace.overlap))[spin],
                    occupied @ occupied.T,
                    rtol=0,
                    atol=1e-8,
                )
                self.assertAlmostEqual(step.band_energy_ha[spin], energies[:count].sum(), places=8)

    def test_forces_of_gpu_reference_match_cpu_finite_differences(self):
        from pyscf import dft, gto

        cases = (
            ("2\nHeH+\nHe 0 0 0\nH 0 0 0.85\n", ("--charge", "1"), "He 0 0 0; H 0 0 0.85", 1, 0),
            ("2\nH2+\nH 0 0 0\nH 0 0 1.2\n", ("--charge", "1", "--spin", "1"), "H 0 0 0; H 0 0 1.2", 1, 1),
        )
        for xyz, options, atom, charge, spin in cases:
            with self.subTest(atom=atom):
                trace = self._run_case(xyz, *options, "--forces", "--fragment-atoms", "0;1")
                diagnostics = trace.metadata["terminal_diagnostics"]
                self.assertIsNone(diagnostics["error"])
                self.assertAlmostEqual(sum(diagnostics["fragment_charges"]["mulliken"]), charge, places=8)
                self.assertAlmostEqual(sum(diagnostics["fragment_spins"]["lowdin"]), spin, places=8)
                self.assertEqual(diagnostics["homo_ha"][1] is None, spin == 1)
                info = trace.metadata["forces"]
                self.assertIsNone(info["error"])
                self.assertTrue(info["grid_response"])
                self.assertLess(abs(info["restart_de_ha"]), 1e-9)
                mol = gto.M(
                    atom=atom, charge=charge, spin=spin, basis="gth-tzvp", pseudo="gth-pbe", verbose=0
                )
                solver = dft.RKS if spin == 0 else dft.UKS
                energies = []
                for sign in (1, -1):
                    coords = mol.atom_coords()
                    coords[1, 2] += sign * 1e-3
                    moved = solver(mol.set_geom_(coords, unit="Bohr", inplace=False), xc="PBE")
                    moved = moved.density_fit(auxbasis=trace.metadata["auxbasis"])
                    moved.grids.level = 3
                    moved.conv_tol = 1e-10
                    energies.append(moved.kernel())
                fd = -(energies[0] - energies[1]) / 2e-3
                self.assertAlmostEqual(trace.forces_ha_bohr[1, 2], fd, delta=1e-6)
                np.testing.assert_allclose(trace.forces_ha_bohr.sum(axis=0), 0, atol=1e-8)

    def test_stability_workflow_forces_cover_both_branches(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            xyz = root / "H2.xyz"
            xyz.write_text("2\nH2\nH 0 0 0\nH 0 0 3.0\n", encoding="utf-8")
            rks_path, uks_path = root / "rks.npz", root / "uks.npz"
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(
                    [
                        "run",
                        str(xyz),
                        "--output",
                        str(rks_path),
                        "--stability-uks-output",
                        str(uks_path),
                        "--forces",
                    ]
                )
            self.assertEqual(status, 0, stdout.getvalue() + stderr.getvalue())
            # Each archive gets the forces of its own terminal state, whichever branch
            # the stability-seeded UKS run reaches.
            for trace in (load_trace(rks_path), load_trace(uks_path)):
                self.assertIsNone(trace.metadata["forces"]["error"])
                self.assertLess(abs(trace.metadata["forces"]["restart_de_ha"]), 1e-8)
                self.assertEqual(trace.forces_ha_bohr.shape, (2, 3))
                np.testing.assert_allclose(trace.forces_ha_bohr.sum(axis=0), 0, atol=1e-8)
                np.testing.assert_allclose(trace.forces_ha_bohr[:, :2], 0, atol=1e-8)

    def test_fdcheck_on_gpu_energies_matches_cpu_forces(self):
        import json

        with TemporaryDirectory() as directory:
            xyz = Path(directory) / "HeH.xyz"
            report = Path(directory) / "report.json"
            xyz.write_text("2\nHeH+\nHe 0 0 0\nH 0 0 0.85\n", encoding="utf-8")
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(
                    [
                        "fdcheck",
                        str(xyz),
                        "--charge",
                        "1",
                        "--device",
                        "gpu",
                        "--atoms",
                        "1",
                        "--output",
                        str(report),
                    ]
                )
            self.assertEqual(status, 0, stdout.getvalue() + stderr.getvalue())
            result = json.loads(report.read_text())
        self.assertEqual(result["settings"]["device"], "gpu")
        self.assertLess(abs(result["cpu_restart"]["restart_de_ha"]), 1e-8)
        self.assertLess(result["max_abs_difference_ha_bohr"]["grid_response_true"], 1e-6)
