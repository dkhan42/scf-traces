import hashlib
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scf_traces.archive import SpinDensity, Step, Trace, load_trace
from scf_traces.cli import main


class CliTest(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.xyz = self.directory / "H2.xyz"
        self.output = self.directory / "trace.npz"
        self.xyz.write_text("2\nH2\nH 0 0 0\nH 0 0 1.2\n", encoding="utf-8")
        self.command = ["run", str(self.xyz), "--output", str(self.output)]
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))

    def test_projection_validation_before_starting_scf(self):
        from scf_traces.scf import run_scf, run_stability_scf

        for solver in (run_scf, run_stability_scf):
            with self.assertRaisesRegex(ValueError, "density_projection"):
                solver([], density_projection="typo")
            with self.assertRaisesRegex(ValueError, "Gaussian coefficients"):
                solver([], gaussian_coefficients=False, density_projection="field_preserving")
        self.assertNotEqual(
            main([*self.command, "--no-gaussian-coefficients", "--density-projection", "field_preserving"]), 0
        )
        self.assertFalse(self.output.exists())

    def test_writes_archive_with_input_provenance(self):
        factor = SpinDensity(np.ones((1, 1)), np.empty((1, 0)))
        trace = Trace(
            metadata={"converged": True, "spin_electrons": [1, 0]},
            atomic_numbers=np.array([1, 1]),
            coordinates_bohr=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]),
            overlap=np.eye(1),
            steps=[Step(1, factor, factor, np.array([-0.5, 0.0]))],
            final_density=factor,
            total_energy_ha=-0.5,
        )
        with patch("scf_traces.cli.run_scf", return_value=trace) as runner:
            result = main([*self.command, "--charge", "1", "--spin", "1", "--label-every", "3", "--recover"])

        self.assertEqual(result, 0, self.stderr.getvalue())
        args, options = runner.call_args
        self.assertEqual(args[0], [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.2))])
        self.assertEqual((options["charge"], options["spin"], options["label_every"]), (1, 1, 3))
        self.assertTrue(options["recover"])
        self.assertEqual(options["density_projection"], "charge")
        result = load_trace(self.output)
        self.assertEqual(result.metadata["xyz_name"], "H2.xyz")
        self.assertEqual(
            result.metadata["xyz_sha256"],
            hashlib.sha256(self.xyz.read_bytes()).hexdigest(),
        )
        self.assertIn("labeled steps = 1", self.stdout.getvalue())

    def test_rejects_invalid_xyz_before_starting_scf(self):
        cases = (
            ("count mismatch", "2\nH2\nH 0 0 0\n"),
            ("multiple frames", "1\nH\nH 0 0 0\n1\nH\nH 0 0 1\n"),
            ("nonfinite coordinate", "1\nH\nH 0 0 nan\n"),
        )
        for name, source in cases:
            with self.subTest(name=name):
                self.xyz.write_text(source, encoding="utf-8")
                with patch("scf_traces.cli.run_scf") as runner:
                    self.assertEqual(main(self.command), 1)
                    runner.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_existing_output_is_preserved_without_overwrite(self):
        self.output.write_bytes(b"original")
        with patch("scf_traces.cli.run_scf") as runner:
            self.assertEqual(main(self.command), 1)
            runner.assert_not_called()
        self.assertEqual(self.output.read_bytes(), b"original")
        self.assertIn("Output already exists", self.stderr.getvalue())

    def test_rks_rejects_nonzero_spin(self):
        self.assertEqual(main([*self.command, "--mode", "rks", "--spin", "1"]), 1)
        self.assertIn("RKS requires zero spin", self.stderr.getvalue())
        self.assertFalse(self.output.exists())


class CliForcesTest(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.xyz = self.directory / "HeH.xyz"
        self.xyz.write_text("2\nHeH+\nHe 0 0 0\nH 0 0 0.85\n", encoding="utf-8")
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))

    def _run(self, *options, trace=None):
        from _cpu_trace import cpu_trace

        output = self.directory / "trace.npz"
        trace = trace or cpu_trace()[0]
        with patch("scf_traces.cli.run_scf", return_value=trace):
            status = main(["run", str(self.xyz), "--output", str(output), "--charge", "1", *options])
        return status, output

    def test_forces_are_added_only_on_request(self):
        status, output = self._run()
        self.assertEqual(status, 0, self.stderr.getvalue())
        with np.load(output) as arrays:
            self.assertNotIn("forces_ha_bohr", arrays.files)
        self.assertNotIn("forces", load_trace(output).metadata)
        output.unlink()

        status, output = self._run("--forces", "--grid-response")
        self.assertEqual(status, 0, self.stderr.getvalue())
        trace = load_trace(output)
        info = trace.metadata["forces"]
        self.assertEqual((info["source"], info["grid_response"], info["error"]), ("inline", True, None))
        self.assertEqual(trace.forces_ha_bohr.shape, (2, 3))
        self.assertAlmostEqual(trace.forces_ha_bohr[:, 2].sum(), 0, places=8)
        self.assertIsNone(trace.metadata["terminal_diagnostics"]["error"])  # --forces implies diagnostics.
        self.assertIsNone(trace.metadata["terminal_diagnostics"]["fragments"])
        self.assertIn("forces | max |F|", self.stdout.getvalue())

    def test_failed_forces_keep_the_archive_and_fail_the_command(self):
        from _cpu_trace import cpu_trace

        trace = cpu_trace()[0]
        trace.total_energy_ha += 1e-6
        status, output = self._run("--forces", trace=trace)
        self.assertEqual(status, 1)
        result = load_trace(output)
        self.assertIsNone(result.forces_ha_bohr)
        self.assertIn("differs from total_energy_ha", result.metadata["forces"]["error"])
        self.assertIn("Forces not stored", self.stderr.getvalue())

    def test_stability_workflow_adds_forces_to_both_archives(self):
        from _cpu_trace import H2_PLUS, cpu_trace

        rks, uks = cpu_trace()[0], cpu_trace(H2_PLUS, charge=1, spin=1)[0]
        rks.metadata["rks_stability"] = "unstable"
        rks_path, uks_path = self.directory / "rks.npz", self.directory / "uks.npz"
        with patch("scf_traces.cli.run_stability_scf", return_value=(rks, uks)):
            status = main(
                [
                    "run",
                    str(self.xyz),
                    "--output",
                    str(rks_path),
                    "--stability-uks-output",
                    str(uks_path),
                    "--forces",
                ]
            )
        self.assertEqual(status, 0, self.stderr.getvalue())
        for path in (rks_path, uks_path):
            trace = load_trace(path)
            self.assertIsNone(trace.metadata["forces"]["error"])
            self.assertEqual(trace.forces_ha_bohr.shape, (2, 3))

    def test_fragment_atoms_add_diagnostics_without_forces(self):
        status, output = self._run("--fragment-atoms", "0;1")
        self.assertEqual(status, 0, self.stderr.getvalue())
        trace = load_trace(output)
        self.assertNotIn("forces", trace.metadata)
        self.assertIsNone(trace.forces_ha_bohr)
        self.assertEqual(trace.final_mo_energy.shape, (2, len(trace.overlap)))
        self.assertEqual(trace.metadata["terminal_diagnostics"]["fragments"], [[0], [1]])
        self.assertIn("Mulliken fragment charges", self.stdout.getvalue())

    def test_invalid_fragment_atoms_fail_before_the_scf(self):
        with patch("scf_traces.cli.run_scf") as runner:
            status = main(
                ["run", str(self.xyz), "--output", str(self.directory / "x.npz"), "--fragment-atoms", "0;5"]
            )
        self.assertEqual(status, 1)
        runner.assert_not_called()
        self.assertIn("0..1", self.stderr.getvalue())
