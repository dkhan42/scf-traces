import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scf_traces.cli import main


class FiniteDifferenceCheckTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))

    def _check(self, xyz, *options):
        path = self.root / "molecule.xyz"
        path.write_text(xyz, encoding="utf-8")
        report = self.root / "report.json"
        status = main(["fdcheck", str(path), "--output", str(report), *options])
        return status, json.loads(report.read_text())

    def test_restricted_cation_passes_with_grid_response(self):
        status, report = self._check("2\nHeH+\nHe 0 0 0\nH 0 0 0.85\n", "--charge", "1", "--atoms", "1")
        self.assertEqual(status, 0, self.stderr.getvalue())
        self.assertTrue(report["passed"])
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["atoms"], [1])
        self.assertEqual(len(report["displacements"]), 6)
        self.assertTrue(report["displaced_converged"])
        self.assertLess(report["max_abs_difference_ha_bohr"]["grid_response_true"], 1e-6)
        self.assertGreater(report["max_abs_difference_ha_bohr"]["grid_response_false"], 1e-5)
        self.assertLess(report["max_abs_second_order_ha"], 1e-5)
        self.assertLess(abs(report["cpu_restart"]["restart_de_ha"]), 1e-9)
        self.assertEqual(report["settings"]["mode"], "rks")
        self.assertIn("passed", self.stdout.getvalue())

    def test_unrestricted_empty_beta_and_strict_tolerance(self):
        xyz = "2\nH2+\nH 0 0 0\nH 0 0 1.2\n"
        status, report = self._check(xyz, "--charge", "1", "--spin", "1", "--atoms", "0")
        self.assertEqual(status, 0, self.stderr.getvalue())
        self.assertEqual(report["settings"]["mode"], "uks")
        status, report = self._check(
            xyz, "--charge", "1", "--spin", "1", "--atoms", "0", "--no-grid-response", "--tolerance", "1e-9"
        )
        self.assertEqual(status, 1)
        self.assertFalse(report["passed"])
        self.assertIn("exceeds", report["failures"][0])
        self.assertFalse(report["settings"]["grid_response"])

    def test_rejects_atoms_outside_the_molecule(self):
        path = self.root / "molecule.xyz"
        path.write_text("2\nH2+\nH 0 0 0\nH 0 0 1.2\n", encoding="utf-8")
        self.assertEqual(main(["fdcheck", str(path), "--charge", "1", "--spin", "1", "--atoms", "2"]), 1)
        self.assertIn("0..1", self.stderr.getvalue())

    def test_reference_archive_seeds_the_branch_and_must_match(self):
        from _cpu_trace import HEH_PLUS, cpu_trace

        from scf_traces.archive import save_trace

        archive = self.root / "heh.npz"
        save_trace(archive, cpu_trace(HEH_PLUS, charge=1)[0])
        xyz = "2\nHeH+\nHe 0 0 0\nH 0 0 0.85\n"
        status, report = self._check(xyz, "--charge", "1", "--atoms", "1", "--reference", str(archive))
        self.assertEqual(status, 0, self.stderr.getvalue())
        self.assertEqual(report["reference_seed"], "density")
        self.assertFalse(report["reference_newton"])
        path = self.root / "moved.xyz"
        path.write_text("2\nHeH+\nHe 0 0 0\nH 0 0 0.9\n", encoding="utf-8")
        self.assertEqual(main(["fdcheck", str(path), "--charge", "1", "--reference", str(archive)]), 1)
        self.assertIn("different geometry", self.stderr.getvalue())
