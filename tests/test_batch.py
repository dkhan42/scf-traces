import copy
import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scf_traces.archive import GaussianPairs, SpinDensity, Step, Trace, load_trace
from scf_traces.batch import read_manifest, run_batch
from scf_traces.cli import main

MANIFEST = """id,xyz,charge,spin,mode,output,fragment_atoms,dataset,split
a,xyz/a.xyz,1,1,uks,out/a.npz,0;1,toy,train
b,xyz/b.xyz,0,0,auto,out/b.npz,,toy,val
c,xyz/c.xyz,0,0,rks,out/c.npz,,toy,test
"""


def _trace(converged=True, recovered=False):
    factor = SpinDensity(np.ones((1, 1)), np.empty((1, 0)))
    metadata = {"converged": converged, "spin_electrons": [1, 0], "scf_cycles": 3}
    if recovered:
        metadata["recovery_attempts"] = []
    return Trace(
        metadata,
        np.array([1, 1]),
        np.array([[0.0, 0, 0], [0, 0, 2.0]]),
        np.eye(1),
        [Step(1, factor, factor, np.array([-0.5, 0.0]))],
        factor,
        -0.5,
    )


class BatchTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / "xyz").mkdir()
        for name in "abc":
            (self.root / "xyz" / f"{name}.xyz").write_text(f"2\n{name}\nH 0 0 0\nH 0 0 1.{ord(name)}\n")
        self.manifest = self.root / "cases.csv"
        self.manifest.write_text(MANIFEST, encoding="utf-8")
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.calls = []

    def _fake_scf(self, unconverged=()):
        def run_scf(atoms, **options):
            self.calls.append(options)
            name = "abc"[[1.97, 1.98, 1.99].index(round(atoms[1][1][2], 2))]
            trace = _trace(
                converged=name not in unconverged or options["recover"], recovered=options["recover"]
            )
            trace.metadata.update(charge=options["charge"], spin=options.get("spin", 0))
            if options.get("all_electron"):
                trace.metadata.update(basis=options["basis"], pseudopotential=None)
            if options["gaussian_coefficients"]:
                values, scalar = np.zeros((1, 2, 1)), np.zeros((1, 2))
                trace.gaussian = GaussianPairs(
                    np.array([1]), values, scalar, values, scalar, scalar, values, values[0]
                )
                trace.metadata["gaussian_projection"] = {"format_version": 1, "n_functions": 1}
                if options["density_projection"] == "field_preserving":
                    trace.metadata["gaussian_projection"]["density_projection"] = "field_preserving"
            return copy.deepcopy(trace)

        return run_scf

    def _batch(self, *options, unconverged=()):
        def diagnostics(trace, args):
            trace.metadata["terminal_diagnostics"] = {
                "error": None,
                "fragments": args.fragment_atoms,
                "gap_ha_min": 0.1,
                "fragment_charges": None,
            }

        with (
            patch("scf_traces.cli.run_scf", side_effect=self._fake_scf(unconverged)),
            patch("scf_traces.cli._attach_terminal", side_effect=diagnostics),
        ):
            return main(["batch", str(self.manifest), *map(str, options)])

    def _log(self, shard=0, shards=1):
        path = self.root / "batch-logs" / f"cases.shard-{shard}-of-{shards}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_batch_separates_reference_levels(self):
        self.assertEqual(self._batch("--all-electron"), 0)
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(all(c["all_electron"] and c["basis"] == "sigma-tzhf" for c in self.calls))
        self.calls.clear()
        self.assertEqual(self._batch("--all-electron", "--basis", "sigmaTZHF"), 0)
        self.assertEqual(self._batch(), 1)
        self.assertEqual(self._batch("--all-electron", "--basis", "def2-svp"), 1)
        self.assertEqual(self.calls, [])
        self.assertIn("pseudopotential", self._log()[-1]["error"])
        self.assertEqual(self._batch("--output-root", self.root / "second"), 0)
        self.assertEqual(self._batch("--output-root", self.root / "second", "--all-electron"), 1)
        self.assertEqual(len(self.calls), 3)

    def test_density_projection_propagates_and_cannot_reuse_old_fit(self):
        self.assertEqual(self._batch("--shards", 3), 0)
        old = (self.root / "out/a.npz").read_bytes()
        self.assertEqual(self._batch("--density-projection", "field_preserving"), 1)
        self.assertIn("density_projection", self._log()[-3]["error"])
        self.assertEqual(old, (self.root / "out/a.npz").read_bytes())
        self.assertEqual(
            [c["density_projection"] for c in self.calls], ["charge", "field_preserving", "field_preserving"]
        )

    def test_all_electron_default_and_explicit_charge_on_resume(self):
        args = ["--all-electron", "--shards", 3]
        self.assertEqual(self._batch(*args, "--density-projection", "charge"), 0)
        self.assertEqual(self.calls[-1]["density_projection"], "charge")
        self.assertEqual(self._batch(*args), 1)
        self.assertIn("requested field_preserving", self._log(shards=3)[-1]["error"])
        self.assertEqual(self._batch(*args, "--density-projection", "charge"), 0)
        self.assertEqual(len(self.calls), 1)
        for options in (["--density-projection", "charge"], ["--density-projection=charge"]):
            self.assertEqual(
                run_batch(self.manifest, shards=3, shard=0, all_electron=True, options=options), 0
            )
            self.assertEqual(self._log(shards=3)[-1]["status"], "existing")
        self.assertEqual(self._batch(*args, "--output-root", self.root / "new"), 0)
        self.assertEqual(self.calls[-1]["density_projection"], "field_preserving")
        self.assertEqual(
            self._batch(*args, "--output-root", self.root / "ao", "--no-gaussian-coefficients"), 0
        )
        self.assertFalse(self.calls[-1]["gaussian_coefficients"])

    def test_runs_shards_passes_case_metadata_and_retries_with_recovery(self):
        self.assertEqual(
            self._batch("--shards", 2, "--shard", 0, unconverged={"c"}), 0, self.stderr.getvalue()
        )
        records = self._log(0, 2)
        self.assertEqual([r["id"] for r in records], ["a", "c"])
        self.assertEqual([r["status"] for r in records], ["converged", "converged"])
        self.assertEqual([a["options"] for a in records[1]["attempts"]], [[], ["--recover", "--overwrite"]])
        trace = load_trace(self.root / "out" / "a.npz")
        self.assertEqual(trace.metadata["case"], {"id": "a", "dataset": "toy", "split": "train"})
        self.assertEqual(trace.metadata["charge"], 1)
        self.assertEqual(self.calls[0]["spin"], 1)
        self.assertEqual(trace.metadata["terminal_diagnostics"]["fragments"], [[0], [1]])
        self.assertFalse((self.root / "out" / "b.npz").exists())

        # A rerun skips converged rows without calling the solver.
        self.calls.clear()
        self.assertEqual(self._batch("--shards", 2, "--shard", 0), 0)
        self.assertEqual([r["status"] for r in self._log(0, 2)[2:]], ["existing", "existing"])
        self.assertEqual(self.calls, [])

    def test_failed_rows_are_logged_and_set_the_exit_status(self):
        (self.root / "out").mkdir()
        (self.root / "out" / "b.npz").write_bytes(b"not an archive")
        status = self._batch("--recover", unconverged={"c"})
        records = {r["id"]: r for r in self._log()}
        self.assertEqual(status, 1)
        self.assertEqual(records["b"]["status"], "failed")
        self.assertIn("error", records["b"])
        self.assertEqual((self.root / "out" / "b.npz").read_bytes(), b"not an archive")
        self.assertEqual(records["c"]["status"], "converged")
        self.assertTrue(all(call["recover"] for call in self.calls))

    def test_unrecovered_existing_archive_is_retried_and_recovered_one_is_final(self):
        from scf_traces.archive import save_trace

        for name, recovered in (("b", False), ("c", True)):
            trace = _trace(converged=False, recovered=recovered)
            raw = (self.root / "xyz" / f"{name}.xyz").read_bytes()
            import hashlib

            trace.metadata.update(charge=0, spin=0, xyz_sha256=hashlib.sha256(raw).hexdigest())
            save_trace(self.root / "out" / f"{name}.npz", trace)
        status = self._batch()
        records = {r["id"]: r for r in self._log()}
        self.assertEqual(status, 1)
        self.assertEqual(records["b"]["status"], "converged")
        self.assertEqual(records["b"]["attempts"][0]["options"], ["--recover", "--overwrite"])
        self.assertEqual(records["c"]["status"], "unconverged")
        self.assertEqual(records["c"]["attempts"], [])

    def test_manifest_validation(self):
        cases = (
            ("id,xyz,charge,spin,output\na,x.xyz,0,0,a.npz\n", "lacks columns: mode"),
            (MANIFEST + "a,xyz/a.xyz,0,0,auto,out/z.npz,,,\n", "repeats a value in column id"),
            (MANIFEST.replace("uks", "ghf"), "mode must be"),
            (MANIFEST.replace(",1,1,", ",x,1,"), "integers"),
            (MANIFEST + "d,xyz/d.xyz,0,0,auto,out/a.npz,,,\n", "column output"),
        )
        for text, message in cases:
            with self.subTest(message=message):
                self.manifest.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    read_manifest(self.manifest)
                self.assertEqual(main(["batch", str(self.manifest)]), 1)
