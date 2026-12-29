import hashlib
import json
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from _cpu_trace import H2_PLUS, cpu_trace

from scf_traces.archive import GaussianPairs, load_trace, save_trace
from scf_traces.cli import main


def _with_gaussian_payload(trace):
    n_steps = len(trace.steps)
    z = np.zeros((n_steps, 2, 1))
    scalar = np.zeros((n_steps, 2))
    trace.gaussian = GaussianPairs(
        np.array([s.index for s in trace.steps]), z, scalar, z, scalar, scalar, z, np.zeros((2, 1))
    )
    trace.metadata["gaussian_projection"] = {"n_functions": 1, "format_version": 1}
    return trace


def _members(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PosthocForcesTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.sources = self.root / "traces"
        self.output = self.root / "augmented"
        self.sources.mkdir()
        self.rks = self.sources / "heh.npz"
        self.uks = self.sources / "nested" / "h2plus.npz"
        save_trace(self.rks, _with_gaussian_payload(cpu_trace()[0]))
        save_trace(self.uks, cpu_trace(H2_PLUS, charge=1, spin=1)[0])
        self.digests = {p: _sha(p) for p in (self.rks, self.uks)}

    def _main(self, *argv):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(["forces", *map(str, argv)])
        lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
        return status, lines, stderr.getvalue()

    def test_copies_are_additive_and_sources_untouched(self):
        status, lines, stderr = self._main(self.sources, "--output", self.output)
        self.assertEqual(status, 0, stderr + str(lines))
        self.assertEqual(sorted(line["status"] for line in lines), ["written", "written"])
        for source in (self.rks, self.uks):
            with self.subTest(source=source.name):
                self.assertEqual(_sha(source), self.digests[source])
                copy = self.output / source.relative_to(self.sources)
                before, after = _members(source), _members(copy)
                self.assertEqual(
                    set(after) - set(before),
                    {"forces_ha_bohr.npy", "final_mo_energy_alpha.npy", "final_mo_energy_beta.npy"},
                )
                for name, data in before.items():
                    if name != "metadata_json.npy":
                        self.assertEqual(after[name], data, name)
                original, trace = load_trace(source), load_trace(copy)
                for key, value in original.metadata.items():
                    self.assertEqual(trace.metadata[key], value)
                self.assertEqual(
                    set(trace.metadata) - set(original.metadata),
                    {"forces", "terminal_diagnostics", "posthoc_source"},
                )
                self.assertIsNone(trace.metadata["terminal_diagnostics"]["error"])
                self.assertEqual(trace.final_mo_energy.shape, (2, len(trace.overlap)))
                self.assertEqual(trace.metadata["forces"]["source"], "posthoc")
                self.assertIsNone(trace.metadata["forces"]["error"])
                self.assertEqual(trace.metadata["posthoc_source"]["sha256"], self.digests[source])
                self.assertEqual(trace.forces_ha_bohr.shape, (2, 3))
                np.testing.assert_allclose(trace.forces_ha_bohr.sum(axis=0), 0, atol=1e-8)
        self.assertIsNotNone(load_trace(self.output / "heh.npz").gaussian)

        copy = self.output / "heh.npz"
        stamp = copy.stat().st_mtime_ns
        status, lines, _ = self._main(self.rks, "--output", self.output)
        self.assertEqual((status, lines[0]["status"]), (0, "existing"))
        self.assertEqual(copy.stat().st_mtime_ns, stamp)

    def test_refuses_in_place_and_mismatched_outputs(self):
        status, _, stderr = self._main(self.rks, "--output", self.sources)
        self.assertEqual(status, 1)
        self.assertIn("other than the source", stderr)
        status, _, stderr = self._main(self.sources, "--output", self.sources / "out")
        self.assertEqual(status, 1)
        self.assertIn("outside the source", stderr)
        self.assertEqual({p: _sha(p) for p in (self.rks, self.uks)}, self.digests)

        # An existing output derived from another archive is reported, not replaced.
        self.output.mkdir()
        foreign = self.output / "heh.npz"
        foreign.write_bytes(self.uks.read_bytes())
        status, lines, _ = self._main(self.rks, "--output", self.output)
        self.assertEqual((status, lines[0]["status"]), (1, "failed"))
        self.assertEqual(foreign.read_bytes(), self.uks.read_bytes())

        # Archives that already carry terminal labels are not augmented twice.
        self._main(self.rks, "--output", self.root / "first")
        status, lines, _ = self._main(self.root / "first" / "heh.npz", "--output", self.root / "second")
        self.assertEqual(status, 1)
        self.assertIn("already holds forces", lines[0]["error"])

    def test_unconverged_source_records_error_and_fails(self):
        trace = cpu_trace()[0]
        trace.metadata["converged"] = False
        source = self.root / "unconverged.npz"
        save_trace(source, trace)
        status, lines, _ = self._main(source, "--output", self.output, "--no-grid-response")
        self.assertEqual((status, lines[0]["status"]), (1, "failed"))
        result = load_trace(self.output / "unconverged.npz")
        self.assertIsNone(result.forces_ha_bohr)
        self.assertFalse(result.metadata["forces"]["grid_response"])
        self.assertIn("not converged", result.metadata["forces"]["error"])
        status, lines, _ = self._main(source, "--output", self.output)
        self.assertEqual((status, lines[0]["status"]), (1, "existing"))

    def test_shards_partition_the_archives(self):
        names = []
        for shard in (0, 1):
            status, lines, _ = self._main(
                self.sources, "--output", self.output, "--shards", 2, "--shard", shard
            )
            self.assertEqual(status, 0)
            names += [Path(line["output"]).name for line in lines]
        self.assertEqual(sorted(names), ["h2plus.npz", "heh.npz"])

    def test_fragment_charges_are_added_to_copies(self):
        status, lines, stderr = self._main(self.rks, "--output", self.output, "--fragment-atoms", "0;1")
        self.assertEqual(status, 0, stderr)
        diagnostics = load_trace(self.output / "heh.npz").metadata["terminal_diagnostics"]
        self.assertEqual(diagnostics["fragments"], [[0], [1]])
        self.assertAlmostEqual(sum(diagnostics["fragment_charges"]["lowdin"]), 1.0, places=8)
        self.assertIsNotNone(lines[0]["gap_ha_min"])

    def _with_inline_diagnostics(self, name, fragments):
        """Save a trace as `run --fragment-atoms` writes it: diagnostics but no forces."""
        from scf_traces.terminal import TerminalState, terminal_labels

        trace = cpu_trace()[0]
        arrays, metadata = terminal_labels(
            TerminalState.from_trace(trace), forces=False, terminal_diagnostics=True, fragments=fragments
        )
        trace.final_mo_energy = np.stack((arrays["final_mo_energy_alpha"], arrays["final_mo_energy_beta"]))
        trace.metadata.update(metadata)
        path = self.root / name
        save_trace(path, trace)
        return path

    def test_existing_inline_diagnostics_are_kept_and_checked(self):
        source = self._with_inline_diagnostics("diagnosed.npz", [[0], [1]])
        digest = _sha(source)
        status, lines, stderr = self._main(source, "--output", self.output, "--fragment-atoms", "0-1")
        self.assertEqual(status, 0, stderr + str(lines))
        self.assertEqual((lines[0]["status"], lines[0]["diagnostics"]), ("written", "existing"))
        self.assertEqual(_sha(source), digest)
        copy = self.output / "diagnosed.npz"
        before, after = _members(source), _members(copy)
        self.assertEqual(set(after) - set(before), {"forces_ha_bohr.npy"})
        for name, data in before.items():
            if name != "metadata_json.npy":
                self.assertEqual(after[name], data, name)
        original, trace = load_trace(source), load_trace(copy)
        self.assertEqual(trace.metadata["terminal_diagnostics"], original.metadata["terminal_diagnostics"])
        self.assertEqual(set(trace.metadata) - set(original.metadata), {"forces", "posthoc_source"})
        self.assertEqual(trace.forces_ha_bohr.shape, (2, 3))
        check = trace.metadata["forces"]["diagnostics_check"]
        self.assertIsNone(check["recomputed_error"])
        self.assertLess(check["mo_energy_max_abs_diff_ha"], 1e-8)
        self.assertLess(check["gap_ha_max_abs_diff"], 1e-8)
        self.assertLess(check["fragment_charge_max_abs_diff"]["lowdin"], 1e-8)

        status, lines, _ = self._main(source, "--output", self.output)
        self.assertEqual((status, lines[0]["status"], lines[0]["error"]), (0, "existing", None))

    def test_incomplete_diagnostics_are_refused(self):
        source = self._with_inline_diagnostics("partial.npz", None)
        with zipfile.ZipFile(source) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        metadata = json.loads(np.load(source)["metadata_json"].item())
        del metadata["terminal_diagnostics"]
        from scf_traces.augment import _npy

        members["metadata_json.npy"] = _npy(np.array(json.dumps(metadata, sort_keys=True)))
        with zipfile.ZipFile(source, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        status, lines, _ = self._main(source, "--output", self.output)
        self.assertEqual(status, 1)
        self.assertIn("incomplete terminal diagnostics", lines[0]["error"])
