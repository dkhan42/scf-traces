"""Run full all-electron traces in a base PySCF installation."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from scf_traces.archive import load_trace
from scf_traces.cli import main
from scf_traces.scf import run_scf, run_stability_scf
from scf_traces.terminal import TerminalState, terminal_labels

H2 = [("H", (0.0, 0.0, 0.0)), ("H", (0.1, 0.0, 0.76))]


class CPUGenerationTest(TestCase):
    def test_device_validation(self):
        for solver in (run_scf, run_stability_scf):
            with self.assertRaisesRegex(ValueError, "requires --all-electron"):
                solver(H2, device="cpu")
            with self.assertRaisesRegex(ValueError, "Unknown device"):
                solver(H2, device="tpu", all_electron=True)

    def test_batch_uks_and_resume_without_cuda(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "oh.xyz").write_text("2\nOH\nO 0 0 0\nH 0 0 0.97\n")
        manifest = root / "cases.csv"
        manifest.write_text(
            "id,xyz,charge,spin,mode,output,split\nskip,unused.xyz,0,0,rks,unused.npz,test\n"
            "oh,oh.xyz,0,1,uks,oh.npz,train\n"
        )
        args = [
            "batch",
            str(manifest),
            "--all-electron",
            "--device",
            "cpu",
            "--basis",
            "def2-svp",
            "--shards",
            "2",
            "--shard",
            "1",
            "--output-root",
            str(root / "out"),
            "--forces",
            "--label-every",
            "2",
            "--log",
            str(root / "log.jsonl"),
        ]
        with patch.dict(sys.modules, {"cupy": None, "cupyx": None, "gpu4pyscf": None}):
            self.assertEqual(main(args), 0)
            self.assertEqual(main(args), 0)
        rows = [json.loads(line) for line in (root / "log.jsonl").read_text().splitlines()]
        self.assertEqual([r["status"] for r in rows], ["converged", "existing"])
        self.assertFalse((root / "out/unused.npz").exists())
        trace = load_trace(root / "out/oh.npz")
        self.assertEqual(trace.metadata["mode"], "uks")
        self.assertEqual(trace.metadata["device"], "cpu")
        self.assertEqual(trace.metadata["forces"]["method"], "hellmann-feynman")
        self.assertEqual(trace.metadata["forces"]["field_source"], "ao_projection_target")
        self.assertEqual(trace.metadata["case"]["split"], "train")
        self.assertEqual(trace.metadata["cached_potential_steps"], len(trace.steps))
        self.assertEqual(trace.gaussian.vks_moments.shape[:2], (len(trace.steps), 2))
        del trace.metadata["gaussian_projection"]["final_electronic_field_au"]
        arrays, _ = terminal_labels(TerminalState.from_trace(trace))
        np.testing.assert_allclose(trace.forces_ha_bohr, arrays["forces_ha_bohr"], atol=1e-11, rtol=0)

    def test_cpu_unmixed_cache_matches_replay(self):
        from scf_traces.cpu_projection import CPUFields

        settings = dict(device="cpu", all_electron=True, basis="def2-svp", save_fock=True)
        trace = run_scf(H2, **settings)
        with patch.object(CPUFields, "save", return_value=None):
            replay = run_scf(H2, **settings)
        self.assertEqual(replay.metadata["cached_potential_steps"], 0)
        self.assertEqual(len(trace.steps), len(replay.steps))
        for first, second in zip(trace.steps, replay.steps, strict=True):
            np.testing.assert_allclose(first.fock_in_ha, second.fock_in_ha, atol=1e-10, rtol=0)
            np.testing.assert_allclose(first.band_energy_ha, second.band_energy_ha, atol=1e-10, rtol=0)
        for key in ("vks_moments", "vks_gauge_ha", "density_coefficients", "final_density_coefficients"):
            np.testing.assert_allclose(
                getattr(trace.gaussian, key), getattr(replay.gaussian, key), atol=1e-8, rtol=0
            )

    def test_cpu_analytic_ao_only(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        xyz, path = root / "in.xyz", root / "out.npz"
        xyz.write_text("2\nH2\nH 0 0 0\nH 0 0 0.79\n")
        args = [
            "run",
            str(xyz),
            "--output",
            str(path),
            "--all-electron",
            "--device",
            "cpu",
            "--basis",
            "def2-svp",
            "--no-gaussian-coefficients",
            "--force-method",
            "analytic",
        ]
        self.assertEqual(main(args), 0)
        tr = load_trace(path)
        self.assertIsNone(tr.gaussian)
        self.assertEqual(tr.metadata["forces"]["method"], "pyscf-analytic-cpu")
        self.assertNotIn("restart_path", tr.metadata["forces"])
        self.assertIsNotNone(tr.final_mo_energy)
        np.testing.assert_allclose(tr.forces_ha_bohr.sum(axis=0), 0.0, atol=1e-8)

    def test_cpu_stability_switch(self):
        atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.0))]
        rks, uks = run_stability_scf(atoms, all_electron=True, device="cpu", basis="def2-svp")
        self.assertEqual(rks.metadata["rks_stability"], "unstable")
        self.assertEqual(uks.metadata["initial_guess"], "rks_instability")
        self.assertTrue(uks.metadata["converged"])
        self.assertLess(uks.total_energy_ha, rks.total_energy_ha)

    def test_cpu_recovery(self):
        atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.87))]
        tr = run_scf(
            atoms,
            device="cpu",
            all_electron=True,
            basis="def2-svp",
            max_cycle=1,
            newton_max_cycle=1,
            recover=True,
        )
        self.assertTrue(tr.metadata["converged"])
        self.assertIn("smearing", [r["method"] for r in tr.metadata["recovery_attempts"]])
        self.assertEqual(tr.metadata["scf_cycles"], len(tr.steps))
        self.assertEqual(tr.gaussian.vks_moments.shape[0], len(tr.steps))

    @skipUnless(os.environ.get("SCF_TRACES_TEST_GPU") == "1", "Requires GPU4PySCF")
    def test_first_input_matches_gpu(self):
        for charge, spin in [(0, 0), (-1, 1), (1, 1)]:
            settings = dict(all_electron=True, charge=charge, spin=spin, basis="def2-svp")
            cpu = run_scf(H2, device="cpu", **settings)
            gpu = run_scf(H2, **settings)
            self.assertTrue(cpu.metadata["converged"] and gpu.metadata["converged"])
            self.assertAlmostEqual(cpu.total_energy_ha, gpu.total_energy_ha, places=7)
            np.testing.assert_allclose(
                cpu.final_density.matrices(len(cpu.overlap)),
                gpu.final_density.matrices(len(gpu.overlap)),
                atol=1e-7,
                rtol=0,
            )
            np.testing.assert_allclose(
                cpu.steps[0].density_in.matrices(len(cpu.overlap)),
                gpu.steps[0].density_in.matrices(len(gpu.overlap)),
                atol=1e-10,
                rtol=0,
            )
            for channel, count in enumerate(cpu.metadata["spin_electrons"]):
                # Match the independent quadrature check for the empty spin
                # channel, where the two LibXC implementations regularize PBE.
                np.testing.assert_allclose(
                    cpu.gaussian.vks_moments[0, channel],
                    gpu.gaussian.vks_moments[0, channel],
                    atol=1e-8 if count else 1e-5,
                    rtol=0,
                )
