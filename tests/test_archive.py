from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scf_traces.archive import SpinDensity, Step, Trace, load_trace, save_trace


class ArchiveTest(TestCase):
    def test_round_trip_mixed_input_encodings_and_empty_beta(self):
        factor = SpinDensity(np.array([[0.8], [0.6]]), np.empty((2, 0)))
        initial = np.array([[[0.75, 0.1], [0.1, 0.25]], np.zeros((2, 2))])
        fock = np.stack((np.diag([-1.0, 0.0]), np.eye(2)))
        band = np.array([-0.64, 0.0])
        trace = Trace(
            metadata={"converged": True, "spin_electrons": [1, 0]},
            atomic_numbers=np.array([1, 1]),
            coordinates_bohr=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]),
            overlap=np.eye(2),
            steps=[
                Step(1, SpinDensity.pack(initial), factor, band, fock),
                Step(3, factor, factor, band, fock),
            ],
            final_density=factor,
            total_energy_ha=-0.6,
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.npz"
            save_trace(path, trace)
            with self.assertRaises(FileExistsError):
                save_trace(path, trace)
            actual = load_trace(path)
            trace.total_energy_ha = -0.7
            save_trace(path, trace, overwrite=True)
            self.assertEqual(load_trace(path).total_energy_ha, -0.7)

        self.assertEqual(actual.metadata, trace.metadata)
        self.assertEqual([step.index for step in actual.steps], [1, 3])
        self.assertEqual(actual.steps[0].density_in.encoding, "packed")
        self.assertEqual(actual.steps[1].density_in.encoding, "factor")
        np.testing.assert_array_equal(actual.steps[0].density_in.matrices(2), initial)
        np.testing.assert_array_equal(actual.steps[1].density_in.matrices(2), factor.matrices(2))
        self.assertEqual(actual.final_density.beta.shape, (2, 0))
        np.testing.assert_array_equal(actual.steps[1].fock_in_ha, fock)
        np.testing.assert_array_equal(actual.steps[1].band_energy_ha, band)

    def test_factor_only_archive_omits_packed_arrays_and_fock(self):
        factor = SpinDensity(np.ones((1, 1)), np.empty((1, 0)))
        trace = Trace(
            metadata={"converged": False, "spin_electrons": [1, 0]},
            atomic_numbers=np.array([1]),
            coordinates_bohr=np.zeros((1, 3)),
            overlap=np.eye(1),
            steps=[Step(1, factor, factor, np.array([-0.5, 0.0]))],
            final_density=factor,
            total_energy_ha=-0.5,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.npz"
            save_trace(path, trace)
            with np.load(path, allow_pickle=False) as arrays:
                self.assertEqual(arrays["in_packed_steps"].size, 0)
                self.assertNotIn("in_packed_alpha", arrays.files)
                self.assertNotIn("in_packed_beta", arrays.files)
                self.assertNotIn("fock_in_ha", arrays.files)
            actual = load_trace(path)

        self.assertIsNone(actual.steps[0].fock_in_ha)
        self.assertFalse(actual.metadata["converged"])
        np.testing.assert_array_equal(actual.steps[0].density_in.matrices(1), factor.matrices(1))

    def test_rejects_incomplete_or_reordered_gaussian_pairs(self):
        from scf_traces.archive import GaussianPairs

        factor = SpinDensity(np.ones((1, 1)), np.empty((1, 0)))
        steps = [Step(i, factor, factor, np.zeros(2)) for i in (1, 3)]
        z = np.zeros((2, 2, 1))
        scalar = np.zeros((2, 2))
        pairs = GaussianPairs(np.array([1, 3]), z, scalar, z, scalar, scalar, z, z[-1])
        trace = Trace(
            {"gaussian_projection": {"n_functions": 1, "format_version": 1}},
            np.array([1]),
            np.zeros((1, 3)),
            np.eye(1),
            steps,
            factor,
            0.0,
            pairs,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.npz"
            save_trace(path, trace)
            with np.load(path) as data:
                partial = {k: data[k] for k in data.files if k != "vks_gauge_ha"}
            np.savez(path, **partial)
            with self.assertRaisesRegex(ValueError, "Incomplete Gaussian"):
                load_trace(path)
            pairs.gaussian_steps = np.array([3, 1])
            with self.assertRaisesRegex(ValueError, "match unique trace steps"):
                save_trace(path, trace, overwrite=True)
            with np.load(path) as data:
                self.assertNotIn("vks_gauge_ha", data.files)

    def test_unknown_schema_is_rejected_before_reading_labels(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.npz"
            np.savez_compressed(path, schema_version=np.array(999))
            with self.assertRaisesRegex(ValueError, "Unsupported SCF trace schema 999"):
                load_trace(path)

    def test_optional_forces_round_trip_and_shape_check(self):
        factor = SpinDensity(np.ones((1, 1)), np.empty((1, 0)))
        trace = Trace(
            metadata={"converged": True},
            atomic_numbers=np.array([1, 1]),
            coordinates_bohr=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]),
            overlap=np.eye(1),
            steps=[Step(1, factor, factor, np.array([-0.5, 0.0]))],
            final_density=factor,
            total_energy_ha=-0.5,
            forces_ha_bohr=np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]]),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.npz"
            save_trace(path, trace)
            np.testing.assert_array_equal(load_trace(path).forces_ha_bohr, trace.forces_ha_bohr)
            trace.forces_ha_bohr = np.zeros((1, 3))
            with self.assertRaisesRegex(ValueError, "Invalid forces_ha_bohr"):
                save_trace(path, trace, overwrite=True)
