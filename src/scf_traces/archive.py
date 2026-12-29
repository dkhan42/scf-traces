"""Store and read spin-resolved SCF traces without pickled objects."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Literal

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION = 1
SPINS = ("alpha", "beta")
FloatArray = NDArray[np.float64]


@dataclass
class SpinDensity:
    """Two real AO factors or two packed lower triangles."""

    alpha: FloatArray
    beta: FloatArray
    encoding: Literal["factor", "packed"] = "factor"

    @classmethod
    def pack(cls, matrices: FloatArray) -> SpinDensity:
        lower = np.tril_indices(matrices.shape[-1])
        return cls(matrices[0][lower], matrices[1][lower], encoding="packed")

    def matrices(self, n_ao: int) -> FloatArray:
        if self.encoding == "factor":
            return np.stack((self.alpha @ self.alpha.T, self.beta @ self.beta.T))

        row, col = np.tril_indices(n_ao)
        matrices = np.empty((2, n_ao, n_ao), dtype=np.float64)
        matrices[:, row, col] = np.stack((self.alpha, self.beta))
        matrices[:, col, row] = matrices[:, row, col]
        return matrices


@dataclass
class Step:
    index: int
    density_in: SpinDensity
    density_out: SpinDensity
    band_energy_ha: FloatArray
    fock_in_ha: FloatArray | None = None


@dataclass
class GaussianPairs:
    """Matched Gaussian + diffuse labels. Rows follow the explicit SCF step indices."""

    gaussian_steps: NDArray[np.int64]
    vks_moments: FloatArray
    vks_gauge_ha: FloatArray
    vks_coefficients: FloatArray
    vks_envelope_coefficient: FloatArray
    vks_constant_ha: FloatArray
    density_coefficients: FloatArray
    final_density_coefficients: FloatArray

    def validate(self, steps, metadata):
        indices = np.array([s.index for s in steps], dtype=np.int64)
        if (
            self.gaussian_steps.dtype != np.int64
            or not np.array_equal(self.gaussian_steps, indices)
            or len(np.unique(indices)) != len(indices)
        ):
            raise ValueError("Gaussian coefficient rows must match unique trace steps in order")
        definition = metadata.get("gaussian_projection", {})
        if definition.get("format_version") != 1 or not isinstance(definition.get("n_functions"), int):
            raise ValueError("Missing or unsupported Gaussian projection definition")
        n = definition["n_functions"]
        if n <= 0:
            raise ValueError("Empty Gaussian projection basis")
        step_spin = (len(steps), 2)
        for key, shape in (
            ("vks_moments", (*step_spin, n)),
            ("vks_gauge_ha", step_spin),
            ("vks_coefficients", (*step_spin, n)),
            ("vks_envelope_coefficient", step_spin),
            ("vks_constant_ha", step_spin),
            ("density_coefficients", (*step_spin, n)),
            ("final_density_coefficients", (2, n)),
        ):
            value = getattr(self, key)
            if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
                raise ValueError(f"Invalid Gaussian coefficient array {key}: expected finite float64 {shape}")


@dataclass
class Trace:
    metadata: dict
    atomic_numbers: NDArray[np.int64]
    coordinates_bohr: FloatArray
    overlap: FloatArray
    steps: list[Step]
    final_density: SpinDensity
    total_energy_ha: float
    gaussian: GaussianPairs | None = None
    forces_ha_bohr: FloatArray | None = None
    final_mo_energy: FloatArray | None = None  # (2, M), alpha then beta


def _validate_terminal(trace):
    for name, value, shape in (
        ("forces_ha_bohr", trace.forces_ha_bohr, (len(trace.atomic_numbers), 3)),
        ("final_mo_energy", trace.final_mo_energy, (2, len(trace.overlap))),
    ):
        if value is not None and (
            value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid {name}: expected finite float64 {shape}")


def save_trace(path: Path, trace: Trace, *, overwrite: bool = False) -> None:
    """Write a complete archive and publish it atomically."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("The output path must end in .npz")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    if not trace.steps:
        raise ValueError("Cannot save an SCF trace with zero labeled steps")

    arrays = {
        "schema_version": np.array(SCHEMA_VERSION),
        "metadata_json": np.array(json.dumps(trace.metadata, sort_keys=True, allow_nan=False)),
        "atomic_numbers": trace.atomic_numbers,
        "coordinates_bohr": trace.coordinates_bohr,
        "overlap": trace.overlap,
        "steps": np.array([step.index for step in trace.steps]),
        "band_energy_ha": np.stack([step.band_energy_ha for step in trace.steps]),
        "total_energy_ha": np.array(trace.total_energy_ha),
    }
    if trace.gaussian is not None:
        trace.gaussian.validate(trace.steps, trace.metadata)
        arrays.update({f.name: getattr(trace.gaussian, f.name) for f in fields(GaussianPairs)})
    elif "gaussian_projection" in trace.metadata:
        raise ValueError("Trace declares Gaussian coefficients but has no paired labels")
    for encoding in ("factor", "packed"):
        group = [step for step in trace.steps if step.density_in.encoding == encoding]
        arrays[f"in_{encoding}_steps"] = np.array([step.index for step in group], dtype=np.int64)
        if group:
            for spin in SPINS:
                arrays[f"in_{encoding}_{spin}"] = np.stack([getattr(step.density_in, spin) for step in group])
    for spin in SPINS:
        arrays[f"out_factor_{spin}"] = np.stack([getattr(step.density_out, spin) for step in trace.steps])
        arrays[f"final_factor_{spin}"] = getattr(trace.final_density, spin)
    focks = [step.fock_in_ha for step in trace.steps if step.fock_in_ha is not None]
    if focks:
        if len(focks) != len(trace.steps):
            raise ValueError("Raw Fock matrices must be present for every labeled step or absent")
        arrays["fock_in_ha"] = np.stack(focks)
    _validate_terminal(trace)
    if trace.forces_ha_bohr is not None:
        arrays["forces_ha_bohr"] = trace.forces_ha_bohr
    if trace.final_mo_energy is not None:
        for spin, energies in zip(SPINS, trace.final_mo_energy, strict=True):
            arrays[f"final_mo_energy_{spin}"] = energies

    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            np.savez_compressed(output, **arrays)
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_trace(path: Path | BinaryIO) -> Trace:
    """Read a versioned SCF archive with NumPy alone."""
    with np.load(path, allow_pickle=False) as arrays:
        version = int(arrays["schema_version"].item())
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported SCF trace schema {version}")

        inputs = {}
        for encoding in ("factor", "packed"):
            indices = arrays[f"in_{encoding}_steps"]
            if indices.size:
                alpha = arrays[f"in_{encoding}_alpha"]
                beta = arrays[f"in_{encoding}_beta"]
                for index, a, b in zip(indices, alpha, beta, strict=True):
                    inputs[int(index)] = SpinDensity(a, b, encoding)
        out_alpha = arrays["out_factor_alpha"]
        out_beta = arrays["out_factor_beta"]
        energies = arrays["band_energy_ha"]
        focks = arrays["fock_in_ha"] if "fock_in_ha" in arrays else [None] * len(energies)
        steps = [
            Step(int(index), inputs[int(index)], SpinDensity(a, b), energy, fock)
            for index, a, b, energy, fock in zip(
                arrays["steps"], out_alpha, out_beta, energies, focks, strict=True
            )
        ]
        metadata = json.loads(arrays["metadata_json"].item())
        keys = {f.name for f in fields(GaussianPairs)}
        gaussian = None
        if "gaussian_projection" in metadata or keys.intersection(arrays.files):
            if not keys.issubset(arrays.files):
                raise ValueError("Incomplete Gaussian coefficient payload")
            gaussian = GaussianPairs(**{key: arrays[key] for key in keys})
            gaussian.validate(steps, metadata)
        trace = Trace(
            metadata=metadata,
            gaussian=gaussian,
            atomic_numbers=arrays["atomic_numbers"],
            coordinates_bohr=arrays["coordinates_bohr"],
            overlap=arrays["overlap"],
            steps=steps,
            final_density=SpinDensity(arrays["final_factor_alpha"], arrays["final_factor_beta"]),
            total_energy_ha=float(arrays["total_energy_ha"].item()),
            forces_ha_bohr=arrays["forces_ha_bohr"] if "forces_ha_bohr" in arrays.files else None,
            final_mo_energy=(
                np.stack([arrays[f"final_mo_energy_{spin}"] for spin in SPINS])
                if "final_mo_energy_alpha" in arrays.files
                else None
            ),
        )
        _validate_terminal(trace)
        return trace
