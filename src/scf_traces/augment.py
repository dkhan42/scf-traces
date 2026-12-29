"""Write augmented copies of existing SCF trace archives with terminal-state labels.

Every member of the source archive is copied byte for byte. The only change
to an existing member is ``metadata_json``, which gains new top-level keys.
Terminal diagnostics already present in the source, for example from
``run --fragment-atoms``, are kept as they are; the recomputed values only
enter a consistency check under ``metadata["forces"]["diagnostics_check"]``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .archive import load_trace
from .terminal import GRID_RESPONSE, TerminalState, check_force_method, resolve_force_method, terminal_labels

METADATA = "metadata_json.npy"
DIAGNOSTIC_ARRAYS = ("final_mo_energy_alpha", "final_mo_energy_beta")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _npy(array):
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.asanyarray(array), allow_pickle=False)
    return buffer.getvalue()


def _members(path):
    with zipfile.ZipFile(path) as archive:
        return {info.filename: (info.CRC, info.file_size) for info in archive.infolist()}


def _read_state(path):
    with np.load(path, allow_pickle=False) as arrays:
        if "metadata_json" not in arrays.files or "final_factor_alpha" not in arrays.files:
            raise ValueError(f"Expected a raw SCF trace archive at {path}")
        metadata = json.loads(arrays["metadata_json"].item())
        present = ["forces_ha_bohr"] if "forces_ha_bohr" in arrays.files else []
        present += [key for key in ("forces", "posthoc_source") if key in metadata]
        if present:
            raise ValueError(f"{path} already holds forces: {', '.join(present)}")
        energies = [arrays[name] for name in DIAGNOSTIC_ARRAYS if name in arrays.files]
        if len(energies) == 1 or (energies and "terminal_diagnostics" not in metadata):
            raise ValueError(f"{path} holds incomplete terminal diagnostics")
        state = TerminalState(
            arrays["atomic_numbers"],
            arrays["coordinates_bohr"],
            metadata,
            arrays["final_factor_alpha"],
            arrays["final_factor_beta"],
            float(arrays["total_energy_ha"].item()),
            arrays["overlap"],
        )
        return state, np.stack(energies) if energies else None


def _max_difference(first, second):
    if first is None or second is None or len(first) != len(second):
        return None
    pairs = [(a, b) for a, b in zip(first, second, strict=True) if a is not None and b is not None]
    return max((abs(a - b) for a, b in pairs), default=None)


def _diagnostics_check(existing, energies, recomputed, arrays):
    """Compare recomputed diagnostics with those already in the source archive."""
    check = {"existing_error": existing.get("error"), "recomputed_error": recomputed.get("error")}
    if "final_mo_energy_alpha" in arrays and energies is not None:
        new = np.stack((arrays["final_mo_energy_alpha"], arrays["final_mo_energy_beta"]))
        if new.shape == energies.shape:
            check["mo_energy_max_abs_diff_ha"] = float(np.abs(new - energies).max())
    for key in ("homo_ha", "lumo_ha", "gap_ha"):
        check[f"{key}_max_abs_diff"] = _max_difference(existing.get(key), recomputed.get(key))
    charges = {}
    for scheme in ("mulliken", "lowdin"):
        charges[scheme] = _max_difference(
            (existing.get("fragment_charges") or {}).get(scheme),
            (recomputed.get("fragment_charges") or {}).get(scheme),
        )
    check["fragment_charge_max_abs_diff"] = charges if any(v is not None for v in charges.values()) else None
    return check


def validate_copy(source, output, digest=None):
    """Check that ``output`` is a complete augmented copy of ``source``."""
    digest = digest or _sha256(source)
    trace = load_trace(output)
    if trace.metadata.get("posthoc_source", {}).get("sha256") != digest:
        raise ValueError(f"{output} was not derived from {source}")
    original, copied = _members(source), _members(output)
    for name, signature in original.items():
        if name != METADATA and copied.get(name) != signature:
            raise ValueError(f"{output} member {name} differs from the source archive")
    with np.load(source, allow_pickle=False) as arrays:
        before = json.loads(arrays["metadata_json"].item())
    if any(trace.metadata.get(key, object()) != value for key, value in before.items()):
        raise ValueError(f"{output} changed existing metadata of {source}")
    if "forces" not in trace.metadata or (
        trace.metadata["forces"].get("method") != "hellmann-feynman"
        and "terminal_diagnostics" not in trace.metadata
    ):
        raise ValueError(f"{output} has no terminal-label metadata")
    return trace


def augment_archive(
    source: Path,
    output: Path,
    *,
    grid_response: bool = GRID_RESPONSE,
    force_method: str | None = None,
    terminal_diagnostics: bool = False,
    fragments: list[list[int]] | None = None,
    overwrite: bool = False,
) -> dict:
    """Write ``output`` as ``source`` plus terminal-state labels; return a summary."""
    source, output = Path(source), Path(output)
    if output.suffix != ".npz":
        raise ValueError("The output path must end in .npz")
    if output.resolve() == source.resolve():
        raise ValueError("Post-hoc labels are written to a copy, never in place")
    digest = _sha256(source)
    if output.exists() and not overwrite:
        trace = validate_copy(source, output, digest)
        metadata = trace.metadata
        method = resolve_force_method(metadata.get("pseudopotential", "") is None, force_method)
        check_force_method(trace, method)
        if (terminal_diagnostics or fragments) and "terminal_diagnostics" not in metadata:
            raise ValueError("Existing output lacks requested terminal diagnostics. Use --overwrite.")
        return {"source": str(source), "output": str(output), "status": "existing", "error": _error(metadata)}

    state, energies = _read_state(source)
    method = resolve_force_method(state.metadata.get("pseudopotential", "") is None, force_method)
    existing = state.metadata.get("terminal_diagnostics")
    diagnostics = terminal_diagnostics or method == "analytic" or bool(fragments)
    if existing is not None:
        fragments = existing.get("fragments") if diagnostics else None
    arrays, additions = terminal_labels(
        state,
        terminal_diagnostics=diagnostics,
        fragments=fragments,
        force_method=method,
        grid_response=grid_response,
        source="posthoc",
    )
    if existing is not None and diagnostics:
        recomputed = additions.pop("terminal_diagnostics")
        additions["forces"]["diagnostics_check"] = _diagnostics_check(existing, energies, recomputed, arrays)
        for name in DIAGNOSTIC_ARRAYS:
            arrays.pop(name, None)
    elif existing is not None:
        additions["forces"]["diagnostics_check"] = {"skipped": True}
    additions["posthoc_source"] = {"name": source.name, "sha256": digest}
    metadata = {**state.metadata, **additions}
    text = json.dumps(metadata, sort_keys=True, allow_nan=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False)
    temporary = Path(handle.name)
    try:
        with (
            handle,
            zipfile.ZipFile(source) as zin,
            zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zout,
        ):
            for info in zin.infolist():
                target = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                target.compress_type = zipfile.ZIP_DEFLATED
                if info.filename == METADATA:
                    zout.writestr(target, _npy(np.array(text)))
                    continue
                with zin.open(info) as src, zout.open(target, "w", force_zip64=True) as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            for name, array in arrays.items():
                target = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                target.compress_type = zipfile.ZIP_DEFLATED
                zout.writestr(target, _npy(array))
        validate_copy(source, temporary, digest)
        if overwrite:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    info, error = additions["forces"], _error(metadata)
    return {
        "source": str(source),
        "output": str(output),
        "status": "failed" if error else "written",
        "error": error,
        "max_abs_ha_bohr": info.get("max_abs_ha_bohr"),
        "restart_de_ha": info.get("restart_de_ha"),
        "diagnostics": "existing" if existing is not None else "added" if diagnostics else "skipped",
        "gap_ha_min": metadata.get("terminal_diagnostics", {}).get("gap_ha_min"),
        "wall_s": info["wall_s"],
    }


def _error(metadata):
    """Errors of the labels this command added; diagnostics from the source are not counted."""
    keys = ["forces"]
    if "diagnostics_check" not in metadata.get("forces", {}):
        keys.append("terminal_diagnostics")
    errors = [f"{key}: {metadata[key]['error']}" for key in keys if metadata.get(key, {}).get("error")]
    return "; ".join(errors) or None
