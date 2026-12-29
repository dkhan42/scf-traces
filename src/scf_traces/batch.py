"""Run the rows of a CSV manifest, one shard at a time, through ``scf-traces run``."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import time
from contextlib import redirect_stderr
from pathlib import Path

from .archive import load_trace
from .scf import BASIS, PSEUDO, _reference_level, _resolve_projection, _validate_device
from .terminal import check_force_method, resolve_force_method

REQUIRED = ("id", "xyz", "charge", "spin", "mode", "output")
OPTIONAL = ("fragment_atoms",)


class _Tee(io.TextIOBase):
    def __init__(self, stream):
        self.stream = stream
        self.buffer = io.StringIO()

    def write(self, text):
        self.stream.write(text)
        return self.buffer.write(text)

    def flush(self):
        self.stream.flush()


def read_manifest(path: Path, output_root: Path | None = None) -> list[dict]:
    """Validate every row of a manifest and resolve its paths."""
    path = Path(path)
    root = Path(output_root) if output_root is not None else path.parent
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if missing := [c for c in REQUIRED if c not in columns]:
            raise ValueError(f"Manifest {path} lacks columns: {', '.join(missing)}")
        rows = []
        for number, record in enumerate(reader, start=2):
            if None in record or any(value is None for value in record.values()):
                raise ValueError(f"Manifest line {number} has the wrong number of fields")
            record = {key: value.strip() for key, value in record.items()}
            try:
                charge, spin = int(record["charge"]), int(record["spin"])
            except ValueError as error:
                raise ValueError(f"Manifest line {number}: charge and spin must be integers") from error
            if record["mode"] not in {"auto", "rks", "uks"}:
                raise ValueError(f"Manifest line {number}: mode must be auto, rks or uks")
            if not record["id"] or not record["output"].endswith(".npz"):
                raise ValueError(f"Manifest line {number}: need an id and an .npz output")
            xyz = Path(record["xyz"])
            rows.append(
                {
                    "line": number,
                    "id": record["id"],
                    "xyz": xyz if xyz.is_absolute() else path.parent / xyz,
                    "charge": charge,
                    "spin": spin,
                    "mode": record["mode"],
                    "output": root / record["output"],
                    "fragment_atoms": record.get("fragment_atoms") or None,
                    "case": {
                        "id": record["id"],
                        **{k: v for k, v in record.items() if k not in REQUIRED and k not in OPTIONAL},
                    },
                }
            )
    for key in ("id", "output"):
        values = [str(row[key].resolve() if key == "output" else row[key]) for row in rows]
        if len(set(values)) != len(values):
            raise ValueError(f"Manifest {path} repeats a value in column {key}")
    if not rows:
        raise ValueError(f"Manifest {path} has no rows")
    return rows


def _existing(row, digest):
    """Return the existing archive for ``row`` or raise if it belongs to another case."""
    trace = load_trace(row["output"])
    meta = trace.metadata
    if (meta.get("xyz_sha256"), meta.get("charge"), meta.get("spin")) != (digest, row["charge"], row["spin"]):
        raise ValueError(f"Existing output {row['output']} belongs to a different geometry, charge or spin")
    return trace


def _summary(trace):
    meta = trace.metadata
    record = {
        "converged": meta["converged"],
        "total_energy_ha": trace.total_energy_ha,
        "scf_cycles": meta.get("scf_cycles"),
        "recovered": "recovery_attempts" in meta,
    }
    if forces := meta.get("forces"):
        record["force_method"] = forces["method"]
        record["forces_error"] = forces["error"]
        record["forces"] = trace.forces_ha_bohr is not None
    return record


def _batch_projection(options, density_projection, all_electron):
    # Older Python callers may forward this CLI flag through options. Resolve it
    # before checking existing archives so the resume and generation paths agree.
    if density_projection is None:
        for i, option in enumerate(options):
            key, sep, value = str(option).partition("=")
            if key == "--density-projection":
                if not sep and i + 1 == len(options):
                    raise ValueError("Missing value for --density-projection")
                density_projection = value if sep else options[i + 1]
    return _resolve_projection(
        density_projection,
        all_electron=all_electron,
        gaussian_coefficients="--no-gaussian-coefficients" not in options,
    )


def run_row(
    row,
    options,
    *,
    recover,
    run_main,
    density_projection=None,
    all_electron=False,
    basis=None,
    force_method=None,
):
    """Run or skip one row and return its JSON log record."""
    start = time.perf_counter()
    record = {"id": row["id"], "line": row["line"], "output": str(row["output"]), "attempts": []}
    try:
        level = _reference_level(all_electron, basis)
        density_projection = _batch_projection(options, density_projection, all_electron)
        if force_method is not None or "--forces" in options:
            force_method = resolve_force_method(all_electron, force_method)
        digest = hashlib.sha256(row["xyz"].read_bytes()).hexdigest()
        retry = False
        if row["output"].exists():
            trace = _existing(row, digest)
            previous = (trace.metadata.get("basis", BASIS), trace.metadata.get("pseudopotential", PSEUDO))
            if previous != level:
                raise ValueError(
                    f"Existing output uses basis and pseudopotential {previous}, requested {level}. "
                    "Use a separate output path for each reference."
                )
            stored = trace.metadata.get("gaussian_projection", {}).get("density_projection", "charge")
            if stored != density_projection:
                raise ValueError(
                    f"Existing output uses density_projection={stored}, requested {density_projection}. "
                    "Use a separate output path for each projection."
                )
            record.update(_summary(trace))
            if trace.metadata["converged"]:
                if force_method is not None:
                    check_force_method(trace, force_method)
                    if record["forces_error"]:
                        raise ValueError(f"Existing forces failed: {record['forces_error']}")
                    if (
                        "--terminal-diagnostics" in options or row["fragment_atoms"]
                    ) and trace.final_mo_energy is None:
                        raise ValueError("Existing output lacks requested terminal diagnostics")
                record["status"] = "existing"
                return record
            if "recovery_attempts" in trace.metadata:
                record["status"] = "unconverged"  # Recovery already ran and failed.
                return record
            retry = True
        base = [
            "run",
            str(row["xyz"]),
            "--output",
            str(row["output"]),
            "--charge",
            str(row["charge"]),
            "--spin",
            str(row["spin"]),
            "--mode",
            row["mode"],
            "--case-json",
            json.dumps(row["case"], sort_keys=True),
            *options,
        ]
        base += ["--density-projection", density_projection]
        if all_electron:
            base += ["--all-electron", "--basis", level[0]]
        if force_method is not None:
            base += ["--force-method", force_method]
        if row["fragment_atoms"]:
            base += ["--fragment-atoms", row["fragment_atoms"]]
        for extra in (
            [["--recover", "--overwrite"]]
            if retry
            else [["--recover"]]
            if recover
            else [[], ["--recover", "--overwrite"]]
        ):
            stderr = _Tee(sys.stderr)
            with redirect_stderr(stderr):
                status = run_main([*base, *extra])
            attempt = {"options": extra, "exit_status": status}
            if message := stderr.buffer.getvalue().strip():
                attempt["stderr"] = message[-2000:]
            record["attempts"].append(attempt)
            if not row["output"].exists():
                break
            trace = _existing(row, digest)
            record.update(_summary(trace))
            if trace.metadata["converged"]:
                break
        if not record["attempts"] or not row["output"].exists():
            record["status"] = "failed"
        elif not record["converged"]:
            record["status"] = "unconverged"
        elif record["attempts"][-1]["exit_status"]:
            record["status"] = "failed"  # Converged, but forces or another requested step failed.
        else:
            record["status"] = "converged"
    except Exception as error:  # noqa: BLE001 - one failed row must not stop the shard
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
    finally:
        record["wall_s"] = time.perf_counter() - start
    return record


def run_batch(
    manifest,
    *,
    shards,
    shard,
    output_root=None,
    log=None,
    options=(),
    recover=False,
    run_main=None,
    density_projection=None,
    all_electron=False,
    basis=None,
    force_method=None,
    device="gpu",
) -> int:
    """Run a shard. Pass reference settings as keywords so resume checks use the same settings."""
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError("Use --shards N with 0 <= --shard < N")
    if any(
        str(opt).split("=", 1)[0] in ("--all-electron", "--basis", "--force-method", "--device")
        for opt in options
    ):
        raise ValueError("Use run_batch keywords all_electron, basis, force_method and device")
    _validate_device(device, all_electron)
    options = [*options, "--device", device]
    resolve_force_method(all_electron, force_method)
    density_projection = _batch_projection(options, density_projection, all_electron)
    _reference_level(all_electron, basis)
    if run_main is None:
        from .cli import main as run_main
    rows = read_manifest(manifest, output_root)
    root = Path(output_root) if output_root is not None else Path(manifest).parent
    log = Path(log) if log else root / "batch-logs" / f"{Path(manifest).stem}.shard-{shard}-of-{shards}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with log.open("a", encoding="utf-8") as stream:
        for row in rows[shard::shards]:
            record = run_row(
                row,
                list(options),
                recover=recover,
                run_main=run_main,
                density_projection=density_projection,
                all_electron=all_electron,
                basis=basis,
                force_method=force_method,
            )
            failed += record["status"] in {"failed", "unconverged"}
            stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            stream.flush()
            print(
                f"{row['id']} | {record['status']} | {row['output']} | {record['wall_s']:.1f} s", flush=True
            )
    print(f"shard {shard}/{shards}: {len(rows[shard::shards])} rows, {failed} failed | log {log}", flush=True)
    return 1 if failed else 0
