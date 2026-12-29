"""Command-line interface for single-molecule traces."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from pathlib import Path

from .archive import save_trace
from .scf import (
    DENSITY_PROJECTIONS,
    DIIS_MAX_CYCLE,
    NEWTON_MAX_CYCLE,
    _reference_level,
    _resolve_projection,
    run_scf,
    run_stability_scf,
)


def _read_xyz(raw: bytes) -> list[tuple[str, tuple[float, float, float]]]:
    lines = raw.decode("utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError("Expected an XYZ atom count and comment line")
    count = int(lines[0])
    if count < 1 or len(lines) < count + 2 or any(line.strip() for line in lines[count + 2 :]):
        raise ValueError("Expected a single XYZ geometry with the declared number of atoms")
    atoms = []
    for line in lines[2 : count + 2]:
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"Expected an element and three coordinates on XYZ line {line!r}")
        x, y, z = (float(component) for component in fields[1:])
        if not all(math.isfinite(component) for component in (x, y, z)):
            raise ValueError("XYZ coordinates must be finite")
        atoms.append((fields[0], (x, y, z)))
    return atoms


def _force_args(parser):
    parser.add_argument("--forces", action="store_true", help="Add forces of each converged terminal state")
    parser.add_argument(
        "--terminal-diagnostics",
        action="store_true",
        help="Add terminal orbital energies, HOMO/LUMO gaps and fragment charges",
    )
    _fragment_atoms_arg(parser)
    _grid_response_arg(parser)


def _fragment_atoms_arg(parser):
    from .terminal import parse_fragments

    parser.add_argument(
        "--fragment-atoms",
        type=parse_fragments,
        metavar="GROUPS",
        help="Zero-based atom groups for fragment charges, e.g. '0-12;13-40' (implies terminal diagnostics)",
    )


def _grid_response_arg(parser):
    from .terminal import GRID_RESPONSE

    parser.add_argument(
        "--grid-response",
        action=argparse.BooleanOptionalAction,
        default=GRID_RESPONSE,
        help="Include quadrature-weight response in analytic gradients (default: %(default)s)",
    )


def _attach_terminal(trace, args, solver=None):
    import numpy as np

    from .terminal import TerminalState, terminal_labels

    if solver is not None:
        from .all_electron import inline_terminal_labels

        arrays, metadata = inline_terminal_labels(
            trace,
            solver,
            forces=args.forces,
            force_method=args.force_method,
            terminal_diagnostics=args.terminal_diagnostics,
            fragments=args.fragment_atoms,
            grid_response=args.grid_response,
        )
    else:
        arrays, metadata = terminal_labels(
            TerminalState.from_trace(trace),
            forces=args.forces,
            force_method=args.force_method,
            terminal_diagnostics=args.terminal_diagnostics or args.forces,
            fragments=args.fragment_atoms,
            grid_response=args.grid_response,
            source="inline",
        )
    trace.forces_ha_bohr = arrays.get("forces_ha_bohr")
    if "final_mo_energy_alpha" in arrays:
        trace.final_mo_energy = np.stack((arrays["final_mo_energy_alpha"], arrays["final_mo_energy_beta"]))
    trace.metadata.update(metadata)


def _terminal_failed(metadata):
    return any(metadata.get(key, {}).get("error") for key in ("forces", "terminal_diagnostics"))


def _posthoc_jobs(args):
    import numpy as np

    jobs = {}
    for src in args.sources:
        if src.is_dir():
            if args.output.resolve().is_relative_to(src.resolve()):
                raise ValueError("Choose an output directory outside the source trace directory")
            paths = sorted(src.rglob("*.npz"))
        else:
            if args.output.resolve() == src.resolve().parent:
                raise ValueError("Choose an output directory other than the source archive's directory")
            paths = [src]
        for path in paths:
            if not path.is_file() or path.suffix != ".npz":
                raise ValueError(f"Expected an SCF trace archive at {path}")
            if src.is_dir():
                with np.load(path, allow_pickle=False) as archive:
                    if "coefficient_metadata_json" in archive.files:
                        continue
            output = args.output / (path.relative_to(src) if src.is_dir() else path.name)
            if output in jobs:
                raise ValueError(f"Multiple input traces map to {output}")
            jobs[output] = path
    if not jobs:
        raise ValueError("No SCF trace archives found")
    return list(jobs.items())[args.shard :: args.shards]


def _posthoc(args):
    import json

    from .augment import augment_archive

    if args.shards < 1 or not 0 <= args.shard < args.shards:
        raise ValueError("Use --shards N with 0 <= --shard < N")
    failed = 0
    for output, source in _posthoc_jobs(args):
        try:
            summary = augment_archive(
                source,
                output,
                grid_response=args.grid_response,
                force_method=args.force_method,
                terminal_diagnostics=args.terminal_diagnostics,
                fragments=args.fragment_atoms,
                overwrite=args.overwrite,
            )
        except (OSError, ValueError, RuntimeError) as error:
            summary = {
                "source": str(source),
                "output": str(output),
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
        failed += bool(summary.get("error"))
        print(json.dumps(summary, sort_keys=True), flush=True)
    return 1 if failed else 0


def _case_json(text):
    import json

    try:
        case = json.loads(text)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"Invalid case JSON: {error}") from error
    if not isinstance(case, dict):
        raise argparse.ArgumentTypeError("The case JSON must be an object")
    return case


def _batch(args):
    from .batch import run_batch

    options = ["--label-every", str(args.label_every)]
    if not args.gaussian_coefficients:
        options.append("--no-gaussian-coefficients")
    if args.forces:
        options.append("--forces")
    if args.terminal_diagnostics:
        options.append("--terminal-diagnostics")
    if not args.grid_response:
        options.append("--no-grid-response")
    return run_batch(
        args.manifest,
        shards=args.shards,
        shard=args.shard,
        output_root=args.output_root,
        log=args.log,
        options=options,
        recover=args.recover,
        density_projection=args.density_projection,
        all_electron=args.all_electron,
        basis=args.basis,
        force_method=args.force_method,
        device=args.device,
    )


def _atom_list(text):
    try:
        return [int(item) for item in text.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Expected comma-separated atom indices, got {text!r}") from error


def _reference_density(path, atoms, args):
    import numpy as np
    from pyscf.data.elements import charge as atomic_number
    from pyscf.data.nist import BOHR

    from .archive import load_trace

    trace = load_trace(path)
    meta = trace.metadata
    coordinates = np.array([xyz for _, xyz in atoms]) / BOHR
    numbers = [atomic_number(symbol) for symbol, _ in atoms]
    if list(trace.atomic_numbers) != numbers or not np.allclose(
        trace.coordinates_bohr, coordinates, rtol=0, atol=1e-6
    ):
        raise ValueError(f"{path} holds a different geometry than {args.xyz}")
    if (meta.get("charge"), meta.get("spin")) != (args.charge, args.spin):
        raise ValueError(f"{path} has charge {meta.get('charge')} and spin {meta.get('spin')}")
    restricted = args.mode == "rks" or (args.mode == "auto" and args.spin == 0)
    if meta.get("mode") != ("rks" if restricted else "uks"):
        raise ValueError(f"{path} is a {meta.get('mode')} trace; pass the matching --mode")
    if (meta["basis"], meta["pseudopotential"]) != _reference_level(args.all_electron, args.basis):
        raise ValueError(f"{path} uses a different orbital basis or pseudopotential")
    return trace.final_density.matrices(len(trace.overlap))


def _fdcheck(args):
    import json

    from .fdcheck import fd_check

    atoms = _read_xyz(args.xyz.read_bytes())
    density = None
    if args.reference is not None:
        density = _reference_density(args.reference, atoms, args)
    report = fd_check(
        atoms,
        charge=args.charge,
        spin=args.spin,
        mode=args.mode,
        atom_indices=args.atoms,
        step_bohr=args.step_bohr,
        device=args.device,
        density_fit=args.density_fit,
        tolerance=args.tolerance,
        grid_response=args.grid_response,
        reference_density=density,
        all_electron=args.all_electron,
        basis=args.basis,
    )
    report["xyz_name"] = args.xyz.name
    if args.reference is not None:
        report["reference_archive"] = str(args.reference)
    text = json.dumps(report, indent=1, sort_keys=True, allow_nan=False)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(f".{args.output.name}.tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, args.output)
        key = f"grid_response_{str(report['settings']['grid_response']).lower()}"
        print(
            f"{args.xyz} | {'passed' if report['passed'] else 'FAILED'} | max |F_analytic - F_fd| = "
            f"{report['max_abs_difference_ha_bohr'][key]:.3g} Ha/bohr | {len(report['displacements'])} "
            f"displaced SCFs | {args.output}"
        )
    return 0 if report["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scf-traces", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run one XYZ case and save its SCF labels")
    run.add_argument("xyz", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--charge", type=int, default=0)
    run.add_argument("--spin", type=int, default=0, help="N_alpha - N_beta")
    run.add_argument("--mode", choices=("auto", "rks", "uks"), default="auto")
    run.add_argument(
        "--fragment",
        metavar=("CHARGE", "SPIN"),
        type=int,
        nargs=2,
        action="append",
        help="Atomic charge and signed spin for a UKS fragment guess. Repeat in XYZ order.",
    )
    run.add_argument("--broken-symmetry", action="store_true", help="Seed opposite spins on H2")
    run.add_argument(
        "--stability-uks-output",
        type=Path,
        help="Check RKS spin stability and save a separate UKS archive if unstable",
    )
    run.add_argument("--label-every", type=int, default=1, metavar="N")
    run.add_argument(
        "--max-cycle",
        type=int,
        default=DIIS_MAX_CYCLE,
        help="Maximum DIIS cycles (%(default)s by default)",
    )
    run.add_argument(
        "--newton-max-cycle",
        type=int,
        default=NEWTON_MAX_CYCLE,
        help="Maximum Newton macrocycles if DIIS fails convergence checks (%(default)s by default, 0 disables)",
    )
    run.add_argument(
        "--recover",
        action="store_true",
        help="Retry failed Newton with Aufbau occupations and fixed-spin smearing warm starts",
    )
    run.add_argument("--save-fock", action="store_true", help="Include raw Fock matrices")
    run.add_argument(
        "--density-fit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit Coulomb integrals (PySCF default for GTH, def2-universal-jkfit for all-electron)",
    )
    run.add_argument(
        "--gaussian-coefficients",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Embed matched Gaussian + diffuse potential/density pairs in each trace (default: enabled)",
    )
    _force_args(run)
    run.add_argument(
        "--case-json",
        type=_case_json,
        metavar="JSON",
        help="JSON object stored as metadata['case'] (dataset, parent id, split, ...)",
    )
    run.add_argument("--overwrite", action="store_true")
    run.add_argument("--verbose", action="store_true", help="Show the reference SCF log")
    forces = commands.add_parser(
        "forces", help="Copy existing traces to a new directory and add terminal-state forces"
    )
    forces.add_argument("sources", nargs="+", type=Path, help="Trace archives or directories")
    forces.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for augmented copies (sources are never modified)",
    )
    _fragment_atoms_arg(forces)
    forces.add_argument(
        "--terminal-diagnostics",
        action="store_true",
        help="Also compute orbital diagnostics with Hellmann-Feynman labels",
    )
    _grid_response_arg(forces)
    forces.add_argument("--shards", type=int, default=1, help="Split the archives into N shards")
    forces.add_argument("--shard", type=int, default=0, help="Zero-based shard to process")
    forces.add_argument("--overwrite", action="store_true", help="Recompute existing outputs")
    fdcheck = commands.add_parser(
        "fdcheck", help="Compare analytic forces with central differences of reconverged energies"
    )
    fdcheck.add_argument("xyz", type=Path)
    fdcheck.add_argument("--charge", type=int, default=0)
    fdcheck.add_argument("--spin", type=int, default=0, help="N_alpha - N_beta")
    fdcheck.add_argument("--mode", choices=("auto", "rks", "uks"), default="auto")
    fdcheck.add_argument(
        "--reference",
        type=Path,
        metavar="ARCHIVE",
        help="Seed the reference SCF with this trace's terminal density (same geometry)",
    )
    fdcheck.add_argument("--atoms", type=_atom_list, help="Comma-separated zero-based atoms (default: all)")
    fdcheck.add_argument("--step-bohr", type=float, default=1e-3)
    fdcheck.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Device for the reference and displaced SCF energies",
    )
    fdcheck.add_argument("--density-fit", action=argparse.BooleanOptionalAction, default=True)
    fdcheck.add_argument(
        "--tolerance",
        type=float,
        default=1e-5,
        help="Largest accepted force difference in Ha/bohr (%(default)s by default)",
    )
    _grid_response_arg(fdcheck)
    fdcheck.add_argument("--output", type=Path, help="JSON report path (default: standard output)")
    batch = commands.add_parser("batch", help="Run one shard of a CSV manifest of XYZ cases")
    batch.add_argument(
        "manifest",
        type=Path,
        help="CSV with columns id, xyz, charge, spin, mode, output[, fragment_atoms, ...]",
    )
    batch.add_argument("--shards", type=int, default=1, help="Number of shards (rows i, i+N, ...)")
    batch.add_argument("--shard", type=int, default=0, help="Zero-based shard to run")
    batch.add_argument(
        "--output-root", type=Path, help="Root for relative outputs (default: manifest directory)"
    )
    batch.add_argument("--log", type=Path, help="JSON-lines log (default: OUTPUT_ROOT/batch-logs/...)")
    batch.add_argument("--label-every", type=int, default=1, metavar="N")
    batch.add_argument("--recover", action="store_true", help="Run every row with --recover")
    batch.add_argument("--gaussian-coefficients", action=argparse.BooleanOptionalAction, default=True)
    for command in (run, batch):
        command.add_argument(
            "--device",
            choices=("cpu", "gpu"),
            default="gpu",
            help="Trace generation device (default: gpu). CPU requires --all-electron.",
        )
        command.add_argument(
            "--density-projection",
            choices=DENSITY_PROJECTIONS,
            help="Gaussian density fit (default: field_preserving for all-electron, charge for GTH)",
        )
    batch.add_argument("--forces", action="store_true")
    batch.add_argument("--terminal-diagnostics", action="store_true")
    _grid_response_arg(batch)
    from .terminal import FORCE_METHODS, resolve_force_method

    for command in (run, batch, forces):
        command.add_argument(
            "--force-method",
            choices=FORCE_METHODS,
            help="Request force labels (default with --forces is hellmann-feynman for "
            "all-electron, analytic for GTH)",
        )
    for command in (run, batch, fdcheck):
        command.add_argument(
            "--all-electron",
            action="store_true",
            help="Run all-electron PBE instead of the default GTH-PBE/GTH-TZVP",
        )
        command.add_argument("--basis", help="All-electron orbital basis (default: sigma-tzhf)")
    args = parser.parse_args(argv)

    try:
        if args.command == "forces":
            return _posthoc(args)
        if args.command == "fdcheck":
            return _fdcheck(args)
        if args.force_method is not None:
            resolve_force_method(args.all_electron, args.force_method)
            args.forces = True
        if args.command == "batch":
            return _batch(args)
        uks_output = args.stability_uks_output
        outputs = [args.output]
        if uks_output is not None:
            if args.spin or args.mode == "uks" or args.broken_symmetry or args.fragment:
                raise ValueError("The stability check requires a zero-spin RKS run")
            if uks_output.resolve() == args.output.resolve():
                raise ValueError("RKS and stability-seeded UKS require distinct output paths")
            outputs.append(uks_output)
        for output in outputs:
            if output.suffix != ".npz":
                raise ValueError("The output path must end in .npz")
            if output.exists() and not args.overwrite:
                raise FileExistsError(f"Output already exists at {output}")

        raw = args.xyz.read_bytes()
        atoms = _read_xyz(raw)
        terminal = args.forces or args.terminal_diagnostics or args.fragment_atoms is not None
        if args.fragment_atoms is not None:
            from .terminal import validate_fragments

            validate_fragments(args.fragment_atoms, len(atoms))
        settings = dict(
            charge=args.charge,
            label_every=args.label_every,
            max_cycle=args.max_cycle,
            newton_max_cycle=args.newton_max_cycle,
            recover=args.recover,
            density_fit=args.density_fit,
            all_electron=args.all_electron,
            device=args.device,
            basis=args.basis,
            gaussian_coefficients=args.gaussian_coefficients,
            density_projection=_resolve_projection(
                args.density_projection,
                all_electron=args.all_electron,
                gaussian_coefficients=args.gaussian_coefficients,
            ),
            save_fock=args.save_fock,
            verbose=4 if args.verbose else 0,
        )
        if terminal and args.all_electron:
            settings["on_terminal"] = lambda result, solver: _attach_terminal(result, args, solver)
        uks_trace = None
        if uks_output is None:
            trace = run_scf(
                atoms,
                spin=args.spin,
                mode=args.mode,
                broken_symmetry=args.broken_symmetry,
                fragments=args.fragment,
                **settings,
            )
        else:
            trace, uks_trace = run_stability_scf(atoms, **settings)
        archived = [(args.output, trace)]
        if uks_trace is not None:
            trace.metadata["stability_uks_archive"] = os.path.relpath(uks_output, args.output.parent)
            # Publish the UKS archive before the RKS archive that references it.
            archived.insert(0, (uks_output, uks_trace))
        input_metadata = {"xyz_name": args.xyz.name, "xyz_sha256": hashlib.sha256(raw).hexdigest()}
        if args.case_json is not None:
            input_metadata["case"] = args.case_json
        for output, result in archived:
            if terminal and not args.all_electron:
                _attach_terminal(result, args)
            result.metadata.update(input_metadata)
            save_trace(output, result, overwrite=args.overwrite)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 1

    for output, result in reversed(archived):
        _report(output, result, parser.prog)
    if uks_output is not None:
        print(f"RKS spin stability = {trace.metadata['rks_stability']}")
        if stability_error := trace.metadata.get("stability_error"):
            print(f"{parser.prog}: Stability workflow failed: {stability_error}", file=sys.stderr)
            return 1
    terminal_failed = any(_terminal_failed(result.metadata) for _, result in archived)
    return 0 if all(result.metadata["converged"] for _, result in archived) and not terminal_failed else 1


def _report(output, trace, prog):
    converged = trace.metadata["converged"]
    status = "converged" if converged else "unconverged"
    if newton_error := trace.metadata.get("newton_error"):
        print(f"{prog}: Newton fallback failed: {newton_error}", file=sys.stderr)
    if trace.metadata.get("solver_converged") and not converged:
        print(f"{prog}: Terminal density failed the raw-Fock convergence check", file=sys.stderr)
    for attempt in trace.metadata.get("recovery_attempts", []):
        details = [f"recovery={attempt['method']}"]
        if "width_ha" in attempt:
            details.append(f"sigma={attempt['width_ha']:.3g} Ha")
        if error := attempt.get("error"):
            details.append(error)
        else:
            details.append(f"cycles={attempt['cycles']}")
            details.append(f"solver_converged={attempt['solver_converged']}")
            if (residual := attempt.get("terminal_density_residual")) is not None:
                details.append(f"raw_residual={residual:.6g}")
            if "converged" in attempt:
                details.append(f"accepted={attempt['converged']}")
        print(f"{output} | " + " | ".join(details))
    print(f"{output} | {status} | labeled steps = {len(trace.steps)} | E = {trace.total_energy_ha:.12f} Ha")
    if diagnostics := trace.metadata.get("terminal_diagnostics"):
        if diagnostics["error"]:
            print(
                f"{prog}: Terminal diagnostics failed for {output}: {diagnostics['error']}", file=sys.stderr
            )
        else:
            gap = diagnostics["gap_ha_min"]
            line = f"{output} | min HOMO-LUMO gap = " + ("n/a" if gap is None else f"{gap:.6f} Ha")
            if charges := diagnostics["fragment_charges"]:
                line += " | Mulliken fragment charges = " + " ".join(f"{q:+.4f}" for q in charges["mulliken"])
            print(line)
    if forces := trace.metadata.get("forces"):
        if forces["error"]:
            print(f"{prog}: Forces not stored for {output}: {forces['error']}", file=sys.stderr)
        else:
            method = (
                f"restart dE = {forces['restart_de_ha']:.3g} Ha"
                if "restart_de_ha" in forces
                else forces["method"]
            )
            print(
                f"{output} | forces | max |F| = {forces['max_abs_ha_bohr']:.6g} Ha/bohr "
                f"| {method} | {forces['wall_s']:.1f} s"
            )
