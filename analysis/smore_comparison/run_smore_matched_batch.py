#!/usr/bin/env python3
"""Run the published 10%-sampled or full-path SMORE protocol."""
from __future__ import annotations

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import pandas as pd

from analysis._paths import SMORE_SOURCE_DIR
from analysis.smore_comparison.settings import (
    DEFAULT_OUTPUT, MODES, RunSettings, load_settings, read_fov_outputs,
    validate_manifest,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matlab_quote(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def build_command(matlab: str, source: Path, input_csv: Path, run_dir: Path,
                  settings: RunSettings, backend: str) -> list[str]:
    wrapper_dir = Path(__file__).resolve().parent
    statement = (
        f"addpath('{matlab_quote(wrapper_dir)}'); "
        f"run_smore_matched_fov('{matlab_quote(input_csv)}',"
        f"'{matlab_quote(run_dir)}','{matlab_quote(source)}',"
        f"{settings.path_probability},{settings.max_motifs},{settings.n_train},"
        f"{settings.n_score},'{settings.graph_mode}',{settings.random_seed},"
        f"'{backend}',{str(settings.is_enrich).lower()})"
    )
    return [matlab, "-batch", statement]


def preflight(source: Path, matlab: str, settings: RunSettings) -> str:
    """Check the pinned, unmodified upstream checkout and Linux MEX files."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.STDOUT).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
            text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Cannot inspect SMORE checkout: {source}") from exc
    if commit != settings.smore_commit:
        raise ValueError(f"SMORE commit {commit} does not match {settings.smore_commit}")
    if dirty:
        raise ValueError("SMORE has tracked source changes; use the unmodified pinned checkout")
    for name in ("mtSmore.m", "graph/URPEN.m", "scoreWords.m", "seedEnrichsCount.m"):
        if not (source / "func" / name).is_file():
            raise ValueError(f"Missing upstream function {name}; use the complete pinned checkout")
    for name in ("getZNICIM.mexa64", "getBinomLogPvalues.mexa64"):
        if not (source / "func" / name).is_file():
            raise ValueError(f"Missing {name}; compile the upstream C sources with MATLAB mex")
    executable = shutil.which(matlab)
    if executable is None:
        raise ValueError(f"MATLAB executable not found: {matlab}; use --matlab or SMORE_MATLAB")
    return executable


def select_fovs(manifest: pd.DataFrame, args) -> pd.DataFrame:
    selected = manifest.sort_values("fov")
    if args.task_id is not None:
        if not 0 <= args.task_id < len(selected):
            raise ValueError(f"Task ID must be in 0..{len(selected)-1}")
        return selected.iloc[[args.task_id]]
    if args.fov:
        unknown = set(args.fov) - set(manifest.fov)
        if unknown:
            raise ValueError(f"Unknown FOVs: {sorted(unknown)}")
        return selected[selected.fov.isin(args.fov)]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        return selected.head(args.limit)
    return selected


def run(args) -> None:
    settings = load_settings(args.mode)
    output = args.output_dir.resolve()
    source = args.source.resolve()
    manifest = pd.read_csv(output / "cohort_fovs.csv")
    validate_manifest(manifest)
    if not {"smore_input", "graph_vertices"}.issubset(manifest.columns):
        raise ValueError("Manifest must include smore_input and graph_vertices")
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")
    selected = select_fovs(manifest, args)
    executable = args.matlab if args.dry_run else preflight(source, args.matlab, settings)
    run_dir = output / "runs" / settings.tag(args.backend)
    log_dir = output / "logs" / settings.tag(args.backend)
    print(f"Mode={settings.mode}; backend={args.backend}; run={run_dir}", flush=True)
    for row in selected.itertuples(index=False):
        input_csv = Path(row.smore_input)
        if not input_csv.is_absolute():
            input_csv = output / input_csv
        if not input_csv.is_file():
            raise ValueError(f"Missing input for {row.fov}: {input_csv}")
        marker = run_dir / f"{row.fov}_run.json"
        triplet = [run_dir / f"{row.fov}{suffix}" for suffix in
                   (".mat", "_motifs.csv", "_metadata.csv")]
        if all(p.is_file() for p in triplet):
            read_fov_outputs(run_dir, row.fov, settings, args.backend,
                             int(row.graph_vertices))
            if marker.is_file():
                old = json.loads(marker.read_text())
                if old.get("input_sha256") != digest(input_csv):
                    raise ValueError(f"{row.fov}: input changed since the completed run")
                if old.get("wrapper_sha256") != digest(Path(__file__).with_name("run_smore_matched_fov.m")):
                    raise ValueError(f"{row.fov}: MATLAB wrapper changed since the completed run")
                if args.backend == "cpu":
                    shim_dir = Path(__file__).with_name("smore_matlab_shims")
                    current = {p.name: digest(p) for p in shim_dir.glob("*.m")}
                    if old.get("cpu_shims_sha256") != current:
                        raise ValueError(f"{row.fov}: CPU compatibility source changed since the completed run")
            print(f"{row.fov}: validated complete outputs; skipping", flush=True)
            continue
        command = build_command(executable, source, input_csv, run_dir, settings, args.backend)
        if args.dry_run:
            print(json.dumps({"fov": row.fov, "command": command}), flush=True)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{row.fov}.log"
        started = datetime.now(timezone.utc).isoformat()
        clock = time.monotonic()
        print(f"{row.fov}: running {int(row.graph_vertices)} cells", flush=True)
        try:
            with log_path.open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                               timeout=args.timeout, check=True)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"SMORE failed on {row.fov}; inspect {log_path}") from exc
        read_fov_outputs(run_dir, row.fov, settings, args.backend, int(row.graph_vertices))
        provenance = dict(settings=settings.as_dict(), backend=args.backend,
                          input_sha256=digest(input_csv), source=str(source),
                          wrapper_sha256=digest(Path(__file__).with_name("run_smore_matched_fov.m")),
                          started_utc=started,
                          finished_utc=datetime.now(timezone.utc).isoformat(),
                          elapsed_seconds=time.monotonic()-clock)
        if args.backend == "cpu":
            shim_dir = Path(__file__).with_name("smore_matlab_shims")
            provenance["cpu_shims_sha256"] = {p.name: digest(p) for p in shim_dir.glob("*.m")}
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(provenance, indent=2)+"\n")
        temporary.replace(marker)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--source", type=Path, default=SMORE_SOURCE_DIR, help="Pinned upstream SMORE Git checkout")
    parser.add_argument("--matlab", default=os.environ.get("SMORE_MATLAB", "matlab"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--fov", action="append")
    selection.add_argument("--task-id", type=int, help="Zero-based row after sorting by FOV")
    selection.add_argument("--limit", type=int)
    selection.add_argument("--all-fovs", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate cohort/input paths and print commands; no MATLAB or writes")
    parser.add_argument("--timeout", type=int, default=84600, help="Per-FOV seconds")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
