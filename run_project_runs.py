#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent
FEATURE_SELECTION = ROOT / "feature_selection.py"

SMALL_DIR = ROOT / "Small_data"
LARGE_DIR = ROOT / "CS170_Large_DataSets_all"

SANITY_1 = ROOT / "SanityCheck_DataSet__1.txt"
SANITY_2 = ROOT / "SanityCheckDataSet__2.txt"

SMALL_GLOB = "CS170_Small_DataSet__*.txt"
LARGE_GLOB = "CS170_Large_DataSet__*.txt"

NUM_RE = re.compile(r"__([0-9]+)\.txt$")


@dataclass(frozen=True)
class RunResult:
    label: str
    cmd: List[str]
    exit_code: int
    seconds: float
    output_path: Path


def parse_dataset_number(path: Path) -> int:
    match = NUM_RE.search(path.name)
    if not match:
        raise ValueError(f"could not parse dataset number from: {path}")
    return int(match.group(1))


def timestamped_runs_dir(base: Path) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return base / stamp


def run_command(
    label: str,
    cmd: Sequence[str],
    output_path: Path,
    timeout_sec: Optional[int],
) -> RunResult:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    start = dt.datetime.now()
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=None if not timeout_sec or timeout_sec <= 0 else timeout_sec,
            check=False,
        )
        output = proc.stdout or ""
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + "\n[TIMEOUT]\n"
        exit_code = 124

    end = dt.datetime.now()
    seconds = (end - start).total_seconds()

    output_path.write_text(output, encoding="utf-8")
    return RunResult(label=label, cmd=list(cmd), exit_code=exit_code, seconds=seconds, output_path=output_path)


def approx_equal(a: float, b: float, eps: float = 1e-6) -> bool:
    return abs(a - b) <= eps


def run_sanity_checks(runs_dir: Path) -> Tuple[bool, List[RunResult]]:
    results: List[RunResult] = []

    cmd_1 = ["python3", str(FEATURE_SELECTION), "--file", str(SANITY_1), "--evaluate", "7", "10", "12"]
    res_1 = run_command("sanity1_eval_7_10_12", cmd_1, runs_dir / "sanity1_eval_7_10_12.txt", timeout_sec=120)
    results.append(res_1)

    cmd_2 = ["python3", str(FEATURE_SELECTION), "--file", str(SANITY_2), "--evaluate", "10", "8", "2"]
    res_2 = run_command("sanity2_eval_10_8_2", cmd_2, runs_dir / "sanity2_eval_10_8_2.txt", timeout_sec=120)
    results.append(res_2)

    ok = True
    for expected, res in [(0.95, res_1), (0.96, res_2)]:
        if res.exit_code != 0:
            ok = False
            continue
        try:
            value = float(res.output_path.read_text(encoding="utf-8").strip().splitlines()[-1])
        except Exception:
            ok = False
            continue
        if not approx_equal(value, expected, eps=1e-6):
            ok = False

    return ok, results


def dataset_paths(kind: str) -> List[Path]:
    if kind == "small":
        base = SMALL_DIR
        pattern = SMALL_GLOB
    elif kind == "large":
        base = LARGE_DIR
        pattern = LARGE_GLOB
    else:
        raise ValueError(f"unknown kind: {kind}")

    paths = sorted(base.glob(pattern), key=parse_dataset_number)
    if not paths:
        raise SystemExit(f"no datasets found for {kind} at {base}")
    return paths


def run_search_for_dataset(
    dataset_kind: str,
    dataset_path: Path,
    algorithm: str,
    runs_dir: Path,
    timeout_sec: Optional[int],
) -> RunResult:
    num = parse_dataset_number(dataset_path)
    out = runs_dir / dataset_kind / f"{dataset_kind}_{num:03d}_{algorithm}.txt"
    cmd = ["python3", str(FEATURE_SELECTION), "--file", str(dataset_path), "--algorithm", algorithm]
    return run_command(f"{dataset_kind}_{num}_{algorithm}", cmd, out, timeout_sec=timeout_sec)


def run_for_assigned(
    small_num: int,
    large_num: int,
    algorithms: Sequence[str],
    runs_dir: Path,
    timeout_sec: Optional[int],
) -> List[RunResult]:
    results: List[RunResult] = []

    small_path = SMALL_DIR / f"CS170_Small_DataSet__{small_num}.txt"
    large_path = LARGE_DIR / f"CS170_Large_DataSet__{large_num}.txt"
    if not small_path.exists():
        raise SystemExit(f"assigned small dataset not found: {small_path}")
    if not large_path.exists():
        raise SystemExit(f"assigned large dataset not found: {large_path}")

    for algo in algorithms:
        results.append(run_search_for_dataset("small", small_path, algo, runs_dir, timeout_sec))
    for algo in algorithms:
        results.append(run_search_for_dataset("large", large_path, algo, runs_dir, timeout_sec))

    return results


def run_for_all(
    kinds: Sequence[str],
    algorithms: Sequence[str],
    runs_dir: Path,
    timeout_sec: Optional[int],
    limit: Optional[int],
) -> List[RunResult]:
    results: List[RunResult] = []

    for kind in kinds:
        paths = dataset_paths(kind)
        if limit and limit > 0:
            paths = paths[:limit]
        for path in paths:
            for algo in algorithms:
                results.append(run_search_for_dataset(kind, path, algo, runs_dir, timeout_sec))

    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Run feature selection across datasets and save outputs under runs/.\n\n"
            "Recommended workflow before writing the report:\n"
            "  1) sanity checks\n"
            "  2) your assigned small + large datasets (forward + backward)\n"
            "Running ALL datasets is optional and can take a long time."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--runs-dir", default=str(ROOT / "runs"), help="Base directory for outputs (default: ./runs).")
    p.add_argument("--timeout-sec", type=int, default=0, help="Per-run timeout seconds (0 disables).")
    p.add_argument("--algorithm", choices=["forward", "backward", "both"], default="both")

    p.add_argument("--sanity", action="store_true", help="Run sanity checks.")

    p.add_argument("--assigned", action="store_true", help="Run assigned small/large datasets.")
    p.add_argument("--small", type=int, help="Assigned small dataset number (e.g. 46).")
    p.add_argument("--large", type=int, help="Assigned large dataset number (e.g. 44).")

    p.add_argument("--all", action="store_true", help="Run ALL datasets in Small_data and CS170_Large_DataSets_all.")
    p.add_argument("--kinds", choices=["small", "large", "both"], default="both", help="Kinds to run with --all.")
    p.add_argument("--limit", type=int, default=0, help="Optional limit per kind for --all (0 disables).")
    return p


def main() -> None:
    args = build_parser().parse_args()

    runs_base = Path(args.runs_dir)
    runs_dir = timestamped_runs_dir(runs_base)

    if args.algorithm == "both":
        algorithms = ["forward", "backward"]
    else:
        algorithms = [args.algorithm]

    any_mode = args.sanity or args.assigned or args.all
    if not any_mode:
        raise SystemExit("Pick what to run: --sanity and/or --assigned and/or --all")

    all_results: List[RunResult] = []

    if args.sanity:
        ok, sanity_results = run_sanity_checks(runs_dir)
        all_results.extend(sanity_results)
        if not ok:
            print("Sanity checks: FAIL (see output files under runs/)", file=sys.stderr)
        else:
            print("Sanity checks: PASS")

    if args.assigned:
        if args.small is None or args.large is None:
            raise SystemExit("--assigned requires --small <n> and --large <n>")
        assigned_results = run_for_assigned(
            small_num=args.small,
            large_num=args.large,
            algorithms=algorithms,
            runs_dir=runs_dir,
            timeout_sec=args.timeout_sec,
        )
        all_results.extend(assigned_results)

    if args.all:
        kinds = ["small", "large"] if args.kinds == "both" else [args.kinds]
        limit = args.limit if args.limit and args.limit > 0 else None
        all_results.extend(
            run_for_all(
                kinds=kinds,
                algorithms=algorithms,
                runs_dir=runs_dir,
                timeout_sec=args.timeout_sec,
                limit=limit,
            )
        )

    failures = [r for r in all_results if r.exit_code != 0]
    print(f"Outputs saved under: {runs_dir}")
    print(f"Runs: {len(all_results)} | Failures: {len(failures)}")
    if failures:
        for r in failures[:20]:
            print(f"FAILED: {r.label} exit={r.exit_code} file={r.output_path}")
        if len(failures) > 20:
            print(f"... and {len(failures) - 20} more failures")


if __name__ == "__main__":
    main()