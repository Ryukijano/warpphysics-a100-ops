"""Summarise multi-seed runs: per-seed values, mean and sample standard deviation of pos_rmse_mm.

Reads <runs_dir>/<config>_s<seed>/eval_*.json for every (config, seed) pair given, keeps the rows with
regime_subset "all", and writes one Markdown table per config and split. Values are copied from the
eval files unrounded; mean and std (n-1) are computed here and labelled as derived. Nothing is filled
in. Each of these is reported as "PROBLEM:" and makes the exit status 1:
  - a run folder with no eval files, or an eval file that cannot be read or parsed;
  - a run without an exit_code file (still running, killed, or launched before r1_dynamics.sbatch
    wrote one; pass --allow-missing-exit-code for those) or with a non-zero exit_code;
  - a row whose seed differs from the folder's seed;
  - an expected stage (--stages) with no evaluation in any seed of a config;
  - a method evaluated in a config but missing a split, horizon or seed there.
Repeated seeds in --seeds are refused, since they would count one run twice.

Usage:
  python isambard/aggregate_seeds.py RUNS_DIR OUT.md --seeds 42 43 44 \
      --configs d3_512_v2_rerun_gh200_full d3_768_v2_rerun_gh200_full_gc \
                d3_768_v1_rerun_gh200_full d0_192_v1_rerun_gh200_full
  Eval-only runs: add --stages 1step.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HORIZONS = (1, 4, 16, 32)
SPLITS = ("test_id", "test_ood")
STAGE_ORDER = ("1step", "2step", "4step")


def load_runs(
    runs_dir: Path, config: str, seeds: Sequence[int], require_exit_code: bool = True
) -> Tuple[Dict[Tuple[str, str, int, int], float], List[str]]:
    """Return {(method, split, horizon, seed): pos_rmse_mm} and a list of problems found."""
    values: Dict[Tuple[str, str, int, int], float] = {}
    problems: List[str] = []
    for seed in seeds:
        run = runs_dir / f"{config}_s{seed}"
        exit_p = run / "exit_code"
        if exit_p.is_file():
            code = exit_p.read_text().strip()
            if code != "0":
                problems.append(f"{run.name}: exit_code {code!r}")
        elif require_exit_code and run.is_dir():
            problems.append(f"{run.name}: no exit_code file (still running, killed, or launched before the marker)")
        files = sorted(run.glob("eval_*.json"))
        if not files:
            problems.append(f"{run.name}: no eval_*.json")
            continue
        for f in files:
            try:
                rows = json.loads(f.read_text())
            except (OSError, ValueError) as e:
                problems.append(f"{run.name}/{f.name}: unreadable ({type(e).__name__})")
                continue
            for r in rows:
                if r.get("regime_subset") != "all" or r.get("split") not in SPLITS:
                    continue
                if int(r.get("seed", -1)) != seed:
                    problems.append(f"{f.name}: row seed {r.get('seed')} != {seed}")
                    continue
                values[(r["method"], r["split"], int(r["horizon"]), seed)] = float(r["pos_rmse_mm"])
    return values, problems


def completeness_problems(
    config: str, values: Dict[Tuple[str, str, int, int], float], seeds: Sequence[int], stages: Sequence[str]
) -> List[str]:
    """Expected stages never evaluated, and gaps in the (split, horizon, seed) grid of each method seen."""
    problems: List[str] = []
    methods = sorted({k[0] for k in values})
    for tag in stages:
        if not any(tag in m for m in methods):
            problems.append(f"{config}: no {tag} evaluation in any seed")
    for m in methods:
        for split in SPLITS:
            for h in HORIZONS:
                lacking = [s for s in seeds if (m, split, h, s) not in values]
                if lacking:
                    problems.append(
                        f"{config}: {m} {split} h={h} missing for seed(s) " + ", ".join(str(s) for s in lacking)
                    )
    return problems


def mean_std(xs: List[float]) -> Tuple[float, Optional[float]]:
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _stage_key(method: str) -> int:
    for i, tag in enumerate(STAGE_ORDER):
        if tag in method:
            return i
    return len(STAGE_ORDER)


def render(
    runs_dir: Path,
    configs: List[str],
    seeds: List[int],
    stages: Sequence[str] = STAGE_ORDER,
    require_exit_code: bool = True,
) -> str:
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"repeated seed in {seeds}: each seed must be given once")
    out: List[str] = [
        "Metric: `pos_rmse_mm`, regime subset `all`. Per-seed columns are copied unrounded from the eval files. "
        "Mean and std (sample, n-1) are derived here; with n=3 seeds the std is a rough spread, not a "
        "confidence interval.",
    ]
    for config in configs:
        values, problems = load_runs(runs_dir, config, seeds, require_exit_code)
        problems += completeness_problems(config, values, seeds, stages)
        out.append(f"\n## {config}\n")
        for p in problems:
            out.append(f"- PROBLEM: {p}")
        methods = sorted({k[0] for k in values}, key=lambda m: (_stage_key(m), m))
        for split in SPLITS:
            out.append(f"\n### {split}\n")
            out.append("| method | h | " + " | ".join(f"seed {s}" for s in seeds) + " | n | mean (derived) | std (derived) |")
            out.append("|---|---|" + "---|" * len(seeds) + "---|---|---|")
            for m in methods:
                for h in HORIZONS:
                    per = [values.get((m, split, h, s)) for s in seeds]
                    have = [v for v in per if v is not None]
                    if not have:
                        continue
                    mu, sd = mean_std(have)
                    cells = ["missing" if v is None else repr(v) for v in per]
                    out.append(
                        f"| {m} | {h} | " + " | ".join(cells) + f" | {len(have)} | {mu!r} | "
                        + ("n/a" if sd is None else repr(sd)) + " |"
                    )
    return "\n".join(out) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--stages", nargs="+", default=list(STAGE_ORDER), choices=STAGE_ORDER,
                    help="stages every config must have evaluated (default: all three)")
    ap.add_argument("--allow-missing-exit-code", action="store_true",
                    help="accept runs launched before r1_dynamics.sbatch wrote exit_code")
    args = ap.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        ap.error(f"repeated seed in --seeds {args.seeds}")
    text = render(args.runs_dir, args.configs, args.seeds, args.stages, not args.allow_missing_exit_code)
    args.out.write_text(text)
    print(text)
    return 1 if "PROBLEM:" in text else 0


if __name__ == "__main__":
    raise SystemExit(main())
