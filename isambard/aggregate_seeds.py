"""Summarise multi-seed runs: per-seed values, mean and sample standard deviation of pos_rmse_mm.

Reads <runs_dir>/<config>_s<seed>/eval_*.json for every (config, seed) pair given, keeps the rows with
regime_subset "all", and writes one Markdown table per config and split. Values are copied from the
eval files unrounded; mean and std (n-1) are computed here and labelled as derived. A missing run or
eval file is reported, never filled in.

Usage:
  python isambard/aggregate_seeds.py RUNS_DIR OUT.md --seeds 42 43 44 \
      --configs d3_512_v2_rerun_gh200_full d3_768_v2_rerun_gh200_full_gc \
                d3_768_v1_rerun_gh200_full d0_192_v1_rerun_gh200_full
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HORIZONS = (1, 4, 16, 32)
SPLITS = ("test_id", "test_ood")
STAGE_ORDER = ("1step", "2step", "4step")


def load_runs(runs_dir: Path, config: str, seeds: List[int]) -> Tuple[Dict[Tuple[str, str, int, int], float], List[str]]:
    """Return {(method, split, horizon, seed): pos_rmse_mm} and a list of problems found."""
    values: Dict[Tuple[str, str, int, int], float] = {}
    problems: List[str] = []
    for seed in seeds:
        run = runs_dir / f"{config}_s{seed}"
        files = sorted(run.glob("eval_*.json"))
        if not files:
            problems.append(f"{run.name}: no eval_*.json")
            continue
        for f in files:
            for r in json.loads(f.read_text()):
                if r.get("regime_subset") != "all" or r.get("split") not in SPLITS:
                    continue
                if int(r.get("seed", -1)) != seed:
                    problems.append(f"{f.name}: row seed {r.get('seed')} != {seed}")
                    continue
                values[(r["method"], r["split"], int(r["horizon"]), seed)] = float(r["pos_rmse_mm"])
    return values, problems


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


def render(runs_dir: Path, configs: List[str], seeds: List[int]) -> str:
    out: List[str] = [
        "Metric: `pos_rmse_mm`, regime subset `all`. Per-seed columns are copied unrounded from the eval files. "
        "Mean and std (sample, n-1) are derived here; with n=3 seeds the std is a rough spread, not a "
        "confidence interval.",
    ]
    for config in configs:
        values, problems = load_runs(runs_dir, config, seeds)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    args = ap.parse_args()
    text = render(args.runs_dir, args.configs, args.seeds)
    args.out.write_text(text)
    print(text)
    return 1 if "PROBLEM:" in text else 0


if __name__ == "__main__":
    raise SystemExit(main())
