"""Summarise the physics_check.json files of HANDOFF item 4 into markdown tables (stdlib only).

  python isambard/summarise_physics_check.py <physics_check root> [selected_vs_final.json] > table.md

With selected_vs_final.json (isambard/compare_selected_final.py) the Q5 table says whether the selected and
last-epoch state dicts are identical; without it, only whether their pooled RMSEs are equal.

Design: isambard/DESIGN_2026-12-15_physics_check.md. Values are medians over windows of the per-window
one-frame defect (mm), as stored in the JSON; "mean of seeds" is the arithmetic mean of the three per-seed
medians. Numbers are printed in full (repr), never rounded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CONFIGS = [
    ("C0 D3-768 v2 bs1024", "d3_768_v2_rerun_gh200_full_gc_s{}", "D3"),
    ("C1 D3-768 v2 bs256", "d3_768_v2_bd_C1_s{}", "D3"),
    ("D3-768 v1", "d3_768_v1_rerun_gh200_full_s{}", "D3"),
    ("D0-192 v1 (control)", "d0_192_v1_rerun_gh200_full_s{}", "D0"),
]
SEEDS = (42, 43, 44)
STAGES = {
    "D0": ("D0_cnn_1step_tf", "D0_cnn_2step_rec", "D0_cnn_4step_rec_noise"),
    "D3": ("D3_ded_resid_tf_1step", "D3_ded_resid_tf_2step_rec", "D3_ded_resid_tf_4step_rec_noise"),
}
SHORT = {0: "1-step", 1: "2-step", 2: "4-step"}
SPLITS = ("test_id", "test_ood")
BUCKETS = ("all", "non_contact", "contact", "contact_onset", "contact_separation", "contact_transition")


def load(root: Path):
    out = {}
    for name, pat, arch in CONFIGS:
        for s in SEEDS:
            p = root / pat.format(s) / "physics_check.json"
            out[(name, s)] = json.loads(p.read_text())
    return out


def med(d, split, kind, method, h, bucket="all", series="pos_mm"):
    try:
        return d["splits"][split]["by_horizon"][kind][method][str(h)][bucket][series]["median"]
    except KeyError:
        return None


def nwin(d, split, method, h, bucket):
    try:
        return d["splits"][split]["by_horizon"]["op"][method][str(h)][bucket]["pos_mm"]["n"]
    except KeyError:
        return 0


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if len(xs) == 3 else None


def fmt(x):
    return "n/a" if x is None else repr(float(x))


def main() -> None:
    root = Path(sys.argv[1])
    R = load(root)
    w = print

    w("## Gates (test_id, distinct transitions)\n")
    w("| run | median floor (mm) | gate | M2 median, true (m/s^2) | M2 median, vel+gravity one step (m/s^2) | gate |")
    w("|---|---|---|---|---|---|")
    for (name, s), d in R.items():
        g = d["gates"]
        w(f"| {d['run']} | {fmt(g['m1_floor']['median_floor_pos_mm_test_id'])} | {'pass' if g['m1_floor']['pass'] else 'FAIL'} "
          f"| {fmt(g['m2']['median_true_m2_ms2_test_id'])} | {fmt(g['m2']['median_vel_gravity_one_step_m2_ms2_test_id'])} "
          f"| {'pass' if g['m2']['pass'] else 'FAIL'} |")

    w("\n## Reproduction of the stored evals (selected weights, h=32, all windows, pooled position RMSE mm)\n")
    w("| run | split | stage | this script | eval JSON |")
    w("|---|---|---|---|---|")
    for (name, s), d in R.items():
        arch = d["launch"]["arch"]
        for sp in SPLITS:
            for i, tag in enumerate(STAGES[arch]):
                sn = d["splits"][sp]["sanity"][f"{tag}|selected"]
                w(f"| {d['run']} | {sp} | {SHORT[i]} | {fmt(sn['onpolicy_pos_rmse_mm']['32'])} "
                  f"| {fmt((sn['eval_json_pos_rmse_mm'] or {}).get('32'))} |")

    for sp in SPLITS:
        w(f"\n## Q1/Q2 {sp}: median one-frame defect (mm), selected weights, mean of the three seed medians\n")
        w("| config | stage | TF h=2 | OP h=2 | TF h=8 | OP h=8 | TF h=32 | OP h=32 |")
        w("|---|---|---|---|---|---|---|---|")
        for name, pat, arch in CONFIGS:
            for i, tag in enumerate(STAGES[arch]):
                m = f"{tag}|selected"
                cells = []
                for h in (2, 8, 32):
                    for kind in ("tf", "op"):
                        cells.append(fmt(mean([med(R[(name, s)], sp, kind, m, h) for s in SEEDS])))
                w(f"| {name} | {SHORT[i]} | " + " | ".join(cells) + " |")
        vg = [med(R[(CONFIGS[0][0], s)], sp, k, "vel_gravity", h) for s in SEEDS for k, h in (("tf", 32), ("op", 32))]
        w(f"\nvel+gravity reference (C0 seed 42 file): TF h=32 {fmt(vg[0])}, OP h=32 {fmt(vg[1])}.")

        w(f"\n### Per seed, {sp}: on-policy median defect at h=32 (mm), selected weights\n")
        w("| config | seed | 1-step | 2-step | 4-step | falls 1>2>4 |")
        w("|---|---|---|---|---|---|")
        for name, pat, arch in CONFIGS:
            for s in SEEDS:
                v = [med(R[(name, s)], sp, "op", f"{t}|selected", 32) for t in STAGES[arch]]
                mono = "yes" if v[0] > v[1] > v[2] else ("1>4 only" if v[0] > v[2] else "no")
                w(f"| {name} | {s} | {fmt(v[0])} | {fmt(v[1])} | {fmt(v[2])} | {mono} |")

        w(f"\n### Per seed, {sp}: teacher-forced median defect at h=32 (mm), selected weights\n")
        w("| config | seed | 1-step | 2-step | 4-step |")
        w("|---|---|---|---|---|")
        for name, pat, arch in CONFIGS:
            for s in SEEDS:
                v = [med(R[(name, s)], sp, "tf", f"{t}|selected", 32) for t in STAGES[arch]]
                w(f"| {name} | {s} | {fmt(v[0])} | {fmt(v[1])} | {fmt(v[2])} |")

    for sp in SPLITS:
        w(f"\n## Q4 {sp}: on-policy median defect at h=32 by bucket (mm), selected weights, mean of seed medians\n")
        w("| config | stage | " + " | ".join(BUCKETS) + " |")
        w("|---|---|" + "---|" * len(BUCKETS))
        for name, pat, arch in CONFIGS:
            for i in (0, 2):
                m = f"{STAGES[arch][i]}|selected"
                cells = [fmt(mean([med(R[(name, s)], sp, "op", m, 32, b) for s in SEEDS])) for b in BUCKETS]
                w(f"| {name} | {SHORT[i]} | " + " | ".join(cells) + " |")
        n = [nwin(R[(CONFIGS[0][0], 42)], sp, f"{STAGES['D3'][0]}|selected", 32, b) for b in BUCKETS]
        w("\nwindows per bucket at h=32: " + ", ".join(f"{b} {c}" for b, c in zip(BUCKETS, n)))

    w("\n## Q5: selected against last-epoch weights (test_id, on-policy median defect at h=32, mm)\n")
    weights = {}
    if len(sys.argv) > 2:
        cmp_ = json.loads(Path(sys.argv[2]).read_text())
        weights = {(p["run"], p["tag"]): p["identical"] for p in cmp_["pairs"]}
    w("| run | stage | best_epoch | selected | final | pooled RMSE equal (all h, both splits) | weights |")
    w("|---|---|---|---|---|---|---|")
    for (name, s), d in R.items():
        arch = d["launch"]["arch"]
        for i, tag in enumerate(STAGES[arch]):
            a = d["splits"]["test_id"]["sanity"][f"{tag}|selected"]["onpolicy_pos_rmse_mm"]
            b = d["splits"]["test_id"]["sanity"][f"{tag}|final"]["onpolicy_pos_rmse_mm"]
            c = d["splits"]["test_ood"]["sanity"][f"{tag}|selected"]["onpolicy_pos_rmse_mm"]
            e = d["splits"]["test_ood"]["sanity"][f"{tag}|final"]["onpolicy_pos_rmse_mm"]
            same = "yes" if (a == b and c == e) else "no"
            wt = weights.get((d["run"], tag))
            wt = "not compared" if wt is None else ("identical" if wt else "different")
            w(f"| {d['run']} | {SHORT[i]} | {d['checkpoints'][f'{tag}|selected']['best_epoch']} "
              f"| {fmt(med(d, 'test_id', 'op', f'{tag}|selected', 32))} | {fmt(med(d, 'test_id', 'op', f'{tag}|final', 32))} "
              f"| {same} | {wt} |")


if __name__ == "__main__":
    main()
