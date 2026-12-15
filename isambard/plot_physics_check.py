"""Charts for the HANDOFF item 4 physics check, from the 12 physics_check.json files.

  python isambard/plot_physics_check.py <physics_check root> <out dir>

Writes, for test_id and test_ood:
  pc_defect_vs_h_<split>.png   median one-frame defect against horizon, on-policy (solid) and teacher-forced (dashed)
  pc_h32_by_stage_<split>.png  on-policy median defect at h=32 per stage, one line per seed
  pc_buckets_<split>.png       on-policy median defect at h=32 by contact bucket, 1-step against 4-step
Values are the medians stored in the JSON; lines over seeds are the mean of the three seed medians.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CONFIGS = [
    ("C0: D3-768 v2, batch 1024", "d3_768_v2_rerun_gh200_full_gc_s{}", "D3", "#1f77b4"),
    ("C1: D3-768 v2, batch 256", "d3_768_v2_bd_C1_s{}", "D3", "#2ca02c"),
    ("D3-768 v1", "d3_768_v1_rerun_gh200_full_s{}", "D3", "#d62728"),
    ("D0-192 v1 (control)", "d0_192_v1_rerun_gh200_full_s{}", "D0", "#7f7f7f"),
]
SEEDS = (42, 43, 44)
STAGES = {
    "D0": ("D0_cnn_1step_tf", "D0_cnn_2step_rec", "D0_cnn_4step_rec_noise"),
    "D3": ("D3_ded_resid_tf_1step", "D3_ded_resid_tf_2step_rec", "D3_ded_resid_tf_4step_rec_noise"),
}
STAGE_NAMES = ("1-step", "2-step", "4-step")
STAGE_COLORS = ("#9ecae1", "#4292c6", "#08306b")
BUCKETS = ("non_contact", "contact", "contact_onset", "contact_separation", "contact_transition")
HS = list(range(1, 33))


def save(fig, path: Path) -> None:
    """Write the figure atomically (temporary file, then rename)."""
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}{path.suffix}")
    fig.savefig(tmp)
    os.replace(tmp, path)
    plt.close(fig)


def med(d, split, kind, method, h, bucket="all"):
    return d["splits"][split]["by_horizon"][kind][method][str(h)][bucket]["pos_mm"]["median"]


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    R = {(n, s): json.loads((root / p.format(s) / "physics_check.json").read_text()) for n, p, _, _ in CONFIGS for s in SEEDS}

    for split in ("test_id", "test_ood"):
        # 1. Defect against horizon.
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True, dpi=110)
        for ax, (name, pat, arch, _) in zip(axes.ravel(), CONFIGS):
            for i, tag in enumerate(STAGES[arch]):
                m = f"{tag}|selected"
                for kind, ls in (("op", "-"), ("tf", "--")):
                    y = [np.mean([med(R[(name, s)], split, kind, m, h) for s in SEEDS]) for h in HS]
                    ax.plot(HS, y, ls=ls, color=STAGE_COLORS[i], lw=2,
                            label=f"{STAGE_NAMES[i]} {'on-policy' if kind == 'op' else 'teacher-forced'}")
            vg = [np.mean([med(R[(name, s)], split, "tf", "vel_gravity", h) for s in SEEDS]) for h in HS]
            ax.plot(HS, vg, ls=":", color="#ff7f0e", lw=1.5, label="vel+gravity, one step from truth")
            ax.set_yscale("log"); ax.set_title(name, fontsize=10); ax.grid(alpha=0.3, which="both")
        for ax in axes[1]:
            ax.set_xlabel("rollout step h (60 Hz)")
        for ax in axes[:, 0]:
            ax.set_ylabel("one-frame solver defect, median (mm)")
        floor = R[(CONFIGS[0][0], 42)]["splits"][split]["distinct_transitions"]["true"]["pos_mm"]["median"]
        axes[0, 0].legend(fontsize=7, loc="upper left")
        fig.suptitle(f"{split}: model step vs XPBD solver step from the same state (mean of 3 seed medians)\n"
                     f"solid: from the model's own rollout state; dashed: from the true state. "
                     f"Solver floor median {floor:.2g} mm (off the axis)", fontsize=10)
        fig.tight_layout(); save(fig, out / f"pc_defect_vs_h_{split}.png")

        # 2. h=32 by stage, one line per seed.
        fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=110)
        for j, (name, pat, arch, col) in enumerate(CONFIGS):
            x = np.arange(3) + (j - 1.5) * 0.06
            for s in SEEDS:
                y = [med(R[(name, s)], split, "op", f"{t}|selected", 32) for t in STAGES[arch]]
                ax.plot(x, y, "-o", color=col, lw=1, ms=4, alpha=0.55)
            ym = [np.mean([med(R[(name, s)], split, "op", f"{t}|selected", 32) for s in SEEDS]) for t in STAGES[arch]]
            ax.plot(x, ym, "-", color=col, lw=3, label=name)
        ax.set_xticks(range(3)); ax.set_xticklabels(STAGE_NAMES)
        ax.set_ylabel("on-policy defect at h=32, median (mm)")
        ax.set_title(f"{split}: what recursive training does to the model's own steps\n"
                     "thin: each seed; thick: mean of seeds", fontsize=10)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); save(fig, out / f"pc_h32_by_stage_{split}.png")

        # 3. Buckets at h=32.
        fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), sharey=True, dpi=110)
        n_win = [R[(CONFIGS[0][0], 42)]["splits"][split]["by_horizon"]["op"][f"{STAGES['D3'][0]}|selected"]["32"][b]["pos_mm"]["n"]
                 for b in BUCKETS]
        for ax, (name, pat, arch, col) in zip(axes, CONFIGS):
            x = np.arange(len(BUCKETS))
            for i, off in ((0, -0.2), (2, 0.2)):
                y = [np.mean([med(R[(name, s)], split, "op", f"{STAGES[arch][i]}|selected", 32, b) for s in SEEDS])
                     for b in BUCKETS]
                ax.bar(x + off, y, 0.4, color=STAGE_COLORS[i], label=STAGE_NAMES[i])
            ax.set_xticks(x); ax.set_xticklabels([f"{b.replace('contact_', '').replace('_', '-')}\n(n={n})"
                                                  for b, n in zip(BUCKETS, n_win)], fontsize=7)
            ax.set_title(name, fontsize=9); ax.grid(alpha=0.3, axis="y")
        axes[0].set_ylabel("on-policy defect at h=32, median (mm)"); axes[0].legend(fontsize=8)
        fig.suptitle(f"{split}: where the model's own steps go wrong (mean of 3 seed medians; n = windows)", fontsize=10)
        fig.tight_layout(); save(fig, out / f"pc_buckets_{split}.png")
    print("wrote", sorted(p.name for p in out.glob("pc_*.png")))


if __name__ == "__main__":
    main()
