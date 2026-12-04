"""Phase 2 Dynamics Diagnostic Figures (Horizon Scaling, Contact Regimes & Matched-Hardware Pareto).

Reads measured results directly from artifacts/phase2_dynamics/phase2_dynamics_details.json
and artifacts/phase2_dynamics/matched_hardware_timings.json, applies Qualia theme-aware styling,
and saves vector SVG figures via qualia.save_figure for visual inspection and knowledge capture.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qualia
from qualia import colors


METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "vel_gravity_extrap": {"label": "Vel+Gravity (num)", "color": colors.theme_gray, "ls": "--", "marker": "x"},
    "coarse_xpbd_1x2": {"label": "Coarse XPBD 1x2", "color": colors.theme_brown, "ls": ":", "marker": "v"},
    "coarse_xpbd_2x4": {"label": "Coarse XPBD 2x4", "color": colors.theme_purple, "ls": "-.", "marker": "D"},
    "D1_direct_abs_tf": {"label": "D1 Direct Abs TF", "color": colors.theme_red, "ls": "--", "marker": "^"},
    "D2_abs_resid_tf": {"label": "D2 Abs Resid TF", "color": colors.theme_orange, "ls": "--", "marker": "s"},
    "D0_cnn_1step_tf": {"label": "D0 Resid CNN (1-step)", "color": colors.theme_cyan, "ls": ":", "marker": "o"},
    "D0_cnn_2step_rec": {"label": "D0 Resid CNN (2-step rec)", "color": colors.theme_blue, "ls": "-.", "marker": "o"},
    "D0_cnn_4step_rec_noise": {"label": "D0 Resid CNN (4-step rec+noise)", "color": colors.theme_blue, "ls": "-", "marker": "o"},
    "D3_ded_resid_tf_1step": {"label": "D3 Resid VAE TF (1-step)", "color": colors.theme_green, "ls": ":", "marker": "P"},
    "D3_ded_resid_tf_2step_rec": {"label": "D3 Resid VAE TF (2-step rec)", "color": colors.theme_green, "ls": "-.", "marker": "P"},
    "D3_ded_resid_tf_4step_rec_noise": {"label": "D3 Resid VAE TF (4-step rec+noise)", "color": colors.theme_green, "ls": "-", "marker": "P"},
}


def _m_style(name: str) -> Dict[str, Any]:
    return METHOD_STYLE.get(name, {"label": name, "color": colors.theme_pink, "ls": "-", "marker": "o"})


def plot_horizon_rollouts(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: Strictly causal rollout Position RMSE vs horizon (1..32) on Test-ID and Test-OOD."""
    order = [
        "vel_gravity_extrap",
        "coarse_xpbd_2x4",
        "D1_direct_abs_tf",
        "D2_abs_resid_tf",
        "D0_cnn_1step_tf",
        "D0_cnn_4step_rec_noise",
        "D3_ded_resid_tf_1step",
        "D3_ded_resid_tf_4step_rec_noise",
    ]
    present = [m for m in order if m in set(df["method"])]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, constrained_layout=True)
    panels = [("test_id", "A. Test-ID (38 trajectories, 190 windows)"), ("test_ood", "B. Test-OOD (48 trajectories, 240 windows)")]

    for ax, (sp, title) in zip(axes, panels):
        sub_sp = df[(df["split"] == sp) & (df["regime_subset"] == "all")]
        for m in present:
            sub = sub_sp[sub_sp["method"] == m].sort_values("horizon")
            if sub.empty:
                continue
            st = _m_style(m)
            lw = 2.3 if ("4step" in m or m == "coarse_xpbd_2x4") else 1.6
            ax.plot(
                sub["horizon"],
                sub["pos_rmse_mm"],
                label=st["label"],
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                linewidth=lw,
                markersize=5.5,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
        ax.set_xlabel("Rollout Horizon (frames at 60 FPS)", fontsize=10)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Pooled Vertex Position RMSE (mm, log scale)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8.8)
    fig.suptitle("Causal Autoregressive Rollout Error Across Horizons (D0–D3 vs Numerical Baselines)", fontsize=11.5)
    qualia.style(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qualia.save_figure(fig, str(out_path))
    fig.savefig(str(out_path.with_suffix(".png")), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} and PNG preview")


def plot_regimes_and_pareto(df: pd.DataFrame, timings: Dict[str, Any], out_path: Path) -> None:
    """Figure 2: Regime error breakdown at h=16 + matched-hardware latency vs error Pareto at h=16."""
    key_methods = [
        "coarse_xpbd_2x4",
        "D1_direct_abs_tf",
        "D2_abs_resid_tf",
        "D0_cnn_1step_tf",
        "D0_cnn_4step_rec_noise",
        "D3_ded_resid_tf_1step",
        "D3_ded_resid_tf_4step_rec_noise",
    ]
    present = [m for m in key_methods if m in set(df["method"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), constrained_layout=True)

    # Panel A: Test-ID & Test-OOD contact regime breakdown at h=16
    reg_groups = [
        ("test_id", "non_contact", "ID\nNon-Contact"),
        ("test_id", "contact", "ID\nContact"),
        ("test_id", "contact_onset", "ID\nOnset"),
        ("test_ood", "contact", "OOD\nContact"),
        ("test_ood", "contact_onset", "OOD\nOnset"),
        ("test_ood", "contact_separation", "OOD\nSeparation"),
    ]
    x = np.arange(len(reg_groups))
    n_m = len(present)
    width = min(0.8 / max(1, n_m), 0.14)
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (width * 1.06)

    max_y = 0.0
    for i, m in enumerate(present):
        vals = []
        for sp, reg, _ in reg_groups:
            sub = df[(df["method"] == m) & (df["split"] == sp) & (df["regime_subset"] == reg) & (df["horizon"] == 16)]
            vals.append(float(sub["pos_rmse_mm"].iloc[0]) if len(sub) else np.nan)
        if np.isfinite(vals).any():
            max_y = max(max_y, float(np.nanmax(vals)))
        st = _m_style(m)
        ax1.bar(x + offsets[i], vals, width=width, color=st["color"], label=st["label"], alpha=0.9)

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[2] for g in reg_groups], fontsize=8.8)
    ax1.set_ylabel("Position RMSE at h=16 (mm)", fontsize=10)
    ax1.set_title("A. 16-Frame Error Across Contact & Transition Regimes", fontsize=10.5, pad=8)
    ax1.set_ylim(0.0, max_y * 1.15 if max_y > 0 else 100.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Matched-hardware end-to-end latency vs h=16 Test-ID RMSE (GPU solid, CPU hollow)
    sub16 = df[(df["split"] == "test_id") & (df["regime_subset"] == "all") & (df["horizon"] == 16)]
    pareto_methods = [
        "vel_gravity_extrap",
        "coarse_xpbd_1x2",
        "coarse_xpbd_2x4",
        "D1_direct_abs_tf",
        "D2_abs_resid_tf",
        "D0_cnn_1step_tf",
        "D0_cnn_4step_rec_noise",
        "D3_ded_resid_tf_1step",
        "D3_ded_resid_tf_4step_rec_noise",
    ]
    for m in pareto_methods:
        row = sub16[sub16["method"] == m]
        if row.empty:
            continue
        rmse = float(row["pos_rmse_mm"].iloc[0])
        g_ms = float(row["gpu_latency_ms_p50"].iloc[0])
        c_ms = float(row["cpu_latency_ms_p50"].iloc[0])
        st = _m_style(m)
        if g_ms > 0:
            ax2.scatter([g_ms], [rmse], color=st["color"], marker="o", s=70, zorder=4)
        if c_ms > 0:
            ax2.scatter([c_ms], [rmse], facecolors="none", edgecolors=st["color"], marker="s", s=70, linewidths=1.6, zorder=4)
        # Connect matched GPU <-> CPU pair
        if g_ms > 0 and c_ms > 0:
            ax2.plot([g_ms, c_ms], [rmse, rmse], color=st["color"], linestyle=":", alpha=0.45, linewidth=1.0)

    # Reference vertical lines for auth_xpbd_6x8 on CPU (C99) and L4 GPU
    if "numerical_cpu" in timings and "auth_xpbd_6x8" in timings["numerical_cpu"]:
        auth_cpu = timings["numerical_cpu"]["auth_xpbd_6x8"]["p50_ms"]
        ax2.axvline(auth_cpu, color=colors.theme_gray, linestyle="--", linewidth=1.2, alpha=0.8)
        ax2.text(auth_cpu * 1.05, 1.3, f"Auth XPBD 6x8\nCPU {auth_cpu:.1f}ms", fontsize=8, color=colors.theme_gray)
    if "numerical_gpu" in timings and "auth_xpbd_6x8" in timings["numerical_gpu"]:
        auth_gpu = timings["numerical_gpu"]["auth_xpbd_6x8"]["p50_ms"]
        ax2.axvline(auth_gpu, color=colors.theme_gray, linestyle=":", linewidth=1.2, alpha=0.8)
        ax2.text(auth_gpu * 0.68, 1.3, f"Auth XPBD 6x8\nGPU {auth_gpu:.0f}ms", fontsize=8, color=colors.theme_gray)

    ax2.scatter([], [], color="black", marker="o", s=55, label="L4 GPU (filled circle)")
    ax2.scatter([], [], facecolors="none", edgecolors="black", marker="s", s=55, linewidths=1.5, label="CPU (hollow square)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("End-to-End Step Latency p50 (ms/frame, log scale)", fontsize=10)
    ax2.set_ylabel("Test-ID Position RMSE at h=16 (mm, log scale)", fontsize=10)
    ax2.set_title("B. Matched-Hardware Error vs Latency (GPU & CPU)", fontsize=10.5, pad=8)
    ax2.grid(True, which="major", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8.6)
    fig.suptitle("Phase 2 Contact Transition Performance and Hardware-Matched Compute Trade-Off", fontsize=11.5)
    qualia.style(fig)
    qualia.save_figure(fig, str(out_path))
    fig.savefig(str(out_path.with_suffix(".png")), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} and PNG preview")


def main() -> None:
    out_dir = Path("artifacts/phase2_dynamics")
    df = pd.DataFrame(json.loads((out_dir / "phase2_dynamics_details.json").read_text()))
    timings = json.loads((out_dir / "matched_hardware_timings.json").read_text())
    plot_horizon_rollouts(df, Path("figures/phase2_horizon_rollout_comparison.svg"))
    plot_regimes_and_pareto(df, timings, Path("figures/phase2_regime_and_pareto.svg"))


if __name__ == "__main__":
    main()
