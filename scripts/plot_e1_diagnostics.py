"""E1 Post-Run Diagnostic Summary and Publication-Quality Comparison Figures.

Reads canonical results directly from Qualia table configs/tables.json -> representations
(C-05439bbd0b23), prints comprehensive Gate 2 diagnostics (including per-channel latent
variance and OOD sub-regime breakdown), and saves theme-aware SVG figures via
qualia.save_figure for visual inspection and knowledge capture.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import qualia
from qualia import colors


# Consistent semantic palette bound to model meaning across all E1 figures
MODEL_STYLE: Dict[str, Dict[str, object]] = {
    "pca_pod_d64": {"label": "PCA (d=64)", "color": colors.theme_gray, "marker": "o"},
    "pca_pod_d256": {"label": "PCA (d=256)", "color": colors.theme_gray, "marker": "s"},
    "pca_pod_d512": {"label": "PCA (d=512)", "color": colors.theme_brown, "marker": "^"},
    "pca_pod_d1024": {"label": "PCA/POD (d=1024)", "color": colors.theme_purple, "marker": "D"},
    "spatial_ae": {"label": "Spatial AE (d=1024)", "color": colors.theme_orange, "marker": "s"},
    "spatial_vae_kl1e-4": {"label": "Spatial VAE (kl=1e-4)", "color": colors.theme_blue, "marker": "o"},
    "spatial_vae_kl1e-3": {"label": "Spatial VAE (kl=1e-3)", "color": colors.theme_green, "marker": "^"},
    "spatial_vae_kl1e-5": {"label": "Spatial VAE (kl=1e-5)", "color": colors.theme_cyan, "marker": "v"},
    "spatial_vae_c24_kl1e-4": {"label": "Spatial VAE (24ch, kl=1e-4)", "color": colors.theme_red, "marker": "P"},
}


def _label(name: str) -> str:
    return str(MODEL_STYLE.get(name, {}).get("label", name))


def _color(name: str) -> str:
    return str(MODEL_STYLE.get(name, {}).get("color", colors.theme_red))


def plot_regime_and_spectral(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: Position RMSE across ID/OOD contact vs non-contact + frequency decomposition."""
    # Matched-capacity models (d >= 1024) in consistent order
    preferred_order = [
        "pca_pod_d1024",
        "spatial_ae",
        "spatial_vae_kl1e-5",
        "spatial_vae_kl1e-4",
        "spatial_vae_kl1e-3",
        "spatial_vae_c24_kl1e-4",
    ]
    matched = [m for m in preferred_order if m in set(df["model_name"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)

    # Panel A: Grouped bar chart of Pos RMSE (mm) across ID/OOD x Non-Contact/Contact
    groups = [
        ("test_id", "non_contact", "ID\nNon-Contact"),
        ("test_id", "contact", "ID\nContact"),
        ("test_ood", "non_contact", "OOD\nNon-Contact"),
        ("test_ood", "contact", "OOD\nContact"),
    ]
    x = np.arange(len(groups))
    n_m = len(matched)
    width = min(0.75 / max(1, n_m), 0.22)
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (width * 1.08)

    max_val_a = 0.0
    for idx, m in enumerate(matched):
        vals = []
        for sp, reg, _ in groups:
            sub = df[(df["model_name"] == m) & (df["split"] == sp) & (df["regime_subset"] == reg)]
            v = float(sub["pos_rmse_mm"].iloc[0]) if len(sub) else np.nan
            vals.append(v)
        max_val_a = max(max_val_a, float(np.nanmax(vals)))
        bars = ax1.bar(
            x + offsets[idx],
            vals,
            width=width,
            color=_color(m),
            label=_label(m),
            edgecolor="none",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[2] for g in groups], fontsize=9)
    ax1.set_ylabel("Vertex Position RMSE (mm)", fontsize=10)
    ax1.set_title("A. Reconstruction Error by Regime (Matched Capacity)", fontsize=10.5, pad=8)
    ax1.set_ylim(0.0, max_val_a * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Spectral Decomposition (Low-Freq vs High-Freq RMSE on test_id all) across ALL models
    all_order = [
        "pca_pod_d64",
        "pca_pod_d256",
        "pca_pod_d512",
        "pca_pod_d1024",
        "spatial_ae",
        "spatial_vae_kl1e-5",
        "spatial_vae_kl1e-4",
        "spatial_vae_kl1e-3",
        "spatial_vae_c24_kl1e-4",
    ]
    present_all = [m for m in all_order if m in set(df["model_name"])]
    sub_b = df[(df["split"] == "test_id") & (df["regime_subset"] == "all")].set_index("model_name")

    y = np.arange(len(present_all))
    low_vals = [float(sub_b.loc[m, "low_freq_rmse_mm"]) for m in present_all]
    hi_vals = [float(sub_b.loc[m, "high_freq_rmse_mm"]) for m in present_all]
    max_val_b = max(max(low_vals), max(hi_vals))

    bar_h = 0.34
    ax2.barh(y - bar_h / 2.0 - 0.02, low_vals, height=bar_h, color=colors.theme_blue, label="Low-freq RMSE")
    ax2.barh(y + bar_h / 2.0 + 0.02, hi_vals, height=bar_h, color=colors.theme_red, label="High-freq RMSE")

    for yi, lv, hv in zip(y, low_vals, hi_vals):
        ax2.text(lv + max_val_b * 0.015, yi - bar_h / 2.0 - 0.02, f"{lv:.2f}", va="center", ha="left", fontsize=7.5)
        ax2.text(hv + max_val_b * 0.015, yi + bar_h / 2.0 + 0.02, f"{hv:.2f}", va="center", ha="left", fontsize=7.5)

    ax2.set_yticks(y)
    ax2.set_yticklabels([_label(m) for m in present_all], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("2D-FFT Spatial Frequency RMSE on test_id (mm)", fontsize=10)
    ax2.set_title("B. Low- vs High-Frequency Detail Retention (test_id)", fontsize=10.5, pad=8)
    ax2.set_xlim(0.0, max_val_b * 1.22)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Shared figure-level legend for Panel A at top
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=min(2, len(matched)),
        frameon=False,
        fontsize=8.5,
    )

    qualia.style(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qualia.save_figure(fig, str(out_path))
    # Also write a PNG preview for visual verification if needed
    fig.savefig(str(out_path.with_suffix(".png")), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_physical_fidelity(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: Edge strain error, surface normal error, and collider penetration (test_id & test_ood)."""
    preferred_order = [
        "pca_pod_d1024",
        "spatial_ae",
        "spatial_vae_kl1e-5",
        "spatial_vae_kl1e-4",
        "spatial_vae_kl1e-3",
        "spatial_vae_c24_kl1e-4",
    ]
    matched = [m for m in preferred_order if m in set(df["model_name"])]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), constrained_layout=True)

    panels = [
        ("edge_strain_err", "Mean Edge Strain Error", "A. Edge Strain Error", "contact", 100.0, "%"),
        ("normal_err_deg", "Mean Normal Error (deg)", "B. Surface Normal Error", "contact", 1.0, "deg"),
        ("penetration_rate_pct", "Collider Penetration Rate (%)", "C. Contact Penetration Rate", "contact", 1.0, "%"),
    ]
    splits = [("test_id", "ID Contact"), ("test_ood", "OOD Contact")]
    x = np.arange(len(splits))
    n_m = len(matched)
    width = min(0.75 / max(1, n_m), 0.22)
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (width * 1.1)

    for ax, (col, ylabel, title, reg, scale, unit) in zip(axes, panels):
        max_v = 0.0
        for idx, m in enumerate(matched):
            vals = []
            for sp, _ in splits:
                sub = df[(df["model_name"] == m) & (df["split"] == sp) & (df["regime_subset"] == reg)]
                v = float(sub[col].iloc[0]) * scale if len(sub) else np.nan
                vals.append(v)
            max_v = max(max_v, float(np.nanmax(vals)))
            bars = ax.bar(
                x + offsets[idx],
                vals,
                width=width,
                color=_color(m),
                label=_label(m),
                edgecolor="none",
            )
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    fmt = f"{v:.2f}" if max_v < 10 else f"{v:.1f}"
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + max(max_v * 0.02, 0.02),
                        fmt,
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([s[1] for s in splits], fontsize=9)
        ax.set_ylabel(ylabel + (f" ({unit})" if unit not in ylabel else ""), fontsize=9.5)
        ax.set_title(title, fontsize=10, pad=8)
        ax.set_ylim(0.0, max(max_v * 1.22, 0.1))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=len(matched),
        frameon=False,
        fontsize=8.8,
    )

    qualia.style(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qualia.save_figure(fig, str(out_path))
    fig.savefig(str(out_path.with_suffix(".png")), dpi=180, bbox_inches="tight")
    plt.close(fig)


def inspect_latent_diagnostics(artifacts_dir: Path) -> None:
    """Inspect per-channel posterior mean variance and saturation on cached latents."""
    print("\n=== Cached Latent Posterior Variance Diagnostics ===")
    for p in sorted(artifacts_dir.glob("latents_*_test_id.pt")):
        z = torch.load(p, map_location="cpu", weights_only=True).float()  # (K, T, C, 8, 8)
        z_flat = z.reshape(-1, z.shape[2], z.shape[3], z.shape[4])
        var_scalar = z_flat.var(dim=0)  # (C, 8, 8)
        ch_var = var_scalar.mean(dim=(1, 2))  # (C,)
        act_scalars = int((var_scalar > 1e-2).sum().item())
        act_ch = int((ch_var > 1e-2).sum().item())
        print(
            f"  {p.name:40s} shape={tuple(z.shape)} | active_scalars={act_scalars}/{var_scalar.numel()} | "
            f"active_ch={act_ch}/{ch_var.numel()} | ch_var min={ch_var.min():.4f} med={ch_var.median():.4f} max={ch_var.max():.4f}"
        )


async def main_async() -> None:
    cfg = json.loads(Path("configs/tables.json").read_text())
    rep_tid = cfg["representations"]["table_id"]
    snap = await qualia.table(table_id=rep_tid).read()
    rows = snap["rows"]
    print(f"Loaded {len(rows)} rows from canonical Qualia table {rep_tid}")
    if not rows:
        print("No rows found yet!")
        return

    df = pd.DataFrame(rows)
    # Print compact comparison table for test_id and test_ood
    cols = [
        "model_name", "split", "regime_subset", "pos_rmse_mm", "p95_pos_err_mm",
        "max_pos_err_mm", "vel_rmse_mms", "edge_strain_err", "normal_err_deg",
        "bc_viol_mm", "penetration_rate_pct", "max_penetration_mm",
        "low_freq_rmse_mm", "high_freq_rmse_mm", "kl_div", "active_units",
        "encode_ms_p50", "decode_ms_p50", "peak_vram_mb", "gpu_hours", "notes"
    ]
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    for sp in ("val", "test_id", "test_ood"):
        print(f"\n--- Split: {sp} ---")
        sub = df[df["split"] == sp][cols].sort_values(["regime_subset", "pos_rmse_mm"])
        print(sub.to_string(index=False))

    plot_regime_and_spectral(df, Path("figures/e1-representation-regime-rmse.svg"))
    plot_physical_fidelity(df, Path("figures/e1-physical-fidelity-diagnostics.svg"))
    print("\nSaved figures/e1-representation-regime-rmse.svg and figures/e1-physical-fidelity-diagnostics.svg")

    inspect_latent_diagnostics(Path("artifacts/e1"))


if __name__ == "__main__":
    asyncio.run(main_async())
