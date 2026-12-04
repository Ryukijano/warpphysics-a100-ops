"""Render synchronized 4-view 3D comparison MP4 videos from real WarpPhysics rollout tensors.

Views (Section 10 of Phase 2 spec):
  1. Reference XPBD (ground-truth mesh + collider)
  2. Velocity-plus-gravity prediction
  3. Neural residual prediction (D0 / D3 / corrected)
  4. Vertex-level physical error heatmap (mm) with live frame metrics HUD

Uses matplotlib 3D + imageio-ffmpeg (conventional geometric rendering; zero synthetic/AI imagery).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _draw_sphere(ax, center, radius, color="#556677", alpha=0.35):
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 14)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    # Plot in matplotlib (X, Z, Y) so Y is vertical up!
    ax.plot_surface(x, z, y, color=color, alpha=alpha, linewidth=0, shade=True)


def render_four_view_mp4(
    gt_V: np.ndarray,        # (T, 1024, 3)
    vg_V: np.ndarray,        # (T, 1024, 3)
    neural_V: np.ndarray,    # (T, 1024, 3)
    collider: np.ndarray,    # (T, 12)
    collider_type: int,
    out_mp4: Path,
    title: str = "WarpPhysics Comparison",
    neural_label: str = "Neural Residual",
    fps: int = 12,
    H: int = 32,
    W: int = 32,
) -> None:
    T = min(gt_V.shape[0], vg_V.shape[0], neural_V.shape[0])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Consistent world bounding box from GT + neural
    all_pts = np.concatenate([gt_V.reshape(-1, 3), neural_V.reshape(-1, 3)], axis=0)
    xmin, xmax = float(all_pts[:, 0].min()) - 0.12, float(all_pts[:, 0].max()) + 0.12
    ymin, ymax = max(-0.05, float(all_pts[:, 1].min()) - 0.12), float(all_pts[:, 1].max()) + 0.12
    zmin, zmax = float(all_pts[:, 2].min()) - 0.12, float(all_pts[:, 2].max()) + 0.12
    max_span = max(xmax - xmin, ymax - ymin, zmax - zmin, 1.0)
    xm, ym, zm = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
    half = 0.52 * max_span

    errs_all = np.linalg.norm(neural_V[:T] - gt_V[:T], axis=-1) * 1000.0  # (T, 1024) mm
    vmax_err = max(25.0, float(np.percentile(errs_all, 98)))

    frames = []
    cmap = plt.cm.inferno

    for t in range(T):
        fig = plt.figure(figsize=(14, 4.2), dpi=110, facecolor="#0e1117")
        fig.suptitle(
            f"{title}  |  Frame +{t:02d} ({t/60.0:.2f}s)",
            color="white", fontsize=12, fontweight="bold", y=0.97,
        )

        err_n = np.linalg.norm(neural_V[t] - gt_V[t], axis=-1) * 1000.0
        err_vg = np.linalg.norm(vg_V[t] - gt_V[t], axis=-1) * 1000.0
        rmse_n = float(np.sqrt(np.mean(err_n ** 2)))
        rmse_vg = float(np.sqrt(np.mean(err_vg ** 2)))

        c_pos = collider[t, 0:3]
        c_rad = float(collider[t, 6])

        panels = [
            ("1. Reference XPBD (6x8)", gt_V[t], "#4ea8de", None),
            (f"2. Vel+Gravity (RMSE {rmse_vg:.1f} mm)", vg_V[t], "#f4a261", None),
            (f"3. {neural_label} (RMSE {rmse_n:.1f} mm)", neural_V[t], "#2ec4b6", None),
            (f"4. Vertex Error (p95 {np.percentile(err_n,95):.1f} mm)", neural_V[t], None, err_n),
        ]

        for idx, (ptitle, V_pts, solid_col, err_vec) in enumerate(panels, start=1):
            ax = fig.add_subplot(1, 4, idx, projection="3d", facecolor="#0e1117")
            G = V_pts.reshape(H, W, 3)
            # Clip exploded vel+gravity only for visual viewport legibility while displaying exact RMSE
            X = np.clip(G[:, :, 0], xm - half, xm + half)
            Y = np.clip(G[:, :, 1], ym - half, ym + half)
            Z = np.clip(G[:, :, 2], zm - half, zm + half)

            if collider_type == 1 and c_rad > 0.0:
                _draw_sphere(ax, c_pos, c_rad, color="#8d99ae", alpha=0.45)

            if err_vec is not None:
                E_grid = err_vec.reshape(H, W)
                E_face = 0.25 * (E_grid[:-1, :-1] + E_grid[1:, :-1] + E_grid[:-1, 1:] + E_grid[1:, 1:])
                fcolors = cmap(np.clip(E_face / vmax_err, 0.0, 1.0))
                ax.plot_surface(X, Z, Y, facecolors=fcolors, linewidth=0.15, edgecolor="#222222", shade=False)
            else:
                ax.plot_surface(X, Z, Y, color=solid_col, alpha=0.92, linewidth=0.2, edgecolor="#1b263b", shade=True)

            ax.set_xlim(xm - half, xm + half)
            ax.set_ylim(zm - half, zm + half)
            ax.set_zlim(ym - half, ym + half)
            ax.view_init(elev=18, azim=35)
            ax.set_title(ptitle, color="white", fontsize=9.5, pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                pane.set_facecolor("#161b22")
                pane.set_edgecolor("#30363d")

        fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.92])
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(img)
        plt.close(fig)

    imageio.mimsave(str(out_mp4), frames, fps=fps, codec="libx264", quality=8)
    print(f"Saved comparison video: {out_mp4} ({len(frames)} frames, {fps} fps)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", default="artifacts/phase2_dynamics/comparison_rollouts.pt")
    parser.add_argument("--key", default=None)
    parser.add_argument("--method", default="D0_cnn_4step_rec_noise")
    parser.add_argument("--out", default="videos/01_neural_residual_comparison.mp4")
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()

    store = torch.load(args.rollouts, map_location="cpu", weights_only=False)
    key = args.key or next(iter(store.keys()))
    entry = store[key]
    render_four_view_mp4(
        gt_V=entry["gt_V"].numpy(),
        vg_V=entry["vel_gravity_V"].numpy(),
        neural_V=entry[args.method].numpy(),
        collider=entry["collider"].numpy(),
        collider_type=int(entry["collider_type"]),
        out_mp4=Path(args.out),
        title=f"WarpPhysics ({key}, {entry['regime']})",
        neural_label=args.method,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
