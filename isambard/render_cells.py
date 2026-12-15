"""Render the batch-vs-data cells side by side on one saved test window: reference XPBD, then the 4-step
recursive D3 model of each cell, coloured by per-vertex error on one shared scale.

Inputs are comparison_rollouts.pt files of the C0-C3 runs (same seed). Every run stores the same 8 test
windows; the script checks that all files hold the same reference window and simulation conditions.
Files are loaded with weights_only=True. Also writes <out>_rmse.png: per-step position RMSE for that one
window (an illustration, not a benchmark: one window of 190 test_id / 240 test_ood).

Usage: python isambard/render_cells.py <window_key> <out.gif> <label> <name>=<rollouts.pt> [<name>=<rollouts.pt> ...]
Example:
  python isambard/render_cells.py test_id_traj25_t40 isambard/figures/bd_cells_s42_test_id_moving_sphere.gif \
    "D3-768 (v2), seed 42" "C0 2000/bs1024=runs/d3_768_v2_rerun_gh200_full_gc_s42/comparison_rollouts.pt" \
    "C1 2000/bs256=runs/d3_768_v2_bd_C1_s42/comparison_rollouts.pt" ...
"""
import sys
from pathlib import Path

from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

key, out, label = sys.argv[1:4]
cells = [a.split("=", 1) for a in sys.argv[4:]]
assert cells and all(len(c) == 2 for c in cells), "each cell is <name>=<rollouts.pt>"
M4 = "D3_ded_resid_tf_4step_rec_noise"
wins = [(name, torch.load(p, map_location="cpu", weights_only=True)[key]) for name, p in cells]
ref = wins[0][1]
for name, w in wins[1:]:
    for field in ("gt_V", "collider"):
        assert torch.equal(ref[field], w[field]), f"{name} saved a different {field} for {key}"
    for field in ("collider_type", "regime", "split", "traj_idx", "t0"):
        assert ref[field] == w[field], f"{name} saved a different {field} for {key}"

gt = ref["gt_V"].numpy(); vg = ref["vel_gravity_V"].numpy(); col = ref["collider"].numpy()
preds = [(name, w[M4].numpy()) for name, w in wins]
regime = ref["regime"]; T = gt.shape[0]; H = W = 32

pts = gt.reshape(-1, 3)  # frame on the reference cloth; diverged predictions are clipped to this box
lo, hi = pts.min(0) - 0.05, pts.max(0) + 0.05
c = 0.5 * (lo + hi); half = 0.55 * max(float((hi - lo).max()), 0.4)
err_all = np.concatenate([np.linalg.norm(p - gt, axis=-1).ravel() for _, p in preds]) * 1000.0
vmax = max(20.0, float(np.percentile(err_all, 98)))  # one colour scale for every cell
cmap = plt.cm.inferno


def rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, -1)))) * 1000.0


def sphere(ax, ctr, r):
    u, v = np.linspace(0, 2 * np.pi, 20), np.linspace(0, np.pi, 12)
    x = ctr[0] + r * np.outer(np.cos(u), np.sin(v)); y = ctr[1] + r * np.outer(np.sin(u), np.sin(v))
    z = ctr[2] + r * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, z, y, color="#8d99ae", alpha=0.45, linewidth=0)


n = 1 + len(preds)
frames, curves = [], {"vel+gravity": []} | {name: [] for name, _ in preds}
for t in range(T):
    curves["vel+gravity"].append(rmse(vg[t], gt[t]))
    fig = plt.figure(figsize=(3.0 * n, 3.7), dpi=80, facecolor="#0e1117")
    fig.suptitle(f"{label}  |  4-step recursive model  |  {key} ({regime})  |  step +{t:02d} of {T-1}"
                 f"  ({t/60.0:.2f} s)  |  colour: vertex error 0-{vmax:.0f} mm",
                 color="white", fontsize=11, y=0.98)
    panels = [("Reference XPBD", gt[t], None)]
    for name, p in preds:
        e = rmse(p[t], gt[t]); curves[name].append(e)
        panels.append((f"{name}\n{e:.1f} mm", p[t], np.linalg.norm(p[t] - gt[t], axis=-1) * 1000.0))
    for i, (title, V, err) in enumerate(panels, 1):
        ax = fig.add_subplot(1, n, i, projection="3d", facecolor="#0e1117")
        G = np.clip(V.reshape(H, W, 3), c - half, c + half)
        if "sphere" in regime and col[t, 6] > 0:
            sphere(ax, col[t, 0:3], float(col[t, 6]))
        if err is None:
            ax.plot_surface(G[..., 0], G[..., 2], G[..., 1], color="#4ea8de", alpha=0.92, linewidth=0.15,
                            edgecolor="#1b263b", shade=True)
        else:
            E = err.reshape(H, W); Ef = 0.25 * (E[:-1, :-1] + E[1:, :-1] + E[:-1, 1:] + E[1:, 1:])
            ax.plot_surface(G[..., 0], G[..., 2], G[..., 1], facecolors=cmap(np.clip(Ef / vmax, 0, 1)),
                            linewidth=0.1, edgecolor="#222222", shade=False)
        ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[2] - half, c[2] + half)
        ax.set_zlim(c[1] - half, c[1] + half); ax.view_init(elev=18, azim=35)
        ax.set_title(title, color="white", fontsize=10, pad=2)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor("#161b22"); pane.set_edgecolor("#30363d")
    fig.tight_layout(rect=[0, 0, 1, 0.90]); fig.canvas.draw()
    frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()); plt.close(fig)

Path(out).parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(frames[0]).save(out, save_all=True, append_images=[Image.fromarray(f) for f in frames[1:]],
                                duration=125, loop=0)
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=110)
for name, ys in curves.items():
    ax.plot(range(T), ys, label=name, lw=2, ls="--" if name == "vel+gravity" else "-")
ax.set_yscale("log"); ax.set_xlabel("rollout step (60 Hz)"); ax.set_ylabel("position RMSE (mm)")
ax.set_title(f"{label}, 4-step model: {key} (one window)", fontsize=9)
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(out.replace(".gif", "_rmse.png")); plt.close(fig)
print(out, len(frames), "frames; final-step RMSE mm:", {k: v[-1] for k, v in curves.items()})
