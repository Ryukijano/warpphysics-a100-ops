"""Render GH200 inference rollouts side by side: reference XPBD, vel+gravity, 1-step, 4-step, 4-step error.

Inputs are the comparison_rollouts.pt files the training script saved; every run stores the same 8 test
windows, keyed like test_id_traj25_t40. <one_step.pt> comes from a <run>_gh200_eval1step folder and
<resume.pt> from the matching _gh200_resume folder. The script checks that both hold the same reference
window and simulation conditions (reference positions, collider sequence and type, regime).
arch_prefix is D3_ded_resid_tf or D0_cnn. Files are loaded with weights_only=True (tensors and plain values only).
Also writes <out>_rmse.png: per-step position RMSE for that one window (an illustration, not a benchmark).

Usage: python isambard/render_inference.py <one_step.pt> <resume.pt> <arch_prefix> <window_key> <out.gif> <label>
Example (the committed figures used the copies of these files fetched from Isambard):
  python isambard/render_inference.py runs/d3_768_v2_rerun_gh200_eval1step/comparison_rollouts.pt \
    runs/d3_768_v2_rerun_gh200_resume_gc/comparison_rollouts.pt D3_ded_resid_tf test_id_traj25_t40 \
    isambard/figures/d3_768_v2_test_id_moving_sphere.gif "D3-768 (v2), GH200"
"""
import sys
from pathlib import Path

from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

one_p, res_p, arch, key, out, label = sys.argv[1:7]
one = torch.load(one_p, map_location="cpu", weights_only=True)[key]
res = torch.load(res_p, map_location="cpu", weights_only=True)[key]
for field in ("gt_V", "collider"):
    assert torch.equal(one[field], res[field]), f"the two runs saved different {field} for {key}"
for field in ("collider_type", "regime", "split", "traj_idx", "t0"):
    assert one[field] == res[field], f"the two runs saved different {field} for {key}"
m1 = f"{arch}_1step_tf" if arch == "D0_cnn" else f"{arch}_1step"
m4 = f"{arch}_4step_rec_noise"
gt = res["gt_V"].numpy(); vg = res["vel_gravity_V"].numpy()
p1 = one[m1].numpy(); p4 = res[m4].numpy(); col = res["collider"].numpy()
regime = res["regime"]; T = gt.shape[0]; H = W = 32

pts = gt.reshape(-1, 3)  # frame on the reference cloth; diverged predictions are clipped to this box
lo, hi = pts.min(0) - 0.05, pts.max(0) + 0.05
c = 0.5 * (lo + hi); half = 0.55 * max(float((hi - lo).max()), 0.4)
err4_all = np.linalg.norm(p4 - gt, axis=-1) * 1000.0
vmax = max(20.0, float(np.percentile(err4_all, 98)))
cmap = plt.cm.inferno


def rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, -1)))) * 1000.0


def sphere(ax, ctr, r):
    u, v = np.linspace(0, 2 * np.pi, 20), np.linspace(0, np.pi, 12)
    x = ctr[0] + r * np.outer(np.cos(u), np.sin(v)); y = ctr[1] + r * np.outer(np.sin(u), np.sin(v))
    z = ctr[2] + r * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, z, y, color="#8d99ae", alpha=0.45, linewidth=0)


frames, curves = [], {"vel+gravity": [], "1-step": [], "4-step": []}
for t in range(T):
    e1, e4, ev = rmse(p1[t], gt[t]), rmse(p4[t], gt[t]), rmse(vg[t], gt[t])
    curves["vel+gravity"].append(ev); curves["1-step"].append(e1); curves["4-step"].append(e4)
    fig = plt.figure(figsize=(15, 3.6), dpi=80, facecolor="#0e1117")
    fig.suptitle(f"{label}  |  {key} ({regime})  |  step +{t:02d} of {T-1}  ({t/60.0:.2f} s)",
                 color="white", fontsize=12, y=0.98)
    panels = [("Reference XPBD", gt[t], "#4ea8de", None),
              (f"Vel+gravity  {ev:.1f} mm", vg[t], "#f4a261", None),
              (f"1-step  {e1:.1f} mm", p1[t], "#e5989b", None),
              (f"4-step rec  {e4:.1f} mm", p4[t], "#2ec4b6", None),
              ("4-step vertex error (mm)", p4[t], None, np.linalg.norm(p4[t] - gt[t], axis=-1) * 1000.0)]
    for i, (title, V, colr, err) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 5, i, projection="3d", facecolor="#0e1117")
        G = np.clip(V.reshape(H, W, 3), c - half, c + half)
        if "sphere" in regime and col[t, 6] > 0:
            sphere(ax, col[t, 0:3], float(col[t, 6]))
        if err is None:
            ax.plot_surface(G[..., 0], G[..., 2], G[..., 1], color=colr, alpha=0.92, linewidth=0.15,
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
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.canvas.draw()
    frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()); plt.close(fig)

Path(out).parent.mkdir(parents=True, exist_ok=True)
# Pillow takes GIF frame durations in milliseconds (imageio's meaning of `duration` varies by version).
Image.fromarray(frames[0]).save(out, save_all=True, append_images=[Image.fromarray(f) for f in frames[1:]],
                                duration=125, loop=0)
# Per-step RMSE curve for this one window (not a benchmark: one window of 190/240).
fig, ax = plt.subplots(figsize=(6, 3.4), dpi=110)
for name, ys in curves.items():
    ax.plot(range(T), ys, label=name, lw=2)
ax.set_yscale("log"); ax.set_xlabel("rollout step (60 Hz)"); ax.set_ylabel("position RMSE (mm)")
ax.set_title(f"{label}: {key}", fontsize=9); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(out.replace(".gif", "_rmse.png")); plt.close(fig)
print(out, len(frames), "frames; final-step RMSE mm:", {k: round(v[-1], 2) for k, v in curves.items()})
