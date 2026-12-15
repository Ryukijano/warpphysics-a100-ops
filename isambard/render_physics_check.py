"""Render one physics_check_window.py output as a GIF plus a per-step PNG (HANDOFF item 4 figures).

Panels: the reference XPBD cloth, then each stage's on-policy rollout coloured by the per-vertex one-frame
solver defect of the step that produced it (log colour scale, shared by the stages). The PNG plots the
per-step RMS defect over unpinned vertices for that one window: on-policy (solid), teacher-forced (dashed)
and the solver floor (dotted). One window is an illustration, not a benchmark.
The view box covers the reference and every model frame, and coordinates are drawn unclipped, so a rollout
that leaves the reference's region is shown where it is (the reference then looks smaller).

  python isambard/render_physics_check.py <window.pt> <out.gif> "<label>" [dpi]

The optional dpi (default 80) sets the frame resolution. A fifth argument "video" drops the figure title,
enlarges the panel labels and zooms the 3D boxes (isambard/make_physics_check_video.py uses dpi 160, video).
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from PIL import Image  # noqa: E402

src, out, label = sys.argv[1:4]
DPI = int(sys.argv[4]) if len(sys.argv) > 4 else 80
VIDEO = len(sys.argv) > 5 and sys.argv[5] == "video"
d = torch.load(src, map_location="cpu", weights_only=True)
tags = sorted({k.split("|")[0] for k in d if "|" in k}, key=lambda t: ("1step" not in t, "2step" not in t))
NAMES = {"1step": "1-step", "2step": "2-step", "4step": "4-step"}


def short(tag):
    return next(v for k, v in NAMES.items() if k in tag)


gt = d["gt_V"].numpy()
col = d["collider"].numpy()
split = "test_id" if int(d["meta_split"][0]) == 0 else "test_ood"
k, t0 = (int(x) for x in d["meta_traj_t0"])
V = {t: d[f"{t}|V"].numpy() for t in tags}
op = {t: d[f"{t}|op_vertex_mm"].numpy() for t in tags}
tf = {t: d[f"{t}|tf_vertex_mm"].numpy() for t in tags}
floor = d["floor_vertex_mm"].numpy()
free = ~d["pinned_mask"].numpy().astype(bool)  # from the data's pinned mask, not inferred from defect values
H = W = 32
T = gt.shape[0]


def rms(e):
    return float(np.sqrt(np.mean(e[free] ** 2)))


pts = np.concatenate([gt.reshape(-1, 3)] + [V[t].reshape(-1, 3) for t in tags])
lo, hi = pts.min(0) - 0.05, pts.max(0) + 0.05
c = 0.5 * (lo + hi)
half = 0.55 * max(float((hi - lo).max()), 0.4)
vmax = max(10.0, float(np.percentile(np.concatenate([op[t][:, free].ravel() for t in tags]), 99)))
norm = LogNorm(vmin=0.1, vmax=vmax)
cmap = plt.cm.inferno
has_sphere = bool(col[0, 6] > 0)


def sphere(ax, ctr, r):
    u, v = np.linspace(0, 2 * np.pi, 20), np.linspace(0, np.pi, 12)
    x = ctr[0] + r * np.outer(np.cos(u), np.sin(v))
    y = ctr[1] + r * np.outer(np.sin(u), np.sin(v))
    z = ctr[2] + r * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, z, y, color="#8d99ae", alpha=0.45, linewidth=0)


frames = []
n = 1 + len(tags)
for h in range(1, T):
    fig = plt.figure(figsize=(3.1 * n + 0.6, 3.8 if not VIDEO else 3.5), dpi=DPI, facecolor="#0e1117")
    if not VIDEO:
        fig.suptitle(f"{label}  |  {split} traj {k}, t0={t0}  |  step +{h:02d} ({h/60.0:.2f} s)  |  colour: one-frame "
                     f"solver defect per vertex, 0.1-{vmax:.0f} mm (log)", color="white", fontsize=10, y=0.98)
    panels = [("Reference solver" if VIDEO else "Reference XPBD", gt[h], None)]
    for t in tags:
        panels.append((f"{short(t)} model\n{rms(op[t][h - 1]):.1f} mm" if VIDEO
                       else f"{short(t)} model\nstep defect {rms(op[t][h - 1]):.2f} mm RMS", V[t][h], op[t][h - 1]))
    for i, (title, P, e) in enumerate(panels, 1):
        ax = fig.add_subplot(1, n, i, projection="3d", facecolor="#0e1117")
        G = P.reshape(H, W, 3)
        if has_sphere:
            sphere(ax, col[h, 0:3], float(col[h, 6]))
        if e is None:
            ax.plot_surface(G[..., 0], G[..., 2], G[..., 1], color="#4ea8de", alpha=0.92, linewidth=0.15,
                            edgecolor="#1b263b", shade=True)
        else:
            E = e.reshape(H, W)
            Ef = 0.25 * (E[:-1, :-1] + E[1:, :-1] + E[:-1, 1:] + E[1:, 1:])
            ax.plot_surface(G[..., 0], G[..., 2], G[..., 1], facecolors=cmap(norm(np.clip(Ef, 0.1, vmax))),
                            linewidth=0.1, edgecolor="#222222", shade=False)
        ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[2] - half, c[2] + half)
        ax.set_zlim(c[1] - half, c[1] + half); ax.view_init(elev=18, azim=35)
        ax.set_title(title, color="white", fontsize=15 if VIDEO else 10, pad=2)
        if VIDEO:
            ax.set_box_aspect(None, zoom=1.3)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor("#161b22"); pane.set_edgecolor("#30363d")
    cax = fig.add_axes([0.935, 0.12, 0.01, 0.66] if VIDEO else [0.965, 0.12, 0.01, 0.68])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.ax.tick_params(colors="white", labelsize=10 if VIDEO else 7)
    cb.set_label("mm", color="white", fontsize=12 if VIDEO else 8)
    fig.subplots_adjust(left=0.01, right=0.92 if VIDEO else 0.95, top=0.84 if VIDEO else 0.86, bottom=0.02, wspace=0.02)
    fig.canvas.draw()
    frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)

Path(out).parent.mkdir(parents=True, exist_ok=True)
tmp = out.replace(".gif", f".tmp{os.getpid()}.gif")
Image.fromarray(frames[0]).save(tmp, save_all=True, append_images=[Image.fromarray(f) for f in frames[1:]],
                                duration=140, loop=0)
os.replace(tmp, out)  # atomic: an interrupted render never leaves a truncated GIF

fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=110)
hs = range(1, T)
for i, t in enumerate(tags):
    colr = ("#4292c6", "#08306b", "#d62728")[i]
    ax.plot(hs, [rms(op[t][h - 1]) for h in hs], "-", color=colr, lw=2, label=f"{short(t)} on-policy")
    ax.plot(hs, [rms(tf[t][h - 1]) for h in hs], "--", color=colr, lw=1.5, label=f"{short(t)} teacher-forced")
ax.plot(hs, [rms(floor[h - 1]) for h in hs], ":", color="#7f7f7f", lw=1.5, label="solver floor (true state)")
ax.set_yscale("log"); ax.set_xlabel("rollout step h (60 Hz)"); ax.set_ylabel("one-frame solver defect, RMS (mm)")
ax.set_title(f"{label}: {split} traj {k}, t0={t0} (one window)", fontsize=9)
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7)
png = out.replace(".gif", "_defect.png")
tmp = png.replace(".png", f".tmp{os.getpid()}.png")
fig.tight_layout(); fig.savefig(tmp); plt.close(fig)
os.replace(tmp, png)
print(out, len(frames), "frames; h=32 RMS defect mm:", {short(t): rms(op[t][-1]) for t in tags})
