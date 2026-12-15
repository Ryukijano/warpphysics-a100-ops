"""Short cloth-only clip: the physics solver and the learned model side by side on selected test windows.

  python isambard/make_cloth_clip.py <comparison_rollouts.pt> <method key> <out.mp4> <4x5|9x16> <window> [<window> ...]

Reads the 8 saved test windows of one run's comparison_rollouts.pt (weights_only=True) and plays each chosen
window (33 frames, 0.53 s of simulation) slowed to 15 fps, twice. Top: reference XPBD solver; bottom: the model's
open-loop rollout from the same start. No colour coding and almost no text, for social posts. The windows are
chosen by hand, so the clip shows cases where the model works, not typical accuracy; the footer says so.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402
from PIL import Image  # noqa: E402

FPS = 30
PLAY_FPS = 15
LOOPS = 2
BG = "#0e1117"
LIGHT = LightSource(azdeg=45, altdeg=35)  # lights the side of the cloth the camera sees


def sphere(ax, ctr, r):
    u, v = np.linspace(0, 2 * np.pi, 28), np.linspace(0, np.pi, 16)
    x = ctr[0] + r * np.outer(np.cos(u), np.sin(v))
    y = ctr[1] + r * np.outer(np.sin(u), np.sin(v))
    z = ctr[2] + r * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, z, y, color="#8d99ae", alpha=0.5, linewidth=0)


def render_window(w, method, size, footer):
    gt, pr, col = w["gt_V"].numpy(), w[method].numpy(), w["collider"].numpy()
    has_sphere = "sphere" in w["regime"] and col[0, 6] > 0
    pts = np.concatenate([gt.reshape(-1, 3), pr.reshape(-1, 3)])
    lo, hi = pts.min(0), pts.max(0)
    c = 0.5 * (lo + hi)
    half = 0.52 * max(float((hi - lo).max()), 0.4)
    Wpx, Hpx = size
    frames = []
    for t in range(gt.shape[0]):
        fig = plt.figure(figsize=(Wpx / 120, Hpx / 120), dpi=120, facecolor=BG)
        for i, (V, colr, label) in enumerate(((gt[t], "#4ea8de", "Physics solver"),
                                              (pr[t], "#ffb03b", "Learned model"))):
            ax = fig.add_axes([0.0, 0.5 - 0.5 * i + 0.02, 1.0, 0.46], projection="3d", facecolor=BG)
            G = V.reshape(32, 32, 3)
            if has_sphere:
                sphere(ax, col[t, 0:3], float(col[t, 6]))
            ax.plot_surface(G[..., 0], G[..., 2], G[..., 1], color=colr, alpha=0.95, linewidth=0.2,
                            edgecolor="#1b263b", shade=True, lightsource=LIGHT)
            ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[2] - half, c[2] + half)
            ax.set_zlim(c[1] - half, c[1] + half); ax.view_init(elev=18, azim=35)
            ax.set_box_aspect(None, zoom=1.25)
            ax.set_axis_off()
            fig.text(0.06, 0.95 - 0.5 * i, label, color=colr, fontsize=26, fontweight="bold", va="top")
        fig.text(0.06, 0.025, footer, color="#8b949e", fontsize=15)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        plt.close(fig)
        buf.seek(0)
        frames.append(np.asarray(Image.open(buf).convert("RGB").resize((Wpx, Hpx), Image.LANCZOS)))
    return frames


def main() -> None:
    src, method, out, fmt = sys.argv[1:5]
    keys = sys.argv[5:]
    size = {"4x5": (1080, 1350), "9x16": (1080, 1920)}[fmt]
    d = torch.load(src, map_location="cpu", weights_only=True)
    hold = FPS // PLAY_FPS
    tmp = f"{out}.tmp{os.getpid()}.mp4"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(tmp, fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=2,
                           ffmpeg_params=["-movflags", "+faststart"])
    n = 0
    for k in keys:
        frames = render_window(d[k], method, size, "Selected test windows the model never saw in training")
        seq = [f for _ in range(LOOPS) for f in frames for _ in range(hold)]
        for i, f in enumerate(seq):  # short fade in and out per window
            a = min(1.0, (i + 1) / 8, (len(seq) - i) / 8)
            w.append_data((f * a + np.array([14, 17, 23]) * (1 - a)).astype(np.uint8) if a < 1 else f)
            n += 1
    w.close()
    os.replace(tmp, out)
    print(f"wrote {out}: {size[0]}x{size[1]}, {n / FPS:.1f} s, windows {keys}")


if __name__ == "__main__":
    main()
