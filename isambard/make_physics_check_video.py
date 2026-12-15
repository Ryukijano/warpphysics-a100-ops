"""Short explainer video of the HANDOFF item 4 physics check (MP4, H.264, no audio), for social posts.

  python isambard/make_physics_check_video.py <hires dir> <figures dir> <physics_check root> <out.mp4> [4x5|9x16]

<hires dir> holds c1_test_id.gif, v1_test_ood.gif and d0_test_ood.gif rendered by
isambard/render_physics_check.py with "160 video"; <figures dir> is isambard/figures (per-window PNGs);
<physics_check root> holds the 12 physics_check.json files, from which the two charts are drawn here in large
type. 4x5 is 1080x1350 (feed), 9x16 is 1080x1920 (Reels). Captions are qualitative on purpose: the numbers are in
isambard/RESULTS_2026-12-15_gh200_physics_check.md. The cloth windows are seed 42 single windows (illustrations).
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

FPS = 30
BG = (14, 17, 23)
FG = (240, 243, 246)
MUTED = (150, 160, 172)
ACCENT = (255, 176, 59)
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
SEEDS = (42, 43, 44)
CONFIGS = [  # (label, run pattern, arch, colour)
    ("D3 v2, batch 1024", "d3_768_v2_rerun_gh200_full_gc_s{}", "D3", "#4ea8de"),
    ("D3 v2, batch 256", "d3_768_v2_bd_C1_s{}", "D3", "#52b788"),
    ("D3 v1", "d3_768_v1_rerun_gh200_full_s{}", "D3", "#ef476f"),
    ("D0 (control)", "d0_192_v1_rerun_gh200_full_s{}", "D0", "#adb5bd"),
]
STAGES = {
    "D0": ("D0_cnn_1step_tf", "D0_cnn_2step_rec", "D0_cnn_4step_rec_noise"),
    "D3": ("D3_ded_resid_tf_1step", "D3_ded_resid_tf_2step_rec", "D3_ded_resid_tf_4step_rec_noise"),
}


def font(size: int, bold: bool = False):
    """Segoe UI or Arial where present (Windows), else matplotlib's bundled DejaVu Sans, at the requested size."""
    mpl_fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    names = ("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")
    for p in [FONT_DIR / n for n in names] + [mpl_fonts / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")]:
        if p.is_file():
            return ImageFont.truetype(str(p), size)
    raise FileNotFoundError("no scalable font found (looked for Segoe UI, Arial and DejaVu Sans)")


def wrap(draw, text, fnt, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


# ------------------------------------------------------------------------------------------------ charts


def _med(d, kind, method, h):
    return d["splits"]["test_id"]["by_horizon"][kind][method][str(h)]["all"]["pos_mm"]["median"]


def _fig_to_image(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _style(ax):
    ax.set_facecolor("#0e1117")
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.tick_params(colors="#c9d1d9", labelsize=15)
    ax.grid(alpha=0.18, which="both", color="#8b949e")


def chart_exposure(R) -> Image.Image:
    """D3 v2 batch 256 (C1), test_id, mean of the 3 seed medians: on-policy against teacher-forced, 1 and 4 steps."""
    name, pat, arch, _ = CONFIGS[1]
    hs = list(range(1, 33))
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150, facecolor="#0e1117")
    _style(ax)
    for tag, col, lab in ((STAGES[arch][0], "#9ecae1", "1-step training"), (STAGES[arch][2], "#ffb03b", "4-step training")):
        m = f"{tag}|selected"
        op = [np.mean([_med(R[(name, s)], "op", m, h) for s in SEEDS]) for h in hs]
        tf = [np.mean([_med(R[(name, s)], "tf", m, h) for s in SEEDS]) for h in hs]
        ax.plot(hs, op, "-", color=col, lw=3.5, label=f"{lab}: from its own states")
        ax.plot(hs, tf, "--", color=col, lw=2.5, label=f"{lab}: from true states")
    ax.set_yscale("log")
    ax.set_xlabel("rollout step (60 per second)", color="#c9d1d9", fontsize=16)
    ax.set_ylabel("gap to the solver's step (mm)", color="#c9d1d9", fontsize=16)
    ax.legend(fontsize=12.5, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", loc="center right")
    ax.set_title("D3 v2, batch 256: median over 190 test windows, mean of 3 seeds", color="#8b949e", fontsize=12)
    fig.tight_layout()
    return _fig_to_image(fig)


def chart_stages(R) -> Image.Image:
    """Median on-policy gap at step 32 by training stage, test_id; thin lines are seeds, thick the mean."""
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150, facecolor="#0e1117")
    _style(ax)
    for j, (name, pat, arch, col) in enumerate(CONFIGS):
        x = np.arange(3) + (j - 1.5) * 0.05
        for s in SEEDS:
            y = [_med(R[(name, s)], "op", f"{t}|selected", 32) for t in STAGES[arch]]
            ax.plot(x, y, "-o", color=col, lw=1.2, ms=5, alpha=0.45)
        ym = [np.mean([_med(R[(name, s)], "op", f"{t}|selected", 32) for s in SEEDS]) for t in STAGES[arch]]
        ax.plot(x, ym, "-", color=col, lw=4, label=name)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1-step", "2-step", "4-step"], fontsize=16)
    ax.set_xlabel("training stage", color="#c9d1d9", fontsize=16)
    ax.set_ylabel("gap at step 32, own states (mm)", color="#c9d1d9", fontsize=16)
    ax.legend(fontsize=13, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")
    ax.set_title("thin: each seed   thick: mean of 3 seeds   (190 test windows)", color="#8b949e", fontsize=12)
    fig.tight_layout()
    return _fig_to_image(fig)


# ------------------------------------------------------------------------------------------------ layout


class Canvas:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.margin = 54
        tall = H > 1500
        self.title = font(60 if tall else 52, bold=True)
        self.body = font(37 if tall else 33)
        self.small = font(27 if tall else 25)

    def text_block(self, draw, y, title, body, kicker=None):
        w = self.W - 2 * self.margin
        if kicker:
            draw.text((self.margin, y), kicker.upper(), font=self.small, fill=ACCENT)
            y += 46
        for ln in wrap(draw, title, self.title, w):
            draw.text((self.margin, y), ln, font=self.title, fill=FG)
            y += int(self.title.size * 1.18)
        y += 14
        for ln in wrap(draw, body, self.body, w):
            draw.text((self.margin, y), ln, font=self.body, fill=MUTED)
            y += int(self.body.size * 1.35)
        return y

    def frame(self, kicker, title, body, images, foot, zoom=1.0):
        """Header text, then the images stacked and centred in the space left, then the footer."""
        im = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(im)
        top = 90 if self.H > 1500 else 64
        y = self.text_block(d, top, title, body, kicker) + 20
        avail_h = self.H - 100 - y
        w = self.W - 2 * self.margin + 40
        scaled = [img.resize((w, int(img.height * w / img.width)), Image.LANCZOS) for img in images]
        total = sum(s.height for s in scaled) + 20 * (len(scaled) - 1)
        if total > avail_h:  # shrink to fit
            f = avail_h / total
            scaled = [s.resize((int(s.width * f), int(s.height * f)), Image.LANCZOS) for s in scaled]
            total = sum(s.height for s in scaled) + 20 * (len(scaled) - 1)
        yy = y + (avail_h - total) // 2
        for s in scaled:
            if zoom != 1.0:
                zw, zh = int(s.width * zoom), int(s.height * zoom)
                z = s.resize((zw, zh), Image.LANCZOS)
                s = z.crop(((zw - s.width) // 2, (zh - s.height) // 2, (zw - s.width) // 2 + s.width,
                            (zh - s.height) // 2 + s.height))
            im.paste(s, ((self.W - s.width) // 2, yy))
            yy += s.height + 20
        d.text((self.margin, self.H - 70), foot, font=self.small, fill=MUTED)
        return im


class Lazy:
    """A sequence of n frames made on demand by fn(i), so long stills are never all in memory."""

    def __init__(self, n, fn):
        self.n, self.fn = n, fn

    def __len__(self):
        return self.n

    def __iter__(self):
        return (self.fn(i) for i in range(self.n))


def gif_frames(path):
    im = Image.open(path)
    out = []
    for i in range(im.n_frames):
        im.seek(i)
        out.append(im.convert("RGB").copy())
    return out


def fade(frames, n=8):
    """Fade the first and last n frames from and to the background colour."""
    total = len(frames)
    for i, f in enumerate(frames):
        a = min(1.0, (i + 1) / n, (total - i) / n)
        if a < 1.0:
            f = Image.blend(Image.new("RGB", f.size, BG), f, a)
        yield f


def main() -> None:
    hires, figs, root, out = (Path(a) for a in sys.argv[1:5])
    fmt = sys.argv[5] if len(sys.argv) > 5 else "4x5"
    W, H = {"4x5": (1080, 1350), "9x16": (1080, 1920)}[fmt]
    C = Canvas(W, H)
    R = {(n, s): json.loads((root / p.format(s) / "physics_check.json").read_text()) for n, p, _, _ in CONFIGS for s in SEEDS}
    foot = "WarpPhysics  ·  Isambard-AI GH200"
    one = "Seed 42, one test window: an illustration, not a benchmark"

    def still(kicker, title, body, img, secs, zoom_to=1.03):
        n = int(secs * FPS)
        return Lazy(n, lambda i: C.frame(kicker, title, body, [img], foot, 1.0 + (zoom_to - 1.0) * i / n))

    def cloth(kicker, title, body, gif, png=None, loops=2, hold=3, footer=one):
        g = gif_frames(gif)
        extra = [Image.open(png).convert("RGB")] if png else []
        seq = [C.frame(kicker, title, body, [f] + extra, footer) for f in g]
        return [f for _ in range(loops) for f in seq for _ in range(hold)]

    segments = [
        cloth("WarpPhysics", "Does a learned cloth simulator agree with physics?",
              "We restart the physics solver from every state a neural model predicts, and measure how far "
              "the model's next step is from the solver's.",
              hires / "c1_test_id.gif", loops=1, footer=foot),
        cloth("Model vs solver, step by step", "Colour = how far each step is from physics",
              "Left: the reference solver. Middle and right: the learned model after 1-step and after 4-step "
              "training, coloured by the gap to the solver's step from the same state.",
              hires / "c1_test_id.gif", figs / "pc_c1_s42_test_id_moving_sphere_defect.png"),
        still("3 seeds · 190 in-distribution test windows", "The error is exposure bias",
              "From true states (dashed) each predicted step stays close to the solver's. From the model's own "
              "drifting states (solid) the gap grows with every step.", chart_exposure(R), 5.5),
        still("What recursive training does", "It helps, but not for every model",
              "Training on its own rollouts lowers the gap for D0 and both D3 v2 models in every seed. "
              "D3 v1 gets worse at 4 steps in two of three seeds.", chart_stages(R), 5.5),
        cloth("Where it goes wrong: D3 v1", "2-step vs 4-step training",
              "An out-of-distribution window. Here the 4-step model ends further from the solver's steps than "
              "the 2-step model.",
              hires / "v1_test_ood.gif", figs / "pc_d3v1_s42_test_ood_static_sphere_defect.png"),
        cloth("Takeaway", "Single steps are accurate; feeding back predictions is the problem",
              "The learned steps match the solver from true states. Errors come from stepping on its own "
              "predictions. Recursive training reduces this, but not for every model.",
              hires / "d0_test_ood.gif", loops=1, footer=foot),
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.tmp{os.getpid()}{out.suffix}")
    w = imageio.get_writer(tmp, fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=2,
                           ffmpeg_params=["-movflags", "+faststart", "-profile:v", "high", "-level", "4.1"])
    n = 0
    for seg in segments:
        for f in fade(seg):
            w.append_data(np.asarray(f))
            n += 1
    w.close()
    os.replace(tmp, out)
    print(f"wrote {out}: {W}x{H}, {n} frames, {n / FPS:.1f} s")


if __name__ == "__main__":
    main()
