"""Turn each rollout GIF into a printable PNG contact sheet (5 key frames) and one multi-page PDF."""
from PIL import Image
from pathlib import Path
src = Path.home() / "artifacts" / "figures"
out = src / "printable"
out.mkdir(exist_ok=True)
pages = []
for g in sorted(src.glob("*.gif")):
    im = Image.open(g)
    n = im.n_frames
    idx = sorted(set([0, n // 4, n // 2, 3 * n // 4, n - 1]))
    fr = []
    for i in idx:
        im.seek(i)
        fr.append(im.convert("RGB").copy())
    w = max(f.width for f in fr)
    h = sum(f.height for f in fr)
    sheet = Image.new("RGB", (w, h), "white")
    y = 0
    for f in fr:
        sheet.paste(f, (0, y))
        y += f.height
    sheet.save(out / (g.stem + "_frames.png"), dpi=(200, 200))
    pages.append(sheet)
    print(g.name, n, "frames; kept", idx, sheet.size)
pages[0].save(out / "all_rollouts_printable.pdf", save_all=True, append_images=pages[1:], resolution=150)
print("PDF pages:", len(pages))
