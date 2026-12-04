#!/usr/bin/env python3
"""Upload GIFs, printable sheets, rollouts, docs, scripts, code and results to the HF repo.
Dry run by default; add --upload to push. Token: $HF_TOKEN, saved login, or a hidden prompt (never printed)."""
import argparse, os, re, getpass
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Ryukijano/warpphysics-phase2-checkpoints")
ap.add_argument("--upload", action="store_true")
a = ap.parse_args()
H = Path.home(); A = H / "artifacts"
BAD = re.compile(r"(\.env|secret|token|credential|\.pem|id_rsa|\.key$|__pycache__|\.pyc$)", re.I)
items = []
def add(p, dest):
    if p.is_file() and p.stat().st_size > 0 and not BAD.search(dest):
        items.append((p, dest))
for g in sorted((A / "figures").rglob("*")):
    add(g, "figures/" + g.relative_to(A / "figures").as_posix())
add(A / "render_gifs.py", "figures/render_gifs.py")
for g in sorted((H / "figures").glob("*")):
    add(g, "figures/diagnostics/" + g.name)
for g in sorted(A.rglob("comparison_rollouts.pt")):
    rel = g.relative_to(A).parent.as_posix()
    if "/_" not in "/" + rel:
        add(g, "rollouts/" + rel.replace("/", "__") + "__comparison_rollouts.pt")
for g in sorted((A / "export").glob("*")):
    add(g, "results/" + g.name)
add(A / "rerun_dec3" / "rerun_1step_eval_summary.csv", "results/rerun_1step_eval_summary.csv")
for d in ("docs", "scripts", "configs", "src", "tests", "sources"):
    for g in sorted((H / d).rglob("*")):
        if g.is_file() and g.stat().st_size < 5_000_000:
            add(g, d + "/" + g.relative_to(H / d).as_posix())
add(H / "pyproject.toml", "pyproject.toml")
for g in sorted((H / "warp_ops").rglob("*")):
    if g.is_file() and g.suffix in (".py", ".yaml", ".yml", ".md", ".json", ".sh", ".tsv") and g.stat().st_size < 1_000_000:
        add(g, "warp_ops/" + g.relative_to(H / "warp_ops").as_posix())
tot = {}
for p, d in items:
    k = d.split("/")[0]
    n, s = tot.get(k, (0, 0)); tot[k] = (n + 1, s + p.stat().st_size)
for k, (n, s) in sorted(tot.items()):
    print("%-14s %4d files %8.1f MB" % (k, n, s / 1e6))
print("TOTAL %d files, %.1f MB -> %s" % (len(items), sum(p.stat().st_size for p, _ in items) / 1e6, a.repo))
if not a.upload:
    print("DRY RUN only. Re-run with --upload to push (key from $HF_TOKEN / saved login, or hidden prompt).")
    raise SystemExit(0)
from huggingface_hub import HfApi, CommitOperationAdd, get_token
tok = (os.environ.get("HF_TOKEN") or get_token() or getpass.getpass("Hugging Face WRITE token (input hidden): ")).strip()
tok = re.sub(r"\x1b\[[0-9;]*[~A-Za-z]", "", tok).strip().strip(chr(34) + chr(39))
if not (tok.startswith("hf_") and tok.isascii() and tok.isprintable() and " " not in tok and 30 <= len(tok) <= 120):
    raise SystemExit("That does not look like a Hugging Face token: it should start with hf_ and be a single line with no spaces or quotes. Length seen: %d" % len(tok))
api = HfApi(token=tok)
print("authenticated as", api.whoami()["name"])
api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)
ops = [CommitOperationAdd(path_in_repo=d, path_or_fileobj=str(p)) for p, d in items]
for i in range(0, len(ops), 100):
    api.create_commit(a.repo, operations=ops[i:i + 100], commit_message="Add figures, GIFs, printable sheets, rollouts, docs, scripts and results (%d-%d)" % (i + 1, min(i + 100, len(ops))))
    print("committed", min(i + 100, len(ops)), "of", len(ops), flush=True)
now = {x.path: x.size for x in api.list_repo_tree(a.repo, recursive=True) if getattr(x, "size", None) is not None}
bad = [d for p, d in items if now.get(d) != p.stat().st_size]
print("VERIFY:", "all %d extra files present with matching sizes" % len(items) if not bad else "MISSING/MISMATCH: %s" % bad[:10])
