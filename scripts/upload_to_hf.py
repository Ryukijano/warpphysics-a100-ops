#!/usr/bin/env python3
"""Upload WarpPhysics checkpoints to a Hugging Face model repo (private by default).
Default = DRY RUN (lists files, needs no token). Add --upload to really upload.
Token order: $HF_TOKEN, saved `hf auth login`, else a hidden prompt. It is never printed or stored."""
import argparse, os, json, csv, hashlib, getpass
from pathlib import Path
SKIP = ("vel_base_latents", "comparison_rollouts", "/latents_", "res_latents", "/_")
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Ryukijano/warpphysics-phase2-checkpoints")
ap.add_argument("--root", default=str(Path.home() / "artifacts"))
ap.add_argument("--upload", action="store_true")
ap.add_argument("--public", action="store_true")
a = ap.parse_args()
root = Path(a.root)
files = []
for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(root).as_posix()
    if any(s in "/" + rel for s in SKIP):
        continue
    sz = p.stat().st_size
    if (p.suffix == ".pt" and sz > 1_000_000) or (p.suffix in (".json", ".log") and 0 < sz < 5_000_000):
        files.append((rel, sz))
tot = {}
for rel, sz in files:
    k = rel.split("/")[0] + ("/" + rel.split("/")[1] if "/" in rel and rel.split("/")[0] in ("scaled_v2", "rerun_dec3") else "")
    n, s = tot.get(k, (0, 0)); tot[k] = (n + 1, s + sz)
for k, (n, s) in sorted(tot.items()):
    print("%-32s %3d files %8.1f MB" % (k, n, s / 1e6))
print("TOTAL %d files, %.2f GB, repo=%s (%s)" % (len(files), sum(s for _, s in files) / 1e9, a.repo, "public" if a.public else "private"))
if not a.upload:
    print("DRY RUN only. Re-run with --upload to push (a key is read from $HF_TOKEN / saved login, or prompted).")
    raise SystemExit(0)
from huggingface_hub import HfApi, get_token
import re
tok = (os.environ.get("HF_TOKEN") or get_token() or getpass.getpass("Hugging Face WRITE token (input hidden): ")).strip()
tok = re.sub(r"\x1b\[[0-9;]*[~A-Za-z]", "", tok).strip().strip(chr(34) + chr(39))
if not (tok.startswith("hf_") and tok.isascii() and tok.isprintable() and " " not in tok and 30 <= len(tok) <= 120):
    raise SystemExit("That does not look like a Hugging Face token: it should start with hf_ and be a single line with no spaces or quotes. Paste only the token. Length seen: %d" % len(tok))
api = HfApi(token=tok)
print("authenticated as", api.whoami()["name"])
api.create_repo(a.repo, repo_type="model", private=not a.public, exist_ok=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
def have():
    return {i.path: i.size for i in api.list_repo_tree(a.repo, recursive=True) if getattr(i, "size", None) is not None}
done = have()
manifest = {}
for i, (rel, sz) in enumerate(files, 1):
    manifest[rel] = {"bytes": sz, "sha256": sha(root / rel)}
    if done.get(rel) == sz:
        print("[%d/%d] skip (already there) %s" % (i, len(files), rel)); continue
    print("[%d/%d] upload %s (%.1f MB)" % (i, len(files), rel, sz / 1e6), flush=True)
    api.upload_file(path_or_fileobj=str(root / rel), path_in_repo=rel, repo_id=a.repo)
card = ["---", "license: other", "tags: [physics, cloth, latent-dynamics]", "---", "# WarpPhysics Phase 2 checkpoints", "",
        "Cloth latent-dynamics checkpoints (D0 CNN, D1/D2 absolute-state Transformers, D3 residual-VAE Transformer). Code, results and notes: https://github.com/Ryukijano/warpphysics-a100-ops (private).", "",
        "Caveats: single seed. The folders rerun_dec3/* hold 1-step stage checkpoints only (credits ran out before the 2/4-step stages). Some scaled_v2 runs are partial. Metrics live in the eval_*.json files next to each checkpoint; MANIFEST.json has sha256 and sizes.", ""]
api.upload_file(path_or_fileobj="\n".join(card).encode(), path_in_repo="README.md", repo_id=a.repo)
api.upload_file(path_or_fileobj=json.dumps(manifest, indent=1).encode(), path_in_repo="MANIFEST.json", repo_id=a.repo)
now = have()
bad = [r for r, s in files if now.get(r) != s]
print("VERIFY:", "all %d files present with matching sizes" % len(files) if not bad else "MISSING/MISMATCH: %s" % bad)
