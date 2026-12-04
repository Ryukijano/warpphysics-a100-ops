#!/usr/bin/env python3
"""Finish the Hugging Face repo: check extras are uploaded, extend the model card, set licence metadata, make the repo public.
Run AFTER upload_extras_to_hf.py --upload. Token: $HF_TOKEN, saved login, or hidden prompt (never printed)."""
import os, re, getpass, argparse
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Ryukijano/warpphysics-phase2-checkpoints")
ap.add_argument("--make-public", action="store_true", help="actually flip visibility to public")
a = ap.parse_args()
from huggingface_hub import HfApi, hf_hub_download, get_token, metadata_update
tok = (os.environ.get("HF_TOKEN") or get_token() or getpass.getpass("Hugging Face WRITE token (input hidden): ")).strip()
tok = re.sub(r"\x1b\[[0-9;]*[~A-Za-z]", "", tok).strip().strip(chr(34) + chr(39))
if not (tok.startswith("hf_") and tok.isascii() and tok.isprintable() and " " not in tok and 30 <= len(tok) <= 120):
    raise SystemExit("That does not look like a Hugging Face token (hf_..., one line, no spaces/quotes). Length seen: %d" % len(tok))
api = HfApi(token=tok)
print("authenticated as", api.whoami()["name"])
files = {x.path for x in api.list_repo_tree(a.repo, recursive=True) if getattr(x, "size", None) is not None}
need = ["figures/printable/all_rollouts_printable.pdf", "results/rerun_1step_eval_summary.csv", "scripts/make_printables.py", "MANIFEST.json", "README.md"]
miss = [n for n in need if n not in files]
if miss: raise SystemExit("Missing in repo, run upload_extras_to_hf.py --upload first: %s" % miss)
SEC = """

## Companion material

Code, results tables and the full write-up are on GitHub: https://github.com/Ryukijano/warpphysics-a100-ops

Also in this repository: `figures/` (rollout GIFs, printable contact sheets and an 8-page PDF), `rollouts/` (raw ground-truth and predicted cloth trajectories as `comparison_rollouts.pt`, enough to re-render the GIFs at any resolution), `results/` (evaluation CSVs), and `scripts/`, `src/`, `tests/`, `configs/`, `docs/` (the code that produced the checkpoints). `MANIFEST.json` lists every checkpoint with its SHA-256.

## Read before using the checkpoints

- All canonical results come from one training seed (42).
- The `D3_ded_resid_tf_4step_rec_noise` checkpoint is a duplicate of the 2-step weights, because no recursive epoch beat the warm-start validation score. Do not treat it as a separate model. See `INVALIDATED.md` on GitHub.
- The 2-step and 4-step stages of the 2026-12-03 scaled rerun did not finish, so those runs have 1-step checkpoints only.
- Models were trained and evaluated on simulated cloth only. Long-horizon open-loop error is large (above 100 mm at horizon 32).
- Code and checkpoints are released under the Apache-2.0 licence. The simulated datasets are not included.
"""
p = hf_hub_download(a.repo, "README.md", token=tok)
t = open(p, encoding="utf-8").read()
if "## Companion material" not in t:
    api.upload_file(path_or_fileobj=(t.rstrip() + SEC).encode(), path_in_repo="README.md", repo_id=a.repo, commit_message="Model card: companion material, caveats and licence")
    print("model card extended")
metadata_update(a.repo, {"license": "apache-2.0", "library_name": "pytorch", "tags": ["cloth-simulation", "latent-dynamics", "physics", "world-models"]}, token=tok, overwrite=True)
print("licence metadata set")
if a.make_public:
    api.update_repo_settings(a.repo, private=False)
    print("REPO IS NOW PUBLIC: https://huggingface.co/" + a.repo)
else:
    print("still private; re-run with --make-public to publish")
