"""Q5 support for HANDOFF item 4: are the selected and last-epoch weights of each run-stage identical?

Loads every <tag>_s<seed>.pt and <tag>_final_s<seed>.pt of the design's 12 runs with weights_only=True and
compares the state dicts tensor by tensor. Also records the sha256 and modification time of the four frozen VAE
files, since the physics_check.json files written on 2026-12-15 did not record them.

  python isambard/compare_selected_final.py <runs dir> <artifacts dir> <out.json>
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import torch

import physics_check as pc

RUN_PATTERNS = ("d3_768_v2_rerun_gh200_full_gc_s{}", "d3_768_v2_bd_C1_s{}", "d3_768_v1_rerun_gh200_full_s{}",
                "d0_192_v1_rerun_gh200_full_s{}")
VAES = ("e1/spatial_vae_kl1e-4.pt", "phase2_reps/resid_vae_8x8x16.pt", "e1_v2/spatial_vae_kl1e-4.pt",
        "phase2_reps_v2/resid_vae_8x8x16.pt")


def main() -> None:
    runs, arts, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    pairs = []
    for pat in RUN_PATTERNS:
        for seed in (42, 43, 44):
            run = runs / pat.format(seed)
            arch = pc.parse_launch(run)["arch"]
            for tag in pc.STAGE_TAGS[arch]:
                a = torch.load(run / f"{tag}_s{seed}.pt", map_location="cpu", weights_only=True)["state_dict"]
                b = torch.load(run / f"{tag}_final_s{seed}.pt", map_location="cpu", weights_only=True)["state_dict"]
                same_keys = a.keys() == b.keys()
                n_diff = None if not same_keys else sum(not torch.equal(a[k], b[k]) for k in a)
                pairs.append({"run": run.name, "tag": tag, "same_keys": same_keys, "n_tensors": len(a),
                              "n_tensors_different": n_diff, "identical": bool(same_keys and n_diff == 0)})
                print(run.name, tag, "identical" if pairs[-1]["identical"] else f"differ ({n_diff} tensors)", flush=True)
    vaes = {}
    for rel in VAES:
        p = arts / rel
        vaes[rel] = {"sha256": pc.sha256(p),
                     "mtime_utc": dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc).isoformat()}
    res = {"pairs": pairs, "n_pairs": len(pairs), "n_identical": sum(p["identical"] for p in pairs),
           "vae_files": vaes, "loaded_with": "torch.load(weights_only=True)",
           "written_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", out, res["n_identical"], "of", res["n_pairs"], "identical")


if __name__ == "__main__":
    main()
