"""Check a local download of Ryukijano/warpphysics-phase2-checkpoints against its MANIFEST.json.

Hashes every downloaded file that MANIFEST.json lists, reports mismatches and files missing from the
manifest, and lists the checkpoints the Isambard continuation needs (VAEs and rerun_dec3 1-step
checkpoints) so that a wrong guess about the repository layout shows up here and not inside a job.
Writes <root>/VERIFY.json. Exit code 1 on any hash mismatch, 2 if a needed checkpoint is absent.

Usage: python isambard/verify_hf_download.py /projects/u6xn/warpphysics/ckpt_hf
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

NEEDED = {
    "abs_vae": "e1/spatial_vae_kl1e-4.pt",
    "res_vae": "phase2_reps/resid_vae_8x8x16.pt",
}
RERUNS = {"d3_512_v2_rerun": "D3", "d3_768_v2_rerun": "D3", "d3_768_v1_rerun": "D3", "d0_192_v1_rerun": "D0"}
ONE_STEP = {"D3": "D3_ded_resid_tf_1step_s42.pt", "D0": "D0_cnn_1step_tf_s42.pt"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    root = Path(sys.argv[1])
    manifest = json.loads((root / "MANIFEST.json").read_text())
    report = {"ok": [], "mismatch": [], "not_in_manifest": [], "needed": {}}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".cache" in p.parts or p.name in ("MANIFEST.json", "VERIFY.json", "README.md"):
            continue
        rel = p.relative_to(root).as_posix()
        entry = manifest.get(rel)
        if entry is None:
            report["not_in_manifest"].append(rel)
        elif sha256(p) == entry["sha256"] and p.stat().st_size == entry["bytes"]:
            report["ok"].append(rel)
        else:
            report["mismatch"].append(rel)
    for key, rel in NEEDED.items():
        report["needed"][key] = rel if (root / rel).is_file() else None
    for run, arch in RERUNS.items():
        hits = sorted(q.relative_to(root).as_posix() for q in root.glob(f"rerun_dec3/{run}/**/{ONE_STEP[arch]}"))
        report["needed"][run] = hits
    (root / "VERIFY.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"ok {len(report['ok'])}, mismatch {len(report['mismatch'])}, not in manifest {len(report['not_in_manifest'])}")
    for rel in report["mismatch"]:
        print("MISMATCH", rel)
    absent = []
    for key, val in report["needed"].items():
        print(f"needed {key}: {val}")
        if not val:
            absent.append(key)
        elif isinstance(val, list) and len(val) > 1:
            print(f"  more than one candidate for {key}; pick one explicitly in r1_resume_all.sh")
    # Manifest keys under rerun_dec3/ help when the guessed layout above is wrong.
    if absent:
        print("ABSENT:", ", ".join(absent))
        print("manifest entries under rerun_dec3/ and VAE folders:")
        for k in sorted(manifest):
            if k.startswith(("rerun_dec3/", "e1/", "phase2_reps/")) and k.endswith(".pt"):
                print("  ", k)
    if report["mismatch"]:
        return 1
    return 2 if absent else 0


if __name__ == "__main__":
    raise SystemExit(main())
