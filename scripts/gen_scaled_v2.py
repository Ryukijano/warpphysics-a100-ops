"""Generate a scaled training corpus (data/cloth_v2) with the SAME solver/sampling as v1.
Only TRAIN is regenerated (new disjoint seeds); val/test_id/test_ood/test_res64/norm_stats are copied from v1 byte-identical.
Run: PYTHONPATH=src:warp_ops/shim python scripts/gen_scaled_v2.py --n-train 2000 --workers 30
"""
import argparse, json, shutil, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_e0_convergence_and_dataset as e0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--base-seed", type=int, default=100000)
    ap.add_argument("--T", type=int, default=180)
    ap.add_argument("--substeps", type=int, default=6)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--src", default="data/cloth_v1")
    ap.add_argument("--out-dir", default="data/cloth_v2")
    ap.add_argument("--no-copy", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir); sh = out / "shards"; sh.mkdir(parents=True, exist_ok=True)
    n = a.n_train; n_s = round(n * 62 / 180); n_m = n_s; n_a = n - n_s - n_m
    specs = []; s = a.base_seed
    for reg, cnt in [("smooth_no_contact", n_a), ("static_sphere", n_s), ("moving_sphere", n_m)]:
        for _ in range(cnt):
            specs.append((s, reg, 32, 32, a.T, None, a.substeps, a.iters)); s += 1
    t0 = time.perf_counter(); done = 0; shards = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i in range(0, len(specs), a.chunk):
            recs = list(ex.map(e0._simulate_single, specs[i:i + a.chunk]))
            p = sh / f"train_{i // a.chunk:04d}.pt"
            torch.save(e0._pack_split(recs, 32, 32), p); shards.append(p); done += len(recs); del recs
            print(f"[gen] {done}/{len(specs)} traj, {time.perf_counter() - t0:.1f}s", flush=True)
    gen_s = time.perf_counter() - t0
    parts = [torch.load(p, weights_only=False) for p in shards]
    m = {}
    for k, v in parts[0].items():
        if torch.is_tensor(v): m[k] = torch.cat([q[k] for q in parts], dim=0)
        elif isinstance(v, list): m[k] = sum([q[k] for q in parts], [])
        else: m[k] = v
    torch.save(m, out / "train.pt"); del parts, m
    copied = []
    if not a.no_copy:
        for f in ["val.pt", "test_id.pt", "test_ood.pt", "test_res64.pt", "norm_stats.json"]:
            shutil.copy2(Path(a.src) / f, out / f); copied.append(f)
    man = {"dataset": "WarpPhysics Procedural Cloth Corpus v2 (scaled train)", "derived_from": a.src,
           "train_trajectories": len(specs), "frames_per_traj": a.T, "resolution": 32,
           "regime_counts": {"smooth_no_contact": n_a, "static_sphere": n_s, "moving_sphere": n_m},
           "train_seed_range": [a.base_seed, a.base_seed + len(specs) - 1],
           "v1_seed_ranges": {"train": "10000-10179", "val": "20000-20037", "test_id": "30000-30037", "test_ood": "40000-40047", "test_res64": "50000-50011"},
           "solver": {"n_substeps": a.substeps, "n_iters": a.iters}, "copied_byte_identical_from_v1": copied,
           "generation_seconds": gen_s, "workers": a.workers, "script": "scripts/gen_scaled_v2.py"}
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print("DONE", json.dumps(man)[:300])

if __name__ == "__main__":
    main()
