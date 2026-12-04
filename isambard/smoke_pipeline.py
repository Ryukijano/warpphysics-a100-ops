"""End-to-end smoke test of the Phase 2 pipeline on tiny data. Produces no reportable numbers.

Steps, all inside --workdir:
  1. simulate a tiny cloth dataset with the real generator (train 6, val 4, test_id 30, test_ood 30
     trajectories of 80 frames; test splits need >= 29 trajectories and > 73 frames because
     run_phase2_dynamics_big2.py hard-codes its demo trajectories);
  2. save randomly initialised absolute and residual VAEs in the checkpoint format the scripts read;
  3. isambard/rebuild_latent_caches.py on that data;
  4. run_phase2_dynamics_big2.py --stage d0_d3 for D3 and D0 with tiny widths and 1 epoch per stage;
  5. the same again with --init-1step pointing at step 4's 1-step checkpoints, checking that only
     the 2-step and 4-step stages run and that resume_1step.json is written.
Exit code 0 means every step ran and every expected file exists.

Usage (repository root): python isambard/smoke_pipeline.py --workdir /tmp/wp_smoke [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_e0_convergence_and_dataset as e0  # noqa: E402
import run_phase2_residual_reps as rr  # noqa: E402
from warpphysics.data.dataset import NormalizationStats  # noqa: E402
from warpphysics.models.vae import SpatialClothVAE  # noqa: E402

T = 80
TINY = ["--d-model", "64", "--n-layers", "2", "--n-heads", "4", "--cnn-base-ch", "16",
        "--epochs-d0", "1", "--rec-epochs-d0", "1", "--epochs-tf", "1", "--rec-epochs-d3", "1",
        "--batch-mult", "0.25"]


def specs(base_seed: int, n: int, ood: bool):
    regimes = ["smooth_no_contact", "static_sphere", "moving_sphere"]
    oods = ["ood_material", "ood_wind", "ood_boundary", "ood_collider"]
    return [(base_seed + i, regimes[i % 3], 32, 32, T, oods[i % 4] if ood else None, 6, 8) for i in range(n)]


def make_dataset(data: Path, workers: int) -> None:
    data.mkdir(parents=True, exist_ok=True)
    plan = {"train": specs(910000, 6, False), "val": specs(920000, 4, False),
            "test_id": specs(930000, 30, False), "test_ood": specs(940000, 30, True)}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for split, sp in plan.items():
            t0 = time.time()
            packed = e0._pack_split(list(ex.map(e0._simulate_single, sp)), 32, 32)
            torch.save(packed, data / f"{split}.pt")
            print(f"[data] {split}: K={len(sp)} T={T} {time.time() - t0:.0f}s", flush=True)
            if split == "train":
                disp = packed["V"] - packed["V_rest"].unsqueeze(1)
                vel, mat = packed["Vdot"], packed["material_params"]
                stats = NormalizationStats(
                    disp_mean=disp.mean(dim=(0, 1, 2)), disp_std=disp.std(dim=(0, 1, 2)).clamp(min=1e-5),
                    vel_mean=vel.mean(dim=(0, 1, 2)), vel_std=vel.std(dim=(0, 1, 2)).clamp(min=1e-5),
                    mat_mean=mat.mean(dim=0), mat_std=mat.std(dim=0).clamp(min=1e-5),
                    wind_std=float(packed["wind"].std().clamp(min=0.5).item()),
                )
                (data / "norm_stats.json").write_text(json.dumps(stats.to_dict(), indent=2) + "\n")
                r_raw, _, _ = rr.compute_one_step_residuals(packed)
                res_norm = rr.fit_residual_norm(r_raw)
    (data / "manifest.json").write_text(json.dumps({"dataset": "smoke (not for results)", "T": T}) + "\n")
    return res_norm


def make_vaes(ckpt: Path, res_norm) -> tuple[Path, Path]:
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    a = SpatialClothVAE(in_channels=6, latent_channels=16, channels=(64, 128, 128))
    r = SpatialClothVAE(in_channels=6, latent_channels=16, channels=(64, 128, 128))
    pa, pr = ckpt / "spatial_vae_kl1e-4.pt", ckpt / "resid_vae_8x8x16.pt"
    torch.save({"model_name": "spatial_vae_kl1e-4", "latent_channels": 16, "state_dict": a.state_dict()}, pa)
    torch.save({"model_name": "resid_vae_8x8x16", "latent_channels": 16, "state_dict": r.state_dict(),
                "res_norm": res_norm.to_dict()}, pr)
    return pa, pr


def run(cmd, env):
    print("[run]", " ".join(map(str, cmd)), flush=True)
    t0 = time.time()
    subprocess.run(list(map(str, cmd)), cwd=ROOT, env=env, check=True)
    print(f"[run] ok in {time.time() - t0:.0f}s", flush=True)


def expect(paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit("MISSING: " + ", ".join(missing))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    w = Path(a.workdir).resolve()
    data, ck, cache = w / "data", w / "vae_ckpt", w / "cache"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT / "warp_ops" / "shim")])
    env["WARPPHYSICS_QUALIA_DIR"] = str(w / "qualia_rows")
    py = sys.executable

    res_norm = make_dataset(data, a.workers)
    pa, pr = make_vaes(ck, res_norm)
    run([py, "isambard/rebuild_latent_caches.py", "--data-dir", data, "--abs-vae-ckpt", pa, "--res-vae-ckpt", pr,
         "--out-abs", cache / "abs", "--out-res", cache / "res", "--device", a.device], env)
    common = ["scripts/run_phase2_dynamics_big2.py", "--stage", "d0_d3", "--data-dir", data,
              "--abs-cache", cache / "abs", "--res-cache", cache / "res",
              "--abs-vae-ckpt", cache / "abs" / pa.name, "--res-vae-ckpt", cache / "res" / pr.name,
              "--device", a.device, *TINY]
    first = {"d3": "D3_ded_resid_tf_1step", "d0": "D0_cnn_1step_tf"}
    later = {"d3": ["D3_ded_resid_tf_2step_rec", "D3_ded_resid_tf_4step_rec_noise"],
             "d0": ["D0_cnn_2step_rec", "D0_cnn_4step_rec_noise"]}
    for only in ("d3", "d0"):
        e = dict(env, ONLY=only)
        full, resumed = w / f"full_{only}", w / f"resumed_{only}"
        run([py, *common, "--out-dir", full], e)
        expect([full / f"{t}_s42.pt" for t in [first[only], *later[only]]])
        run([py, *common, "--out-dir", resumed, "--init-1step", full / f"{first[only]}_s42.pt"], e)
        expect([resumed / f"{t}_s42.pt" for t in later[only]] + [resumed / "resume_1step.json"])
        if (resumed / f"{first[only]}_s42.pt").exists():
            raise SystemExit(f"resumed_{only} retrained the 1-step stage")
        if (resumed / f"eval_{first[only]}_s42.json").exists():
            raise SystemExit(f"resumed_{only} re-evaluated the 1-step stage")
    print("SMOKE PASS (pipeline mechanics only; numbers from this run mean nothing)")


if __name__ == "__main__":
    main()
