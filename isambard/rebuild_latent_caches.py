"""Rebuild the frozen-VAE latent caches that run_phase2_dynamics_big2.py loads, for every split.

Why this exists: the latent caches were not uploaded to Hugging Face (only the VAE and dynamics
checkpoints were), and warp_ops/gen_v2_latents.py writes only part of what a v2 run reads (the v2
residual latents for the train split, nothing for val, and no VAE checkpoint copies). This script
encodes all four splits of one dataset with given, already trained VAEs. It trains nothing.

Writes, for data dir D and VAE tags A (absolute) and R (residual):
  <out-abs>/latents_<A>_{train,val,test_id,test_ood}.pt        (K, T,   16, 8, 8)  float32
  <out-res>/res_latents_<R>_{train,val,test_id,test_ood}.pt    (K, T-1, C,  8, 8)  float32
  copies of both VAE checkpoints into <out-abs> and <out-res>   (so --abs-vae-ckpt/--res-vae-ckpt can point there)
  <out-res>/latent_cache_manifest.json                          (inputs, shapes, sha256 of every file)

Encoding follows the original code paths: run_e1_representations.cache_posterior_means for the
absolute latents, and run_phase2_residual_reps.compute_one_step_residuals + the residual VAE's stored
res_norm + bf16 autocast posterior means for the residual latents (as in cache_residual_latents and
gen_v2_latents.py). bf16 autocast makes results depend slightly on hardware; use --check-against to
measure the difference to an older cache when one is available.

Usage (repository root, PYTHONPATH=src:warp_ops/shim):
  python isambard/rebuild_latent_caches.py --data-dir data/cloth_v1 \
      --abs-vae-ckpt ckpt/e1/spatial_vae_kl1e-4.pt --res-vae-ckpt ckpt/phase2_reps/resid_vae_8x8x16.pt \
      --out-abs artifacts/e1 --out-res artifacts/phase2_reps
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_e1_representations as e1  # noqa: E402
import run_phase2_residual_reps as rr  # noqa: E402
from warpphysics.data.dataset import NormalizationStats, load_norm_stats, load_split  # noqa: E402
from warpphysics.models.vae import SpatialClothVAE  # noqa: E402

SPLITS = ("train", "val", "test_id", "test_ood")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_vae(path: Path, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ch = int(ck.get("latent_channels", 16))
    m = SpatialClothVAE(in_channels=6, latent_channels=ch, channels=(64, 128, 128)).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def slice_traj(d: dict, i: int, j: int, K: int) -> dict:
    out = {}
    for k, v in d.items():
        out[k] = v[i:j] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == K else v
    return out


@torch.no_grad()
def residual_latents(res_vae, res_norm: NormalizationStats, data_dir: Path, split: str, device, chunk: int):
    d = load_split(data_dir, split)
    K, T = d["V"].shape[0], d["V"].shape[1]
    H, W = int(d["H"]), int(d["W"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    zs = []
    for i in range(0, K, chunk):
        j = min(i + chunk, K)
        r_raw, _, _ = rr.compute_one_step_residuals(slice_traj(d, i, j, K))
        rn = res_norm.normalize_grid(r_raw).reshape(-1, 6, H, W).contiguous()
        mus = []
        for b0 in range(0, rn.shape[0], 256):
            xb = rn[b0 : b0 + 256].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                mus.append(res_vae.encode_mean(xb).float().cpu())
        zs.append(torch.cat(mus).reshape(j - i, T - 1, res_vae.latent_channels, 8, 8))
    return torch.cat(zs)


def compare(new_p: Path, old_dir: Path) -> dict:
    old_p = old_dir / new_p.name
    if not old_p.exists():
        return {"file": new_p.name, "status": "no reference file"}
    a = torch.load(new_p, weights_only=False).float()
    b = torch.load(old_p, weights_only=False).float()
    if a.shape != b.shape:
        return {"file": new_p.name, "status": "shape differs", "new": list(a.shape), "old": list(b.shape)}
    diff = (a - b).abs()
    return {"file": new_p.name, "max_abs_diff": diff.max().item(), "mean_abs_diff": diff.mean().item(),
            "ref_std": b.std().item()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--abs-vae-ckpt", required=True)
    ap.add_argument("--res-vae-ckpt", required=True)
    ap.add_argument("--out-abs", required=True)
    ap.add_argument("--out-res", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--chunk", type=int, default=100, help="trajectories per residual chunk (memory only)")
    ap.add_argument("--check-against", nargs=2, metavar=("OLD_ABS_DIR", "OLD_RES_DIR"),
                    help="report max/mean abs difference to an existing cache with the same file names")
    a = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    data_dir, out_abs, out_res = Path(a.data_dir), Path(a.out_abs), Path(a.out_res)
    abs_ck_p, res_ck_p = Path(a.abs_vae_ckpt), Path(a.res_vae_ckpt)
    out_abs.mkdir(parents=True, exist_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    abs_vae, abs_ck = load_vae(abs_ck_p, device)
    res_vae, res_ck = load_vae(res_ck_p, device)
    abs_tag = str(abs_ck.get("model_name", abs_ck_p.stem))
    res_tag = str(res_ck.get("model_name", res_ck_p.stem))
    res_norm = NormalizationStats.from_dict(res_ck["res_norm"])
    print(f"device={device} abs_tag={abs_tag} res_tag={res_tag} data={data_dir}", flush=True)

    # Absolute latents: original function, all four splits, dataset norm stats (as big2 and gen_v2_latents use)
    e1.cache_posterior_means(abs_vae, abs_tag, data_dir, load_norm_stats(data_dir), device, out_abs)

    written = [out_abs / f"latents_{abs_tag}_{sp}.pt" for sp in SPLITS]
    for sp in SPLITS:
        z = residual_latents(res_vae, res_norm, data_dir, sp, device, a.chunk)
        p = out_res / f"res_latents_{res_tag}_{sp}.pt"
        torch.save(z, p)
        written.append(p)
        print(f"Cached residual latents {p} shape={tuple(z.shape)} t={time.time() - t0:.0f}s", flush=True)

    for src, dst_dir in ((abs_ck_p, out_abs), (res_ck_p, out_res)):
        dst = dst_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    manifest = {
        "script": "isambard/rebuild_latent_caches.py",
        "data_dir": str(data_dir),
        "data_manifest_sha256": sha256(data_dir / "manifest.json") if (data_dir / "manifest.json").exists() else None,
        "split_sha256": {sp: sha256(data_dir / f"{sp}.pt") for sp in SPLITS},
        "abs_vae": {"path": str(abs_ck_p), "sha256": sha256(abs_ck_p), "tag": abs_tag},
        "res_vae": {"path": str(res_ck_p), "sha256": sha256(res_ck_p), "tag": res_tag},
        "device": str(device),
        "torch": torch.__version__,
        "bf16_autocast": bool(device.type == "cuda" and torch.cuda.is_bf16_supported()),
        "outputs": {str(p): {"sha256": sha256(p), "shape": list(torch.load(p, weights_only=False).shape)} for p in written},
        "seconds": time.time() - t0,
    }
    if a.check_against:
        old_abs, old_res = map(Path, a.check_against)
        manifest["check_against"] = [compare(p, old_abs if p.parent == out_abs else old_res) for p in written]
        for row in manifest["check_against"]:
            print("CHECK", json.dumps(row), flush=True)
    (out_res / "latent_cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE {len(written)} cache files in {time.time() - t0:.0f}s; manifest {out_res / 'latent_cache_manifest.json'}")


if __name__ == "__main__":
    main()
