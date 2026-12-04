"""E1: Representation Learning Benchmark — PCA/POD vs Deterministic Spatial AE vs Spatial Gaussian VAE.

Follows sources/warpphysics_execution_spec.md Sections 5.2, 8, 9, 10:
- Exact input: [B, 6, 32, 32] normalized rest-space displacement + velocity
- Exact matched latent dimensionality: 1,024 scalars ([16, 8, 8] grid = 6x compression vs 6,144)
- R0: Exact covariance-eigendecomposition PCA/POD at d in {64, 256, 512, 1024}
- R1: SpatialClothAE ([64, 128, 128], GroupNorm, SiLU)
- R2: SpatialClothVAE (kl_weight=1e-4 warmup, plus kl_weight=1e-3 sensitivity check)
- BF16 neural training on CUDA, FP32 KL & physical metrics, AdamW lr=3e-4, wd=0.01, grad clip 1.0
- Evaluates separately on all / contact / non_contact regimes across val, test_id, test_ood
- Caches frozen posterior means for downstream E3/E4 dynamics and records all rows into
  canonical Qualia table configs/tables.json -> representations.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from warpphysics.data.dataset import (
    NormalizationStats,
    get_collider_frame,
    grid_to_states,
    load_norm_stats,
    load_split,
    states_to_grid,
)
from warpphysics.metrics import compute_frame_metrics
from warpphysics.models.vae import (
    SpatialClothAE,
    SpatialClothVAE,
    compute_active_units,
    count_parameters,
)
from warpphysics.physics.mesh import build_cloth_mesh


def _preload_split_grids(
    data_dir: Path, split: str, norm: NormalizationStats
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Precompute normalized [K*T, 6, H, W] float32 tensor in RAM for ultra-fast GPU training."""
    data = load_split(data_dir, split)
    H, W = int(data["H"]), int(data["W"])
    V = data["V"]  # (K, T, N, 3)
    V_rest = data["V_rest"].unsqueeze(1)  # (K, 1, N, 3)
    Vdot = data["Vdot"]
    x_raw = states_to_grid(V, V_rest, Vdot, H, W)  # (K, T, 6, H, W)
    x_norm = norm.normalize_grid(x_raw).reshape(-1, 6, H, W).contiguous()
    return x_norm, data


@torch.no_grad()
def evaluate_reconstructions(
    x_hat_norm_flat: torch.Tensor,
    data: Dict[str, object],
    norm: NormalizationStats,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Compute mandatory physical metrics separately for all / contact / non_contact regimes."""
    K, T = data["V"].shape[0], data["V"].shape[1]
    H, W = int(data["H"]), int(data["W"])
    x_hat_norm = x_hat_norm_flat.reshape(K, T, 6, H, W).to("cpu", dtype=torch.float32)
    x_hat_raw = norm.denormalize_grid(x_hat_norm)
    V_rest = data["V_rest"]  # (K, N, 3)
    V_hat, Vd_hat = grid_to_states(x_hat_raw, V_rest.unsqueeze(1))  # (K, T, N, 3)

    # Subsample every 3rd frame uniformly across all trajectories for exact fast full-metric eval
    # (exact across all K trajectories: 38 * 60 = 2,280 frames on test_id; 48 * 60 = 2,880 frames on test_ood)
    t_eval = list(range(0, T, 3))
    mesh_h = build_cloth_mesh(H=H, W=W, orientation="horizontal", device=device)
    mesh_v = build_cloth_mesh(H=H, W=W, orientation="vertical", device=device)

    buckets: Dict[str, Dict[str, List[float]]] = {}
    for reg in ("all", "contact", "non_contact"):
        buckets[reg] = {
            "pos_rmse_sq": [],
            "p95": [],
            "max_err": [],
            "vel_rmse_sq": [],
            "strain": [],
            "normal": [],
            "bc": [],
            "pen_rate": [],
            "max_pen": [],
            "low_freq_sq": [],
            "high_freq_sq": [],
        }

    for k in range(K):
        mesh = mesh_h if str(data["orientation"][k]) == "horizontal" else mesh_v
        pinned = data["pinned_mask"][k].to(device)
        for t in t_eval:
            Vp = V_hat[k, t].to(device)
            Vt = data["V"][k, t].to(device)
            Vdp = Vd_hat[k, t].to(device)
            Vdt = data["Vdot"][k, t].to(device)
            col_f = get_collider_frame(data, k, t).to(device)
            m = compute_frame_metrics(Vp, Vt, mesh, Vdp, Vdt, pinned_mask=pinned, collider=col_f)
            is_c = bool(data["has_contact_frame"][k, t].item())
            for reg in ("all", "contact" if is_c else "non_contact"):
                b = buckets[reg]
                b["pos_rmse_sq"].append(m["pos_rmse_mm"] ** 2)
                b["p95"].append(m["p95_pos_err_mm"])
                b["max_err"].append(m["max_pos_err_mm"])
                b["vel_rmse_sq"].append(m["vel_rmse_mms"] ** 2)
                b["strain"].append(m["edge_strain_err"])
                b["normal"].append(m["normal_err_deg"])
                b["bc"].append(m["bc_viol_mm"])
                b["pen_rate"].append(m["penetration_rate_pct"])
                b["max_pen"].append(m["max_penetration_mm"])
                b["low_freq_sq"].append(m["low_freq_rmse_mm"] ** 2)
                b["high_freq_sq"].append(m["high_freq_rmse_mm"] ** 2)

    out = {}
    for reg, b in buckets.items():
        if not b["pos_rmse_sq"]:
            continue
        out[reg] = {
            "pos_rmse_mm": float(math.sqrt(float(np.mean(b["pos_rmse_sq"])))),
            "p95_pos_err_mm": float(np.mean(b["p95"])),
            "max_pos_err_mm": float(np.max(b["max_err"])),
            "vel_rmse_mms": float(math.sqrt(float(np.mean(b["vel_rmse_sq"])))),
            "edge_strain_err": float(np.mean(b["strain"])),
            "normal_err_deg": float(np.mean(b["normal"])),
            "bc_viol_mm": float(np.max(b["bc"])),
            "penetration_rate_pct": float(np.mean(b["pen_rate"])),
            "max_penetration_mm": float(np.max(b["max_pen"])),
            "low_freq_rmse_mm": float(math.sqrt(float(np.mean(b["low_freq_sq"])))),
            "high_freq_rmse_mm": float(math.sqrt(float(np.mean(b["high_freq_sq"])))),
        }
    return out


def run_pca_pod(
    x_train: torch.Tensor,
    eval_splits: Dict[str, Tuple[torch.Tensor, Dict[str, object]]],
    norm: NormalizationStats,
    device: torch.device,
    dims: Tuple[int, ...] = (64, 256, 512, 1024),
    out_dir: Path = Path("artifacts/e1"),
) -> List[Dict[str, object]]:
    """Fit exact PCA/POD via covariance eigendecomposition on normalized train grids."""
    print("\n=== Fitting R0: Exact PCA/POD on train split ===")
    t0 = time.perf_counter()
    X_tr = x_train.reshape(x_train.shape[0], -1).to(torch.float64)  # (N_tr, 6144)
    mean = X_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - mean
    # Compute covariance in chunks or on GPU if available
    cov_dev = device if device.type == "cuda" else torch.device("cpu")
    Xc_d = Xc.to(cov_dev, dtype=torch.float32)
    cov = (Xc_d.T @ Xc_d) / float(Xc_d.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    idx = torch.argsort(eigvals, descending=True)
    eigvals = eigvals[idx].clamp(min=0.0)
    eigvecs = eigvecs[:, idx].to(torch.float32)  # (6144, 6144), columns are PCs
    total_var = float(eigvals.sum().item())
    fit_s = time.perf_counter() - t0
    print(f"PCA eigendecomposition finished in {fit_s:.2f}s (device={cov_dev})")

    max_d = max(dims)
    torch.save(
        {"mean": mean.squeeze(0).float().cpu(), "components": eigvecs[:, :max_d].cpu(), "eigvals": eigvals[:max_d].cpu()},
        out_dir / "pca_pod.pt",
    )

    rows = []
    mean_d = mean.to(device=cov_dev, dtype=torch.float32)
    for d in dims:
        W = eigvecs[:, :d].to(cov_dev)  # (6144, d)
        expl_var = float(eigvals[:d].sum().item() / max(total_var, 1e-12) * 100.0)
        # Benchmark single-frame encode/decode timing on device
        sample_x = x_train[:1].reshape(1, -1).to(cov_dev)
        enc_ts, dec_ts = [], []
        for _ in range(5):
            z_tmp = (sample_x - mean_d) @ W
            _ = z_tmp @ W.T + mean_d
        for _ in range(50):
            if cov_dev.type == "cuda":
                torch.cuda.synchronize(cov_dev)
            te0 = time.perf_counter()
            z_tmp = (sample_x - mean_d) @ W
            if cov_dev.type == "cuda":
                torch.cuda.synchronize(cov_dev)
            te1 = time.perf_counter()
            _ = z_tmp @ W.T + mean_d
            if cov_dev.type == "cuda":
                torch.cuda.synchronize(cov_dev)
            te2 = time.perf_counter()
            enc_ts.append((te1 - te0) * 1000.0)
            dec_ts.append((te2 - te1) * 1000.0)

        for sp_name, (x_sp, sp_data) in eval_splits.items():
            X_sp = x_sp.reshape(x_sp.shape[0], -1).to(cov_dev)
            Z = (X_sp - mean_d) @ W
            X_hat = (Z @ W.T + mean_d).reshape_as(x_sp).cpu()
            res = evaluate_reconstructions(X_hat, sp_data, norm, device=cov_dev)
            for reg, m in res.items():
                rows.append(
                    {
                        "model_name": f"pca_pod_d{d}",
                        "family": "R0_PCA",
                        "latent_dim": int(d),
                        "params": int(6144 * d + 6144),
                        "compression_ratio": float(6144.0 / d),
                        "split": sp_name,
                        "regime_subset": reg,
                        "pos_rmse_mm": m["pos_rmse_mm"],
                        "p95_pos_err_mm": m["p95_pos_err_mm"],
                        "max_pos_err_mm": m["max_pos_err_mm"],
                        "vel_rmse_mms": m["vel_rmse_mms"],
                        "edge_strain_err": m["edge_strain_err"],
                        "normal_err_deg": m["normal_err_deg"],
                        "bc_viol_mm": m["bc_viol_mm"],
                        "penetration_rate_pct": m["penetration_rate_pct"],
                        "max_penetration_mm": m["max_penetration_mm"],
                        "low_freq_rmse_mm": m["low_freq_rmse_mm"],
                        "high_freq_rmse_mm": m["high_freq_rmse_mm"],
                        "kl_div": 0.0,
                        "active_units": int(d),
                        "encode_ms_p50": float(np.percentile(enc_ts, 50)),
                        "decode_ms_p50": float(np.percentile(dec_ts, 50)),
                        "peak_vram_mb": float(
                            torch.cuda.max_memory_allocated(cov_dev) / (1024 ** 2) if cov_dev.type == "cuda" else 0.0
                        ),
                        "gpu_hours": float(fit_s / 3600.0 if cov_dev.type == "cuda" else 0.0),
                        "seed": 0,
                        "notes": f"explained_var={expl_var:.2f}%",
                    }
                )
            r_all = res["all"]
            r_c = res.get("contact", r_all)
            r_nc = res.get("non_contact", r_all)
            print(
                f"  PCA d={d:4d} [{sp_name:8s}] expl_var={expl_var:6.2f}% | "
                f"all={r_all['pos_rmse_mm']:5.2f}mm (p95={r_all['p95_pos_err_mm']:5.2f}) | "
                f"contact={r_c['pos_rmse_mm']:5.2f}mm | non_contact={r_nc['pos_rmse_mm']:5.2f}mm | "
                f"hi_freq={r_all['high_freq_rmse_mm']:5.2f}mm"
            )
    return rows


def train_and_eval_neural_rep(
    model_name: str,
    family: str,
    is_vae: bool,
    kl_weight: float,
    x_train: torch.Tensor,
    x_val: torch.Tensor,
    eval_splits: Dict[str, Tuple[torch.Tensor, Dict[str, object]]],
    norm: NormalizationStats,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
    curve_records: List[Dict[str, object]],
) -> Tuple[nn.Module, List[Dict[str, object]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model: nn.Module = SpatialClothVAE() if is_vae else SpatialClothAE()
    model = model.to(device)
    n_params = count_parameters(model)
    print(f"\n=== Training {model_name} ({family}, params={n_params:,}, kl_w={kl_weight}, seed={seed}) ===")

    train_loader = DataLoader(
        TensorDataset(x_train), batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(TensorDataset(x_val), batch_size=128, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    warmup_epochs = max(1, min(6, epochs // 5))

    best_val_loss = float("inf")
    best_state = None
    t_start = time.perf_counter()

    for ep in tqdm(range(1, epochs + 1), desc=f"Train {model_name}"):
        model.train()
        beta = kl_weight * min(1.0, float(ep) / float(warmup_epochs)) if is_vae else 0.0
        tr_rec_sum, tr_pos_sum, tr_vel_sum, tr_kl_sum, n_b = 0.0, 0.0, 0.0, 0.0, 0

        for (xb,) in train_loader:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb)
            x_hat = out["x_hat"].float()
            xb32 = xb.float()
            pos_mse = F.mse_loss(x_hat[:, :3], xb32[:, :3])
            vel_mse = F.mse_loss(x_hat[:, 3:], xb32[:, 3:])
            rec_loss = pos_mse + 0.5 * vel_mse
            if is_vae:
                kl_mean = out["kl_mean"]  # already FP32
                loss = rec_loss + beta * kl_mean
                tr_kl_sum += float(kl_mean.item())
            else:
                loss = rec_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_rec_sum += float(rec_loss.item())
            tr_pos_sum += float(pos_mse.item())
            tr_vel_sum += float(vel_mse.item())
            n_b += 1

        sched.step()

        # Validation
        model.eval()
        va_rec_sum, va_kl_sum, n_vb = 0.0, 0.0, 0
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(xb, deterministic=True) if is_vae else model(xb)
                x_hat = out["x_hat"].float()
                xb32 = xb.float()
                rec_l = F.mse_loss(x_hat[:, :3], xb32[:, :3]) + 0.5 * F.mse_loss(x_hat[:, 3:], xb32[:, 3:])
                va_rec_sum += float(rec_l.item())
                if is_vae:
                    va_kl_sum += float(out["kl_mean"].item())
                n_vb += 1

        va_rec = va_rec_sum / max(1, n_vb)
        va_kl = va_kl_sum / max(1, n_vb)
        if va_rec < best_val_loss:
            best_val_loss = va_rec
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        curve_records.append(
            {
                "model_name": model_name,
                "epoch": int(ep),
                "train_rec_mse": float(tr_rec_sum / max(1, n_b)),
                "val_rec_mse": float(va_rec),
                "val_kl_mean": float(va_kl),
                "lr": float(sched.get_last_lr()[0]),
            }
        )
        if ep in (1, 10, 20, 30, epochs) or ep % 10 == 0:
            print(
                f"  ep {ep:3d}/{epochs}: tr_rec={tr_rec_sum/n_b:.5f} (pos={tr_pos_sum/n_b:.5f}, vel={tr_vel_sum/n_b:.5f}) "
                f"va_rec={va_rec:.5f} va_kl={va_kl:.4f}"
            )

    train_s = time.perf_counter() - t_start
    gpu_hours = float(train_s / 3600.0 if device.type == "cuda" else 0.0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0)

    model.load_state_dict(best_state)
    model.eval()
    ckpt_path = out_dir / f"{model_name}.pt"
    torch.save(
        {
            "model_name": model_name,
            "family": family,
            "is_vae": is_vae,
            "kl_weight": kl_weight,
            "seed": seed,
            "params": n_params,
            "state_dict": best_state,
            "best_val_rec_mse": best_val_loss,
            "train_seconds": train_s,
        },
        ckpt_path,
    )

    # Synchronized single-frame encode / decode latency profiling
    sample_x = x_val[:1].to(device)
    enc_ts, dec_ts = [], []
    with torch.no_grad():
        for _ in range(10):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_tmp = model.encode_mean(sample_x)
                _ = model.decode(z_tmp)
        for _ in range(100):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_tmp = model.encode_mean(sample_x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _ = model.decode(z_tmp)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            enc_ts.append((t1 - t0) * 1000.0)
            dec_ts.append((t2 - t1) * 1000.0)
    enc_p50 = float(np.percentile(enc_ts, 50))
    dec_p50 = float(np.percentile(dec_ts, 50))

    # Full evaluation across splits + latent diagnostics
    rows = []
    for sp_name, (x_sp, sp_data) in eval_splits.items():
        preds, mus, kls = [], [], []
        with torch.no_grad():
            for i0 in range(0, x_sp.shape[0], 128):
                xb = x_sp[i0 : i0 + 128].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(xb, deterministic=True) if is_vae else model(xb)
                preds.append(out["x_hat"].float().cpu())
                mus.append(out["mu"].float().cpu())
                if is_vae:
                    kls.append(float(out["kl_mean"].item()))
        x_hat_all = torch.cat(preds, dim=0)
        mu_all = torch.cat(mus, dim=0)
        act_scalars, act_channels = compute_active_units(mu_all)
        kl_val = float(np.mean(kls)) if kls else 0.0

        res = evaluate_reconstructions(x_hat_all, sp_data, norm, device=device)
        for reg, m in res.items():
            rows.append(
                {
                    "model_name": model_name,
                    "family": family,
                    "latent_dim": 1024,
                    "params": int(n_params),
                    "compression_ratio": 6.0,
                    "split": sp_name,
                    "regime_subset": reg,
                    "pos_rmse_mm": m["pos_rmse_mm"],
                    "p95_pos_err_mm": m["p95_pos_err_mm"],
                    "max_pos_err_mm": m["max_pos_err_mm"],
                    "vel_rmse_mms": m["vel_rmse_mms"],
                    "edge_strain_err": m["edge_strain_err"],
                    "normal_err_deg": m["normal_err_deg"],
                    "bc_viol_mm": m["bc_viol_mm"],
                    "penetration_rate_pct": m["penetration_rate_pct"],
                    "max_penetration_mm": m["max_penetration_mm"],
                    "low_freq_rmse_mm": m["low_freq_rmse_mm"],
                    "high_freq_rmse_mm": m["high_freq_rmse_mm"],
                    "kl_div": kl_val,
                    "active_units": int(act_scalars),
                    "encode_ms_p50": enc_p50,
                    "decode_ms_p50": dec_p50,
                    "peak_vram_mb": peak_vram_mb,
                    "gpu_hours": gpu_hours,
                    "seed": int(seed),
                    "notes": f"kl_w={kl_weight}; active_ch={act_channels}/16; train_s={train_s:.1f}",
                }
            )
        r_all = res["all"]
        r_c = res.get("contact", r_all)
        r_nc = res.get("non_contact", r_all)
        print(
            f"  {model_name:14s} [{sp_name:8s}] all={r_all['pos_rmse_mm']:5.2f}mm (p95={r_all['p95_pos_err_mm']:5.2f}) | "
            f"contact={r_c['pos_rmse_mm']:5.2f}mm | non_contact={r_nc['pos_rmse_mm']:5.2f}mm | "
            f"hi_freq={r_all['high_freq_rmse_mm']:5.2f}mm | strain={r_all['edge_strain_err']:.4f} | "
            f"KL={kl_val:.3f} | active={act_scalars}/1024 ({act_channels}/16 ch) | "
            f"enc/dec={enc_p50:.2f}/{dec_p50:.2f}ms"
        )
    return model, rows


@torch.no_grad()
def cache_posterior_means(
    model: nn.Module,
    model_tag: str,
    data_dir: Path,
    norm: NormalizationStats,
    device: torch.device,
    out_dir: Path,
) -> None:
    """Cache frozen posterior means [K, T, 16, 8, 8] float16/float32 for downstream dynamics (E3/E4/E6)."""
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for split in ("train", "val", "test_id", "test_ood"):
        x_sp, data = _preload_split_grids(data_dir, split, norm)
        K, T = data["V"].shape[0], data["V"].shape[1]
        mus = []
        for i0 in range(0, x_sp.shape[0], 256):
            xb = x_sp[i0 : i0 + 256].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                mu = model.encode_mean(xb)
            mus.append(mu.float().cpu())
        z_all = torch.cat(mus, dim=0).reshape(K, T, 16, 8, 8)
        save_p = out_dir / f"latents_{model_tag}_{split}.pt"
        torch.save(z_all, save_p)
        print(f"Cached frozen posterior means {save_p} shape={tuple(z_all.shape)}")


async def main_async(args) -> None:
    import qualia

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    print(f"Running E1 on device={device} (CUDA available={torch.cuda.is_available()})")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    data_dir = Path(args.data_dir)
    out_dir = Path("artifacts/e1")
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = load_norm_stats(data_dir)

    x_train, _ = _preload_split_grids(data_dir, "train", norm)
    x_val, val_data = _preload_split_grids(data_dir, "val", norm)
    x_tid, tid_data = _preload_split_grids(data_dir, "test_id", norm)
    x_tood, tood_data = _preload_split_grids(data_dir, "test_ood", norm)
    eval_splits = {
        "val": (x_val, val_data),
        "test_id": (x_tid, tid_data),
        "test_ood": (x_tood, tood_data),
    }

    all_rows: List[Dict[str, object]] = []
    curve_records: List[Dict[str, object]] = []

    # R0: PCA/POD
    pca_rows = run_pca_pod(x_train, eval_splits, norm, device, dims=(64, 256, 512, 1024), out_dir=out_dir)
    all_rows.extend(pca_rows)

    # R1: Deterministic Spatial AE
    ae_model, ae_rows = train_and_eval_neural_rep(
        model_name="spatial_ae",
        family="R1_AE",
        is_vae=False,
        kl_weight=0.0,
        x_train=x_train,
        x_val=x_val,
        eval_splits=eval_splits,
        norm=norm,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out_dir=out_dir,
        curve_records=curve_records,
    )
    all_rows.extend(ae_rows)

    # R2: Spatial Gaussian VAE (kl_weight=1e-4 default per spec)
    vae_1e4, vae_1e4_rows = train_and_eval_neural_rep(
        model_name="spatial_vae_kl1e-4",
        family="R2_VAE",
        is_vae=True,
        kl_weight=1e-4,
        x_train=x_train,
        x_val=x_val,
        eval_splits=eval_splits,
        norm=norm,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out_dir=out_dir,
        curve_records=curve_records,
    )
    all_rows.extend(vae_1e4_rows)

    # R2b: Spatial Gaussian VAE (kl_weight=1e-3 sensitivity check for posterior smoothness vs detail)
    vae_1e3, vae_1e3_rows = train_and_eval_neural_rep(
        model_name="spatial_vae_kl1e-3",
        family="R2_VAE",
        is_vae=True,
        kl_weight=1e-3,
        x_train=x_train,
        x_val=x_val,
        eval_splits=eval_splits,
        norm=norm,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out_dir=out_dir,
        curve_records=curve_records,
    )
    all_rows.extend(vae_1e3_rows)

    # Cache frozen posterior means for both AE and best VAE so E3/E4 can compare cleanly
    cache_posterior_means(vae_1e4, "spatial_vae_kl1e-4", data_dir, norm, device, out_dir)
    cache_posterior_means(ae_model, "spatial_ae", data_dir, norm, device, out_dir)

    # Write results to canonical Qualia table + training curves table
    tables_cfg = json.loads(Path("configs/tables.json").read_text())
    rep_tbl = qualia.table(table_id=tables_cfg["representations"]["table_id"])
    row_ids = [
        f"E1:{r['model_name']}:{r['split']}:{r['regime_subset']}:s{r['seed']}" for r in all_rows
    ]
    receipt = await rep_tbl.write(all_rows, row_ids=row_ids)
    print("Wrote E1 rows to canonical representations table:", receipt)

    curve_tbl = qualia.table("warpphysics-e1-curves", title="E1 AE and VAE training curves")
    c_ids = [f"{r['model_name']}:ep{r['epoch']}" for r in curve_records]
    c_rec = await curve_tbl.write(curve_records, row_ids=c_ids)
    print("Wrote E1 training curves:", c_rec)

    (out_dir / "e1_results.json").write_text(json.dumps(all_rows, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/cloth_v1")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
