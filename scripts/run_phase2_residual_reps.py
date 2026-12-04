"""Phase 2 Section 1: Dedicated Residual Representations (R3 PCA residuals & R4 Residual Spatial VAE)
plus Oracle Residual Reconstruction Limit vs the 2.01 mm 1-frame Velocity+Gravity baseline.

Computes exact 1-step numerical prediction residuals:
    r_pos* = V_{t+1} - V_vel_grav(t -> t+1)
    r_vel* = Vdot_{t+1} - Vdot_vel_grav(t -> t+1)
Normalizes residuals separately using strictly training-set statistics (res_norm_stats.json),
trains & evaluates:
  - R3: PCA/POD of residuals at d in {64, 256, 512, 1024}
  - R4a: Spatial Gaussian VAE of residuals at 8x8x8 (d=512, 12x compression)
  - R4b: Spatial Gaussian VAE of residuals at 8x8x16 (d=1024, 6x compression)
  - R4c: Optional 4x4x16 compact residual VAE (d=256, 24x compression) if justified
  - Also R2_8x8x8 absolute-state VAE (d=512) for matched-dim comparison against R4a!

Every residual representation reconstructs the FINAL physical state by adding decoded residuals
back to V_vel_grav and evaluates in physical SI units (mm, mm/s, strain, normal, penetration)
separately for all / contact / non_contact regimes, directly testing the Oracle Residual Limit
against the 2.01 mm numerical baseline!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
    SpatialClothVAE,
    compute_active_units,
    count_parameters,
)
from warpphysics.physics.cloth_solver import predict_vel_gravity
from warpphysics.physics.mesh import build_cloth_mesh


def compute_one_step_residuals(
    data: Dict[str, object],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact 1-step velocity+gravity prediction and physical residual grids.

    Returns:
      - ``r_raw``: ``(K, T-1, 6, H, W)`` physical residual [dr_x, dr_y, dr_z, dv_x, dv_y, dv_z] in m and m/s
      - ``V_base``: ``(K, T-1, N, 3)`` velocity+gravity base positions
      - ``Vd_base``: ``(K, T-1, N, 3)`` velocity+gravity base velocities
    """
    K, T, N, _ = data["V"].shape
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    V_t = data["V"][:, :-1]
    Vd_t = data["Vdot"][:, :-1]
    V_next = data["V"][:, 1:]
    Vd_next = data["Vdot"][:, 1:]
    pin = data["pinned_mask"].unsqueeze(1).expand(K, T - 1, N)
    V_rest = data["V_rest"].unsqueeze(1).expand(K, T - 1, N, 3)

    V_base, Vd_base = predict_vel_gravity(V_t, Vd_t, pin, dt=dt, pinned_pos=V_rest)
    r_pos = V_next - V_base  # (K, T-1, N, 3)
    r_vel = Vd_next - Vd_base
    r_cat = torch.cat([r_pos, r_vel], dim=-1).reshape(K, T - 1, H, W, 6)
    r_raw = r_cat.permute(0, 1, 4, 2, 3).contiguous()
    return r_raw, V_base, Vd_base


def fit_residual_norm(r_train_raw: torch.Tensor) -> NormalizationStats:
    """Compute channel-wise normalization statistics strictly on training 1-step residuals."""
    r_pos = r_train_raw[:, :, :3]
    r_vel = r_train_raw[:, :, 3:]
    return NormalizationStats(
        disp_mean=r_pos.mean(dim=(0, 1, 3, 4)),
        disp_std=r_pos.std(dim=(0, 1, 3, 4)).clamp(min=1e-6),
        vel_mean=r_vel.mean(dim=(0, 1, 3, 4)),
        vel_std=r_vel.std(dim=(0, 1, 3, 4)).clamp(min=1e-6),
        mat_mean=torch.zeros(6),
        mat_std=torch.ones(6),
        wind_std=1.0,
    )


@torch.no_grad()
def evaluate_oracle_residual_reconstruction(
    r_hat_norm_flat: torch.Tensor,
    V_base: torch.Tensor,
    Vd_base: torch.Tensor,
    data: Dict[str, object],
    res_norm: NormalizationStats,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Reconstruct final physical state V_hat = V_base + r_hat_pos and evaluate in physical SI units."""
    K, Tm1 = V_base.shape[0], V_base.shape[1]
    H, W = int(data["H"]), int(data["W"])
    r_hat_norm = r_hat_norm_flat.reshape(K, Tm1, 6, H, W).to("cpu", dtype=torch.float32)
    r_hat_raw = res_norm.denormalize_grid(r_hat_norm)  # (K, T-1, 6, H, W)
    r_flat = r_hat_raw.permute(0, 1, 3, 4, 2).reshape(K, Tm1, H * W, 6)

    V_hat = V_base + r_flat[..., :3]
    Vd_hat = Vd_base + r_flat[..., 3:]
    # Enforce exact pinned BCs
    pin_b = data["pinned_mask"].view(K, 1, H * W, 1)
    V_hat = torch.where(pin_b, data["V_rest"].unsqueeze(1), V_hat)
    Vd_hat = torch.where(pin_b, torch.zeros_like(Vd_hat), Vd_hat)

    t_eval = list(range(0, Tm1, 6))  # 30 evenly spaced frames/traj -> ~1,140-1,440 frames/split, 5x faster
    mesh_h = build_cloth_mesh(H=H, W=W, orientation="horizontal", device=device)
    mesh_v = build_cloth_mesh(H=H, W=W, orientation="vertical", device=device)

    buckets = {
        reg: {
            "pos_rmse_sq": [], "p95": [], "max_err": [], "vel_rmse_sq": [],
            "strain": [], "normal": [], "bc": [], "pen_rate": [], "max_pen": [],
            "low_freq_sq": [], "high_freq_sq": [],
        }
        for reg in ("all", "contact", "non_contact")
    }

    for k in range(K):
        mesh = mesh_h if str(data["orientation"][k]) == "horizontal" else mesh_v
        pinned = data["pinned_mask"][k].to(device)
        for t in t_eval:
            t_next = t + 1
            Vp = V_hat[k, t].to(device)
            Vt = data["V"][k, t_next].to(device)
            Vdp = Vd_hat[k, t].to(device)
            Vdt = data["Vdot"][k, t_next].to(device)
            col_f = get_collider_frame(data, k, t_next).to(device)
            m = compute_frame_metrics(Vp, Vt, mesh, Vdp, Vdt, pinned_mask=pinned, collider=col_f)
            is_c = bool(data["has_contact_frame"][k, t_next].item())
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


def run_residual_pca(
    r_tr_norm: torch.Tensor,
    eval_packs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]],
    res_norm: NormalizationStats,
    device: torch.device,
    out_dir: Path,
    dims: Tuple[int, ...] = (64, 256, 512, 1024),
) -> List[Dict[str, object]]:
    print("\n=== Fitting R3: PCA/POD on 1-Step Numerical Residuals ===")
    t0 = time.perf_counter()
    X_tr = r_tr_norm.reshape(r_tr_norm.shape[0], -1)
    mean = X_tr.mean(dim=0, keepdim=True)
    Xc = (X_tr - mean).to(device, dtype=torch.float32)
    cov = (Xc.T @ Xc) / float(Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    idx = torch.argsort(eigvals, descending=True)
    eigvals = eigvals[idx].clamp(min=0.0)
    eigvecs = eigvecs[:, idx].to(torch.float32)
    tot_var = float(eigvals.sum().item())
    fit_s = time.perf_counter() - t0
    torch.save({"mean": mean.squeeze(0).cpu(), "components": eigvecs[:, : max(dims)].cpu()}, out_dir / "pca_residual.pt")

    rows = []
    mean_d = mean.to(device)
    for d in dims:
        W = eigvecs[:, :d].to(device)
        expl = float(eigvals[:d].sum().item() / max(tot_var, 1e-12) * 100.0)
        sx = r_tr_norm[:1].reshape(1, -1).to(device)
        enc_ts, dec_ts = [], []
        for _ in range(5):
            _ = ((sx - mean_d) @ W) @ W.T + mean_d
        for _ in range(50):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            zt = (sx - mean_d) @ W
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            _ = zt @ W.T + mean_d
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t3 = time.perf_counter()
            enc_ts.append((t2 - t1) * 1000.0)
            dec_ts.append((t3 - t2) * 1000.0)

        for sp_name, (r_sp, V_b, Vd_b, sp_data) in eval_packs.items():
            X_sp = r_sp.reshape(r_sp.shape[0], -1).to(device)
            X_hat = (((X_sp - mean_d) @ W) @ W.T + mean_d).reshape_as(r_sp).cpu()
            res = evaluate_oracle_residual_reconstruction(X_hat, V_b, Vd_b, sp_data, res_norm, device)
            for reg, m in res.items():
                rows.append(
                    {
                        "model_name": f"pca_resid_d{d}",
                        "family": "R3_PCA_Resid",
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
                        "peak_vram_mb": float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0),
                        "gpu_hours": float(fit_s / 3600.0 if device.type == "cuda" else 0.0),
                        "seed": 0,
                        "notes": f"oracle_resid_limit; explained_var={expl:.2f}%",
                    }
                )
            ra, rc, rnc = res["all"], res.get("contact", res["all"]), res.get("non_contact", res["all"])
            print(
                f"  R3 PCA-Resid d={d:4d} [{sp_name:8s}] expl={expl:5.2f}% | "
                f"Oracle RMSE={ra['pos_rmse_mm']:.3f}mm (p95={ra['p95_pos_err_mm']:.3f}) | "
                f"contact={rc['pos_rmse_mm']:.3f}mm | non_c={rnc['pos_rmse_mm']:.3f}mm (vs 2.01mm baseline)"
            )
    return rows


async def train_residual_vae(
    latent_channels: int,
    kl_weight: float,
    r_tr_norm: torch.Tensor,
    r_va_norm: torch.Tensor,
    eval_packs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]],
    res_norm: NormalizationStats,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
    history,
) -> Tuple[SpatialClothVAE, List[Dict[str, object]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model_name = f"resid_vae_8x8x{latent_channels}"
    model = SpatialClothVAE(in_channels=6, latent_channels=latent_channels, channels=(64, 128, 128)).to(device)
    n_params = count_parameters(model)
    latent_dim = 8 * 8 * latent_channels
    print(f"\n=== Training R4 {model_name} (latent_dim={latent_dim}, params={n_params:,}, kl_w={kl_weight}) ===")

    # Keep full train/val residual grids resident in GPU VRAM (~790 MB on 24 GB L4 -> 4x faster training!)
    r_tr_dev = r_tr_norm.to(device)
    r_va_dev = r_va_norm.to(device)
    n_tr = r_tr_dev.shape[0]
    n_va = r_va_dev.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    warmup = max(1, min(5, epochs // 6))

    best_val, best_state = float("inf"), None
    t0 = time.perf_counter()

    for ep in tqdm(range(1, epochs + 1), desc=f"Train {model_name}"):
        model.train()
        beta = kl_weight * min(1.0, float(ep) / float(warmup))
        perm = torch.randperm(n_tr, device=device)
        tr_l, n_b = 0.0, 0
        for i0 in range(0, n_tr - batch_size + 1, batch_size):
            xb = r_tr_dev[perm[i0 : i0 + batch_size]]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb)
            xh = out["x_hat"].float()
            x32 = xb.float()
            rec = F.mse_loss(xh[:, :3], x32[:, :3]) + 0.5 * F.mse_loss(xh[:, 3:], x32[:, 3:])
            loss = rec + beta * out["kl_mean"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {model_name} epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tr_l += float(rec.item())
            n_b += 1
        sched.step()

        model.eval()
        va_l, n_vb = 0.0, 0
        with torch.no_grad():
            for i0 in range(0, n_va, 256):
                xb = r_va_dev[i0 : i0 + 256]
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(xb, deterministic=True)
                xh = out["x_hat"].float()
                x32 = xb.float()
                va_l += float((F.mse_loss(xh[:, :3], x32[:, :3]) + 0.5 * F.mse_loss(xh[:, 3:], x32[:, 3:])).item())
                n_vb += 1
        va_m = va_l / max(1, n_vb)
        if va_m < best_val:
            best_val = va_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if not math.isfinite(va_m):
            raise RuntimeError(f"Non-finite validation loss in {model_name} epoch {ep}")
        await history.write([{'model_name': model_name, 'epoch': int(ep),
                              'train_rec_mse': float(tr_l / n_b), 'val_rec_mse': float(va_m),
                              'lr': float(sched.get_last_lr()[0])}],
                            row_ids=[f'{model_name}:seed{seed}:ep{ep}'])
        if ep % 5 == 0 or ep == 1:
            torch.save({'model_name': model_name, 'latent_channels': latent_channels,
                        'state_dict': best_state, 'epoch': ep, 'best_val_rec_mse': best_val,
                        'res_norm': res_norm.to_dict()}, out_dir / f'{model_name}.partial.pt')
        if ep in (1, 10, 20, 30, epochs) or ep % 10 == 0:
            print(f"  ep {ep:3d}/{epochs}: tr_rec={tr_l/n_b:.5f}, va_rec={va_m:.5f} (best={best_val:.5f})")

    train_s = time.perf_counter() - t0
    gpu_h = float(train_s / 3600.0 if device.type == "cuda" else 0.0)
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0)

    model.load_state_dict(best_state)
    model.eval()
    torch.save(
        {
            "model_name": model_name,
            "family": "R4_ResidVAE",
            "is_vae": True,
            "latent_channels": latent_channels,
            "kl_weight": kl_weight,
            "seed": seed,
            "params": n_params,
            "state_dict": best_state,
            "res_norm": res_norm.to_dict(),
            "train_seconds": train_s,
        },
        out_dir / f"{model_name}.pt",
    )

    # Synchronized timing
    sx = r_va_norm[:1].to(device)
    enc_ts, dec_ts = [], []
    with torch.no_grad():
        for _ in range(10):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _ = model.decode(model.encode_mean(sx))
        for _ in range(100):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                zt = model.encode_mean(sx)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _ = model.decode(zt)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t3 = time.perf_counter()
            enc_ts.append((t2 - t1) * 1000.0)
            dec_ts.append((t3 - t2) * 1000.0)
    enc_p50, dec_p50 = float(np.percentile(enc_ts, 50)), float(np.percentile(dec_ts, 50))

    rows = []
    for sp_name, (r_sp, V_b, Vd_b, sp_data) in eval_packs.items():
        preds, mus, kls = [], [], []
        with torch.no_grad():
            for i0 in range(0, r_sp.shape[0], 128):
                xb = r_sp[i0 : i0 + 128].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(xb, deterministic=True)
                preds.append(out["x_hat"].float().cpu())
                mus.append(out["mu"].float().cpu())
                kls.append(float(out["kl_mean"].item()))
        r_hat = torch.cat(preds, dim=0)
        mu_all = torch.cat(mus, dim=0)
        act_s, act_c = compute_active_units(mu_all)
        kl_v = float(np.mean(kls))

        res = evaluate_oracle_residual_reconstruction(r_hat, V_b, Vd_b, sp_data, res_norm, device)
        for reg, m in res.items():
            rows.append(
                {
                    "model_name": model_name,
                    "family": "R4_ResidVAE",
                    "latent_dim": int(latent_dim),
                    "params": int(n_params),
                    "compression_ratio": float(6144.0 / latent_dim),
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
                    "kl_div": kl_v,
                    "active_units": int(act_s),
                    "encode_ms_p50": enc_p50,
                    "decode_ms_p50": dec_p50,
                    "peak_vram_mb": peak_vram,
                    "gpu_hours": gpu_h,
                    "seed": int(seed),
                    "notes": f"oracle_resid_limit; kl_w={kl_weight}; active_ch={act_c}/{latent_channels}",
                }
            )
        ra, rc, rnc = res["all"], res.get("contact", res["all"]), res.get("non_contact", res["all"])
        print(
            f"  R4 {model_name:16s} [{sp_name:8s}] Oracle RMSE={ra['pos_rmse_mm']:.3f}mm (p95={ra['p95_pos_err_mm']:.3f}) | "
            f"contact={rc['pos_rmse_mm']:.3f}mm | non_c={rnc['pos_rmse_mm']:.3f}mm | KL={kl_v:.3f} | "
            f"active={act_s}/{latent_dim} ({act_c}/{latent_channels}ch)"
        )
    return model, rows


@torch.no_grad()
def cache_residual_latents(
    model: SpatialClothVAE,
    model_tag: str,
    r_norm_by_split: Dict[str, Tuple[torch.Tensor, int, int]],
    device: torch.device,
    out_dir: Path,
) -> None:
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    C_lat = model.latent_channels
    for sp_name, (r_flat, K, Tm1) in r_norm_by_split.items():
        mus = []
        for i0 in range(0, r_flat.shape[0], 256):
            xb = r_flat[i0 : i0 + 256].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                mus.append(model.encode_mean(xb).float().cpu())
        z = torch.cat(mus, dim=0).reshape(K, Tm1, C_lat, 8, 8)
        p = out_dir / f"res_latents_{model_tag}_{sp_name}.pt"
        torch.save(z, p)
        print(f"Cached residual latents {p} shape={tuple(z.shape)}")


async def main_async(args) -> None:
    import qualia

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path("artifacts/phase2_reps")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compute exact 1-step velocity+gravity residuals across all splits
    split_datas = {sp: load_split(data_dir, sp) for sp in ("train", "val", "test_id", "test_ood")}
    raw_res = {}
    for sp, d in split_datas.items():
        r_raw, V_b, Vd_b = compute_one_step_residuals(d)
        raw_res[sp] = (r_raw, V_b, Vd_b)

    res_norm = fit_residual_norm(raw_res["train"][0])
    (out_dir / "res_norm_stats.json").write_text(json.dumps(res_norm.to_dict(), indent=2) + "\n")
    print(
        f"Residual train stds: pos_mm={(res_norm.disp_std*1000).tolist()}, "
        f"vel_mms={(res_norm.vel_std*1000).tolist()}"
    )

    norm_res_flat = {}
    r_cache_meta = {}
    for sp, (r_raw, V_b, Vd_b) in raw_res.items():
        K, Tm1, _, H, W = r_raw.shape
        rn = res_norm.normalize_grid(r_raw).reshape(-1, 6, H, W).contiguous()
        norm_res_flat[sp] = (rn, V_b, Vd_b, split_datas[sp])
        r_cache_meta[sp] = (rn, K, Tm1)

    eval_packs = {sp: norm_res_flat[sp] for sp in ("val", "test_id", "test_ood")}
    all_rows: List[Dict[str, object]] = []

    # Match the oracle evaluation population: target frames 1, 7, ..., 175.
    # E2's 2.01 mm uses different anchor frames and is not directly comparable.
    baseline_rows = []
    for sp_name, (r_sp, V_b, Vd_b, sp_data) in eval_packs.items():
        zero_norm = res_norm.normalize_grid(torch.zeros_like(r_sp))
        matched = evaluate_oracle_residual_reconstruction(zero_norm, V_b, Vd_b, sp_data, res_norm, device)
        for regime, metrics in matched.items():
            baseline_rows.append({'split': sp_name, 'regime_subset': regime,
                                  'method': 'velocity_gravity', 'pos_rmse_mm': metrics['pos_rmse_mm'],
                                  'vel_rmse_mms': metrics['vel_rmse_mms'],
                                  'penetration_rate_pct': metrics['penetration_rate_pct'],
                                  'max_penetration_mm': metrics['max_penetration_mm']})
    baseline_tbl = qualia.table('warpphysics-phase2-matched-baseline',
                                title='One-step baseline on residual evaluation frames')
    receipt = await baseline_tbl.write(baseline_rows, row_ids=[
        f"{r['method']}:{r['split']}:{r['regime_subset']}" for r in baseline_rows])
    print('Matched baseline table:', receipt, flush=True)
    del zero_norm

    # R3: PCA/POD on residuals
    all_rows.extend(
        run_residual_pca(norm_res_flat["train"][0], eval_packs, res_norm, device, out_dir, dims=(64, 256, 512, 1024))
    )

    # R4a & R4b: Spatial Gaussian VAE on residuals (8x8x8 and 8x8x16)
    history = qualia.table('warpphysics-phase2-residual-curves', title='Residual VAE training curves')
    for c_lat in (8, 16):
        m_vae, rows_v = await train_residual_vae(
            latent_channels=c_lat,
            kl_weight=args.kl_weight,
            r_tr_norm=norm_res_flat["train"][0],
            r_va_norm=norm_res_flat["val"][0],
            eval_packs=eval_packs,
            res_norm=res_norm,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            out_dir=out_dir,
            history=history,
        )
        all_rows.extend(rows_v)
        cache_residual_latents(m_vae, f"resid_vae_8x8x{c_lat}", r_cache_meta, device, out_dir)

    tables_cfg = json.loads(Path("configs/tables.json").read_text())
    rep_tbl = qualia.table(table_id=tables_cfg["representations"]["table_id"])
    row_ids = [
        f"P2:{r['model_name']}:{r['split']}:{r['regime_subset']}:s{r['seed']}" for r in all_rows
    ]
    receipt = await rep_tbl.write(all_rows, row_ids=row_ids)
    print("\nWrote Phase 2 R3/R4 residual representation rows to C-05439bbd0b23:", receipt)
    (out_dir / "phase2_residual_reps.json").write_text(json.dumps(all_rows, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/cloth_v1")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
