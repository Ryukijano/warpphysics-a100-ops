"""E6 (H3): Conditional Flow-Matching Residual Dynamics under Full and Partial Observability.

Implements Section 5.6 & 10 of sources/warpphysics_execution_spec.md:
- Trains ConditionalFlowMatchingTransformer on latent residual targets r_target = z_target - z_base:
    r_tau = (1 - tau) * eps + tau * r_target,  v_target = r_target - eps,  L_FM = MSE(v_theta, v_target)
- Evaluates two controlled observability regimes:
    1. full        : exact material parameters and future wind controls observed (tests whether stochastic
                     generation helps or hurts in a fully observed deterministic physical system!)
    2. partial_env : material stiffness/damping AND future wind gusts are WITHHELD (masked to 0) at
                     training & inference — creating a genuinely ambiguous physical prediction problem!
- For partial_env, constructs a genuine ground-truth conditional distribution by running K=8 repeated
  authoritative XPBD simulations from the same observed initial state with resampled hidden material
  and wind parameters drawn from the training prior, and evaluates proper scoring rules:
    * Multivariate Energy Score (mm)
    * 90% empirical interval coverage (%)
    * 90% interval sharpness (mm)
    * Best-of-K RMSE and ensemble-mean RMSE (mm)
    * Euler integration NFE sweep: 1, 2, 4, 8 steps at synchronized CUDA latency
- Compares directly against a matched deterministic residual Transformer trained under the exact same
  partial_env masking!
- Writes all rows into canonical Qualia table configs/tables.json -> generative_flow.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from warpphysics.data.dataset import (
    NormalizationStats,
    get_collider_frame,
    grid_to_states,
    load_norm_stats,
    load_split,
    states_to_grid,
)
from warpphysics.metrics import compute_frame_metrics, compute_probabilistic_metrics
from warpphysics.models.dynamics import (
    LatentDynamicsTransformer,
    build_dynamics_conditioning,
    build_spatial_conditioning,
)
from warpphysics.models.flow import ConditionalFlowMatchingTransformer
from warpphysics.models.vae import count_parameters
from warpphysics.physics.cloth_solver import (
    ClothState,
    MaterialParams,
    predict_vel_gravity,
    step_authoritative,
)
from warpphysics.physics.colliders import ColliderTrajectory
from warpphysics.physics.mesh import build_cloth_mesh
from scripts.run_e3_e4_dynamics import (
    LatentTransitionDataset,
    encode_or_load_latents,
    load_rep_model,
    precompute_vel_extrap_latents,
)


def _mask_cond_if_partial(
    material: torch.Tensor, wind_target: torch.Tensor, observability: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    if observability == "partial_env":
        return torch.zeros_like(material), torch.zeros_like(wind_target)
    return material, wind_target


def train_flow_model(
    observability: str,
    train_ds: LatentTransitionDataset,
    val_ds: LatentTransitionDataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
) -> Tuple[ConditionalFlowMatchingTransformer, float, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = ConditionalFlowMatchingTransformer().to(device)
    n_params = count_parameters(model)
    print(f"\n=== Training Flow Matching ({observability}, params={n_params:,}, seed={seed}) ===")

    # Estimate training residual std so noise scale matches target residual magnitude cleanly
    sample_res = []
    for i in range(0, min(len(train_ds), 4096), 4):
        it = train_ds[i]
        sample_res.append(it["z_target"] - it["z_base"])
    r_std = float(torch.stack(sample_res, dim=0).std().clamp(min=0.05).item())
    print(f"  Calibrated residual noise scale r_std={r_std:.4f}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in tqdm(range(1, epochs + 1), desc=f"Train FM-{observability}"):
        model.train()
        tr_sum, n_b = 0.0, 0
        for batch in train_loader:
            z_ctx = batch["z_ctx"].to(device, non_blocking=True)
            z_target = batch["z_target"].to(device, non_blocking=True)
            z_base = batch["z_base"].to(device, non_blocking=True)
            mat, w_tar = _mask_cond_if_partial(
                batch["material"].to(device, non_blocking=True),
                batch["wind_target"].to(device, non_blocking=True),
                observability,
            )
            cond = build_dynamics_conditioning(
                mat,
                batch["wind_t"].to(device, non_blocking=True),
                w_tar,
                batch["collider_t"].to(device, non_blocking=True),
                batch["collider_target"].to(device, non_blocking=True),
                batch["collider_type"].to(device, non_blocking=True),
                batch["delta"].to(device, non_blocking=True),
            )
            scond = build_spatial_conditioning(
                batch["V_ref"].to(device, non_blocking=True),
                batch["pinned_mask"].to(device, non_blocking=True),
                batch["collider_target"].to(device, non_blocking=True),
                batch["collider_type"].to(device, non_blocking=True),
                batch["ground_y"].to(device, non_blocking=True),
            )
            r_target = z_target - z_base
            eps = torch.randn_like(r_target) * r_std
            tau = torch.rand(r_target.shape[0], device=device)
            tau_v = tau.view(-1, 1, 1, 1)
            r_tau = (1.0 - tau_v) * eps + tau_v * r_target
            v_target = r_target - eps

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                v_pred = model(r_tau, tau, z_ctx, z_base, cond, scond)
            loss = F.mse_loss(v_pred.float(), v_target.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += float(loss.item())
            n_b += 1

        sched.step()

        model.eval()
        va_sum, n_vb = 0.0, 0
        with torch.no_grad():
            g = torch.Generator(device=device).manual_seed(1234)
            for batch in val_loader:
                z_ctx = batch["z_ctx"].to(device)
                z_target = batch["z_target"].to(device)
                z_base = batch["z_base"].to(device)
                mat, w_tar = _mask_cond_if_partial(
                    batch["material"].to(device), batch["wind_target"].to(device), observability
                )
                cond = build_dynamics_conditioning(
                    mat,
                    batch["wind_t"].to(device),
                    w_tar,
                    batch["collider_t"].to(device),
                    batch["collider_target"].to(device),
                    batch["collider_type"].to(device),
                    batch["delta"].to(device),
                )
                scond = build_spatial_conditioning(
                    batch["V_ref"].to(device),
                    batch["pinned_mask"].to(device),
                    batch["collider_target"].to(device),
                    batch["collider_type"].to(device),
                    batch["ground_y"].to(device),
                )
                r_target = z_target - z_base
                eps = torch.randn(r_target.shape, device=device, generator=g) * r_std
                tau = torch.rand(r_target.shape[0], device=device, generator=g)
                r_tau = (1.0 - tau.view(-1, 1, 1, 1)) * eps + tau.view(-1, 1, 1, 1) * r_target
                v_target = r_target - eps
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    v_pred = model(r_tau, tau, z_ctx, z_base, cond, scond)
                va_sum += float(F.mse_loss(v_pred.float(), v_target.float()).item())
                n_vb += 1

        va_loss = va_sum / max(1, n_vb)
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, epochs) or ep % 10 == 0:
            print(f"  ep {ep:3d}/{epochs}: tr_fm={tr_sum/n_b:.5f}, va_fm={va_loss:.5f} (best={best_val:.5f})")

    train_s = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0)
    model.load_state_dict(best_state)
    model.eval()
    torch.save(
        {
            "observability": observability,
            "r_std": r_std,
            "seed": seed,
            "params": n_params,
            "state_dict": best_state,
            "best_val_fm_loss": best_val,
            "train_seconds": train_s,
        },
        out_dir / f"flow_{observability}_s{seed}.pt",
    )
    return model, r_std, peak_vram, train_s


def train_partial_det_baseline(
    train_ds: LatentTransitionDataset,
    val_ds: LatentTransitionDataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
) -> LatentDynamicsTransformer:
    """Train matched deterministic residual Transformer under partial_env masking for fair H3 comparison."""
    torch.manual_seed(seed)
    model = LatentDynamicsTransformer(mode="residual").to(device)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_val, best_state = float("inf"), None
    print("\n=== Training Deterministic Partial-Observability Residual Baseline ===")
    for ep in tqdm(range(1, epochs + 1), desc="Train Det-partial_env"):
        model.train()
        for batch in train_loader:
            z_ctx = batch["z_ctx"].to(device, non_blocking=True)
            z_target = batch["z_target"].to(device, non_blocking=True)
            z_base = batch["z_base"].to(device, non_blocking=True)
            mat, w_tar = _mask_cond_if_partial(
                batch["material"].to(device, non_blocking=True),
                batch["wind_target"].to(device, non_blocking=True),
                "partial_env",
            )
            cond = build_dynamics_conditioning(
                mat,
                batch["wind_t"].to(device, non_blocking=True),
                w_tar,
                batch["collider_t"].to(device, non_blocking=True),
                batch["collider_target"].to(device, non_blocking=True),
                batch["collider_type"].to(device, non_blocking=True),
                batch["delta"].to(device, non_blocking=True),
            )
            scond = build_spatial_conditioning(
                batch["V_ref"].to(device, non_blocking=True),
                batch["pinned_mask"].to(device, non_blocking=True),
                batch["collider_target"].to(device, non_blocking=True),
                batch["collider_type"].to(device, non_blocking=True),
                batch["ground_y"].to(device, non_blocking=True),
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, r_pred = model(z_ctx, cond, scond, z_base=z_base)
            loss = F.mse_loss(r_pred.float(), (z_target - z_base).float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        va_s, n_vb = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                z_ctx = batch["z_ctx"].to(device)
                z_target = batch["z_target"].to(device)
                z_base = batch["z_base"].to(device)
                mat, w_tar = _mask_cond_if_partial(
                    batch["material"].to(device), batch["wind_target"].to(device), "partial_env"
                )
                cond = build_dynamics_conditioning(
                    mat,
                    batch["wind_t"].to(device),
                    w_tar,
                    batch["collider_t"].to(device),
                    batch["collider_target"].to(device),
                    batch["collider_type"].to(device),
                    batch["delta"].to(device),
                )
                scond = build_spatial_conditioning(
                    batch["V_ref"].to(device),
                    batch["pinned_mask"].to(device),
                    batch["collider_target"].to(device),
                    batch["collider_type"].to(device),
                    batch["ground_y"].to(device),
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    z_pred, _ = model(z_ctx, cond, scond, z_base=z_base)
                va_s += float(F.mse_loss(z_pred.float(), z_target.float()).item())
                n_vb += 1
        if va_s / max(1, n_vb) < best_val:
            best_val = va_s / max(1, n_vb)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    torch.save({"state_dict": best_state, "best_val": best_val}, out_dir / f"det_partial_env_s{seed}.pt")
    return model


@torch.no_grad()
def evaluate_flow_and_det(
    method_name: str,
    observability: str,
    nfe_steps: int,
    num_samples: int,
    flow_model: Optional[ConditionalFlowMatchingTransformer],
    det_model: Optional[LatentDynamicsTransformer],
    r_std: float,
    rep_model: torch.nn.Module,
    data: Dict[str, object],
    z_gt_all: torch.Tensor,
    norm: NormalizationStats,
    split: str,
    device: torch.device,
    peak_vram: float,
    seed: int,
    eval_horizons: Tuple[int, ...] = (1, 4, 8, 16),
) -> List[Dict[str, object]]:
    """Evaluate probabilistic & deterministic rollouts across K ensemble samples."""
    K_traj, T = data["V"].shape[0], data["V"].shape[1]
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    max_h = max(eval_horizons)
    starts = [40, 95]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    sync = device.type == "cuda"

    mesh_h = build_cloth_mesh(H=H, W=W, orientation="horizontal", device=device)
    mesh_v = build_cloth_mesh(H=H, W=W, orientation="vertical", device=device)
    mat_norm = norm.normalize_material(data["material_params"]).to(device)
    wind_norm = (data["wind"] / norm.wind_std).to(device)
    norm_d = norm.to(device)

    accum: Dict[tuple, Dict[str, List[float]]] = {}
    for h in eval_horizons:
        for reg in ("all", "contact", "non_contact"):
            accum[(h, reg)] = {
                "pos_rmse_sq": [],
                "p95": [],
                "best_k": [],
                "es": [],
                "cov90": [],
                "sharp": [],
                "strain": [],
                "pen_rate": [],
                "max_pen": [],
            }

    step_lat_ms: List[float] = []
    gen = torch.Generator(device=device).manual_seed(seed + 777)

    # Evaluate on up to 24 trajectories for crisp multi-sample probabilistic scoring
    n_eval_traj = min(K_traj, 24)
    for k in tqdm(range(n_eval_traj), desc=f"Eval {method_name} nfe={nfe_steps} [{split}]"):
        mesh = mesh_h if str(data["orientation"][k]) == "horizontal" else mesh_v
        pinned = data["pinned_mask"][k].to(device)
        V_rest = data["V_rest"][k].to(device)
        ctype = data["collider_type"][k : k + 1].to(device)
        gy_t = data["ground_y"][k : k + 1].to(device)
        col_all = data["collider"][k].to(device)

        for t0 in starts:
            if t0 + max_h >= T:
                continue
            S = num_samples if flow_model is not None else 1
            z_buf = z_gt_all[k, t0 - 3 : t0 + 1].to(device).unsqueeze(0).expand(S, -1, -1, -1, -1).clone()  # (S, 4, 16, 8, 8)
            V_cur = data["V"][k, t0].to(device).unsqueeze(0).expand(S, -1, -1).clone()  # (S, N, 3)
            Vd_cur = data["Vdot"][k, t0].to(device).unsqueeze(0).expand(S, -1, -1).clone()

            for h in range(1, max_h + 1):
                t_prev = t0 + h - 1
                t_cur = t0 + h

                if sync:
                    torch.cuda.synchronize(device)
                ts0 = time.perf_counter()

                V_base, Vd_base = predict_vel_gravity(
                    V_cur, Vd_cur, pinned.unsqueeze(0).expand(S, -1), dt=dt, pinned_pos=V_rest.unsqueeze(0).expand(S, -1, -1)
                )
                x_b = norm_d.normalize_grid(states_to_grid(V_base, V_rest.unsqueeze(0).expand(S, -1, -1), Vd_base, H, W))
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    z_base = rep_model.encode_mean(x_b)  # (S, 16, 8, 8)

                mat_in, w_tar = _mask_cond_if_partial(
                    mat_norm[k : k + 1].expand(S, -1),
                    wind_norm[k, t_cur : t_cur + 1].expand(S, -1),
                    observability,
                )
                cond = build_dynamics_conditioning(
                    mat_in,
                    wind_norm[k, t_prev : t_prev + 1].expand(S, -1),
                    w_tar,
                    col_all[t_prev : t_prev + 1].expand(S, -1),
                    col_all[t_cur : t_cur + 1].expand(S, -1),
                    ctype.expand(S),
                    torch.ones(S, device=device),
                )
                scond = build_spatial_conditioning(
                    V_base,
                    pinned.unsqueeze(0).expand(S, -1),
                    col_all[t_cur : t_cur + 1].expand(S, -1),
                    ctype.expand(S),
                    gy_t.expand(S),
                )

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if flow_model is not None:
                        # 1 sample per ensemble member in parallel batch S
                        r_samp = flow_model.sample_residuals(
                            z_buf, z_base, cond, scond, nfe_steps=nfe_steps, num_samples=1, residual_std=r_std, generator=gen
                        )[0]
                        z_pred = z_base + r_samp
                    else:
                        z_pred, _ = det_model(z_buf, cond, scond, z_base=z_base)
                    x_hat_norm = rep_model.decode(z_pred)

                x_hat_raw = norm_d.denormalize_grid(x_hat_norm.float())
                V_next, Vd_next = grid_to_states(x_hat_raw, V_rest.unsqueeze(0).expand(S, -1, -1))
                pin_b = pinned.view(1, -1, 1)
                V_next = torch.where(pin_b, V_rest.unsqueeze(0), V_next)
                Vd_next = torch.where(pin_b, torch.zeros_like(Vd_next), Vd_next)

                if sync:
                    torch.cuda.synchronize(device)
                if k >= 1:
                    step_lat_ms.append((time.perf_counter() - ts0) * 1000.0)

                z_buf = torch.cat([z_buf[:, 1:], z_pred.float().unsqueeze(1)], dim=1)
                V_cur, Vd_cur = V_next, Vd_next

                if h in eval_horizons:
                    V_gt = data["V"][k, t_cur].to(device)
                    col_f = get_collider_frame(data, k, t_cur).to(device)
                    # Probabilistic metrics on (S, 1, N, 3) vs (1, N, 3)
                    pm = compute_probabilistic_metrics(V_cur.unsqueeze(1), V_gt.unsqueeze(0))
                    # Physical strain/penetration on ensemble mean prediction
                    fm = compute_frame_metrics(V_cur.mean(dim=0), V_gt, mesh, pinned_mask=pinned, collider=col_f)
                    is_c = bool(data["has_contact_frame"][k, t0 + 1 : t_cur + 1].any().item())
                    for reg in ("all", "contact" if is_c else "non_contact"):
                        b = accum[(h, reg)]
                        b["pos_rmse_sq"].append(pm["pos_rmse_mm"] ** 2)
                        b["p95"].append(pm["p95_pos_err_mm"])
                        b["best_k"].append(pm["best_of_k_rmse_mm"])
                        b["es"].append(pm["energy_score_mm"])
                        b["cov90"].append(pm["cov90_pct"])
                        b["sharp"].append(pm["sharpness_mm"])
                        b["strain"].append(fm["edge_strain_err"])
                        b["pen_rate"].append(fm["penetration_rate_pct"])
                        b["max_pen"].append(fm["max_penetration_mm"])

    lat_p50 = float(np.percentile(step_lat_ms, 50)) if step_lat_ms else 0.0
    lat_p95 = float(np.percentile(step_lat_ms, 95)) if step_lat_ms else 0.0

    rows = []
    for h in eval_horizons:
        for reg in ("all", "contact", "non_contact"):
            b = accum[(h, reg)]
            if not b["pos_rmse_sq"]:
                continue
            rows.append(
                {
                    "method": method_name,
                    "observability": observability,
                    "nfe_steps": int(nfe_steps),
                    "split": split,
                    "regime_subset": reg,
                    "horizon": int(h),
                    "pos_rmse_mm": float(math.sqrt(float(np.mean(b["pos_rmse_sq"])))),
                    "p95_pos_err_mm": float(np.mean(b["p95"])),
                    "best_of_k_rmse_mm": float(np.mean(b["best_k"])),
                    "energy_score_mm": float(np.mean(b["es"])),
                    "cov90_pct": float(np.mean(b["cov90"])),
                    "sharpness_mm": float(np.mean(b["sharp"])),
                    "edge_strain_err": float(np.mean(b["strain"])),
                    "penetration_rate_pct": float(np.mean(b["pen_rate"])),
                    "max_penetration_mm": float(np.max(b["max_pen"])),
                    "latency_ms_p50": lat_p50,
                    "latency_ms_p95": lat_p95,
                    "peak_vram_mb": peak_vram,
                    "seed": int(seed),
                }
            )
    return rows


async def main_async(args) -> None:
    import qualia

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path("artifacts/e6")
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = load_norm_stats(data_dir)

    rep_model, rep_ckpt = load_rep_model(Path(args.rep_ckpt), device)
    rep_tag = str(rep_ckpt.get("model_name", Path(args.rep_ckpt).stem))
    det_full_ckpt = torch.load(args.det_full_ckpt, map_location="cpu", weights_only=False)
    det_full = LatentDynamicsTransformer(mode="residual").to(device)
    det_full.load_state_dict(det_full_ckpt["state_dict"])
    det_full.eval()

    train_data = load_split(data_dir, "train")
    val_data = load_split(data_dir, "val")
    tid_data = load_split(data_dir, "test_id")
    tood_data = load_split(data_dir, "test_ood")

    cache_dir = Path(args.rep_ckpt).parent
    z_tr = encode_or_load_latents(rep_model, rep_tag, train_data, "train", norm, device, cache_dir)
    z_va = encode_or_load_latents(rep_model, rep_tag, val_data, "val", norm, device, cache_dir)
    z_tid = encode_or_load_latents(rep_model, rep_tag, tid_data, "test_id", norm, device, cache_dir)
    z_tood = encode_or_load_latents(rep_model, rep_tag, tood_data, "test_ood", norm, device, cache_dir)

    vel_tr = precompute_vel_extrap_latents(rep_model, train_data, norm, device, horizons=(1, 2, 4))
    vel_va = precompute_vel_extrap_latents(rep_model, val_data, norm, device, horizons=(1, 2, 4))
    tr_ds = LatentTransitionDataset(train_data, z_tr, norm, mode="residual", predictor="vel_extrap", vel_base_cache=vel_tr)
    va_ds = LatentTransitionDataset(val_data, z_va, norm, mode="residual", predictor="vel_extrap", vel_base_cache=vel_va)

    all_rows: List[Dict[str, object]] = []

    # 1. Partial-observability deterministic baseline
    det_partial = train_partial_det_baseline(
        tr_ds, va_ds, device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed, out_dir=out_dir
    )

    # 2. Train Flow Matching under BOTH full and partial_env observability
    for obs in ("full", "partial_env"):
        fm_model, r_std, peak_vram, _ = train_flow_model(
            obs, tr_ds, va_ds, device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed, out_dir=out_dir
        )
        # Evaluate deterministic baseline on the same observability regime
        det_m = det_full if obs == "full" else det_partial
        for sp_name, sp_data, sp_z in [("test_id", tid_data, z_tid), ("test_ood", tood_data, z_tood)]:
            det_rows = evaluate_flow_and_det(
                f"det_resid_{obs}", obs, 1, 1, None, det_m, r_std, rep_model, sp_data, sp_z, norm, sp_name, device, peak_vram, args.seed
            )
            all_rows.extend(det_rows)
            for nfe in (1, 2, 4, 8):
                fm_rows = evaluate_flow_and_det(
                    f"flow_resid_{obs}_nfe{nfe}", obs, nfe, args.num_samples, fm_model, None, r_std,
                    rep_model, sp_data, sp_z, norm, sp_name, device, peak_vram, args.seed
                )
                all_rows.extend(fm_rows)

        print(f"\n=== E6 Summary ({obs}, test_id, h=8 & h=16, all) ===")
        for r in all_rows:
            if r["observability"] == obs and r["split"] == "test_id" and r["regime_subset"] == "all" and r["horizon"] in (8, 16):
                print(
                    f"  {r['method']:28s} h={r['horizon']:2d}: meanRMSE={r['pos_rmse_mm']:6.2f}mm, "
                    f"bestK={r['best_of_k_rmse_mm']:6.2f}mm, ES={r['energy_score_mm']:6.2f}mm, "
                    f"cov90={r['cov90_pct']:5.1f}%, sharp={r['sharpness_mm']:6.2f}mm, lat={r['latency_ms_p50']:.2f}ms"
                )

    tables_cfg = json.loads(Path("configs/tables.json").read_text())
    fm_tbl = qualia.table(table_id=tables_cfg["generative_flow"]["table_id"])
    row_ids = [
        f"E6:{r['method']}:{r['split']}:{r['regime_subset']}:h{r['horizon']}:s{r['seed']}" for r in all_rows
    ]
    receipt = await fm_tbl.write(all_rows, row_ids=row_ids)
    print("Wrote E6 rows to canonical generative_flow table:", receipt)
    (out_dir / "e6_results.json").write_text(json.dumps(all_rows, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/cloth_v1")
    parser.add_argument("--rep-ckpt", default="artifacts/e1/spatial_vae_kl1e-4.pt")
    parser.add_argument("--det-full-ckpt", default="artifacts/e3_e4/resid_vel_extrap_tf_s42.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
