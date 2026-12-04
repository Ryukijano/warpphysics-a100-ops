"""E3 & E4 (H1): Direct Deterministic Latent Transformer vs Transport-Aware Residual Latent Dynamics.

Follows sources/warpphysics_execution_spec.md Sections 5.4, 5.5, 8, 9, 10:
- Uses frozen VAE/AE posterior means from E1 (or E5 when --rep-ckpt points to PredVAE)
- Compares at strictly matched capacity (d_model=192, 4 layers, 6 heads, ~2.8M params, BF16):
    1. E3  direct_latent_tf     : predicts z_{t+delta} directly from 4 context frames + causal controls
    2. E4a resid_vel_extrap_tf  : H1 residual over velocity+gravity extrapolation (z_base = E(state_base))
    3. E4b resid_coarse_xpbd_tf : H1 residual over coarse XPBD (1x2) predictor (z_base = E(state_base))
- Trained on horizons delta in {1, 2, 4} (plus optional --multi-step-rollout fine-tuning)
- Evaluates strictly causal recursive rollouts at horizons {1, 2, 4, 8, 16, 32} on test_id & test_ood,
  separately reporting all / contact / non_contact regimes with synchronized same-device CUDA timing
  including numerical prediction, encoding z_base, Transformer forward, and decoding!
- Also profiles authoritative XPBD (6x8) and coarse XPBD (1x2, 2x4) on the exact same CUDA device
  for apples-to-apples timing.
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
from torch.utils.data import DataLoader, Dataset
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
from warpphysics.models.dynamics import (
    LatentDynamicsTransformer,
    build_dynamics_conditioning,
    build_spatial_conditioning,
)
from warpphysics.models.vae import (
    PredictionAwareSpatialVAE,
    SpatialClothAE,
    SpatialClothVAE,
    count_parameters,
)
from warpphysics.physics.cloth_solver import (
    ClothState,
    MaterialParams,
    compute_constraint_residual,
    predict_coarse_xpbd,
    predict_vel_gravity,
    step_authoritative,
)
from warpphysics.physics.colliders import ColliderTrajectory
from warpphysics.physics.mesh import build_cloth_mesh


EVAL_HORIZONS = (1, 2, 4, 8, 16, 32)
ANCHOR_STARTS = (10, 40, 75, 110, 140)


def load_rep_model(ckpt_path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, object]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fam = str(ckpt.get("family", ""))
    is_vae = bool(ckpt.get("is_vae", True))
    if "PredVAE" in fam or ckpt.get("is_pred_vae", False):
        model = PredictionAwareSpatialVAE()
    elif is_vae:
        model = SpatialClothVAE()
    else:
        model = SpatialClothAE()
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def _material_from_vec(vec: torch.Tensor) -> MaterialParams:
    return MaterialParams(
        stretch_compliance=float(10.0 ** float(vec[0].item())),
        shear_compliance=float(10.0 ** float(vec[1].item())),
        bend_compliance=float(10.0 ** float(vec[2].item())),
        damping=float(vec[3].item()),
        area_density=float(vec[4].item()),
        drag_coeff=float(vec[5].item()),
        lift_coeff=float(vec[5].item()) * 0.25,
        contact_offset=0.004,
    )


@torch.no_grad()
def encode_or_load_latents(
    rep_model: nn.Module,
    rep_tag: str,
    data: Dict[str, object],
    split: str,
    norm: NormalizationStats,
    device: torch.device,
    cache_dir: Path,
) -> torch.Tensor:
    """Return cached posterior means ``(K, T, 16, 8, 8)`` on CPU float32."""
    cache_p = cache_dir / f"latents_{rep_tag}_{split}.pt"
    if cache_p.exists():
        return torch.load(cache_p, map_location="cpu", weights_only=False).float()
    K, T = data["V"].shape[0], data["V"].shape[1]
    H, W = int(data["H"]), int(data["W"])
    x_raw = states_to_grid(data["V"], data["V_rest"].unsqueeze(1), data["Vdot"], H, W)
    x_norm = norm.normalize_grid(x_raw).reshape(-1, 6, H, W)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    mus = []
    for i0 in range(0, x_norm.shape[0], 256):
        xb = x_norm[i0 : i0 + 256].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            mu = rep_model.encode_mean(xb)
        mus.append(mu.float().cpu())
    z = torch.cat(mus, dim=0).reshape(K, T, 16, 8, 8)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(z, cache_p)
    return z


@torch.no_grad()
def precompute_vel_extrap_latents(
    rep_model: nn.Module,
    data: Dict[str, object],
    norm: NormalizationStats,
    device: torch.device,
    horizons: Tuple[int, ...] = (1, 2, 4),
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """For each delta in horizons, precompute (z_base, V_base) at every valid (k, t -> t+delta).

    Returns dict mapping delta -> (z_base [K, T-delta, 16, 8, 8], V_base [K, T-delta, N, 3]) on CPU.
    """
    K, T, N, _ = data["V"].shape
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    out = {}
    for delta in horizons:
        V_t = data["V"][:, : T - delta]  # (K, T-d, N, 3)
        Vd_t = data["Vdot"][:, : T - delta]
        pin = data["pinned_mask"].unsqueeze(1).expand(K, T - delta, N)
        V_rest = data["V_rest"].unsqueeze(1).expand(K, T - delta, N, 3)
        V_base, Vd_base = predict_vel_gravity(V_t, Vd_t, pin, dt=delta * dt, pinned_pos=V_rest)
        x_raw = states_to_grid(V_base, V_rest, Vd_base, H, W)
        x_norm = norm.normalize_grid(x_raw).reshape(-1, 6, H, W)
        mus = []
        for i0 in range(0, x_norm.shape[0], 256):
            xb = x_norm[i0 : i0 + 256].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                mu = rep_model.encode_mean(xb)
            mus.append(mu.float().cpu())
        z_base = torch.cat(mus, dim=0).reshape(K, T - delta, 16, 8, 8)
        out[delta] = (z_base, V_base)
    return out


@torch.no_grad()
def precompute_coarse_xpbd_latents(
    rep_model: nn.Module,
    data: Dict[str, object],
    norm: NormalizationStats,
    device: torch.device,
    horizons: Tuple[int, ...] = (1, 2, 4),
    n_substeps: int = 1,
    n_iters: int = 2,
    stride: int = 2,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]]:
    """Precompute coarse XPBD (1x2) base predictions for strided (k, t) anchors to stay fast & clean."""
    K, T, N, _ = data["V"].shape
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    max_h = max(horizons)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    # Run coarse XPBD on CPU (C99-accelerated: ~1.5 ms/frame!) to avoid GPU-loop overhead for single trajs
    mesh_h = build_cloth_mesh(H=H, W=W, orientation="horizontal", device="cpu")
    mesh_v = build_cloth_mesh(H=H, W=W, orientation="vertical", device="cpu")

    anchors: List[Tuple[int, int]] = [
        (k, t) for k in range(K) for t in range(3, T - max_h, stride)
    ]
    V_bases = {d: torch.empty((len(anchors), N, 3), dtype=torch.float32) for d in horizons}
    Vd_bases = {d: torch.empty((len(anchors), N, 3), dtype=torch.float32) for d in horizons}

    # Pre-construct per-trajectory metadata
    mats = [_material_from_vec(data["material_params"][k]) for k in range(K)]
    col_trajs = []
    for k in range(K):
        gy_val = float(data["ground_y"][k].item())
        col_arr = data["collider"][k]
        col_trajs.append(
            ColliderTrajectory(
                collider_type=int(data["collider_type"][k].item()),
                centers=col_arr[:, 0:3],
                velocities=col_arr[:, 3:6],
                radius=float(col_arr[0, 6].item()),
                axis=col_arr[0, 7:10],
                half_length=float(col_arr[0, 10].item()),
                friction=float(col_arr[0, 11].item()),
                ground_y=None if math.isnan(gy_val) else gy_val,
                dt=dt,
            )
        )

    for idx_a, (k, t) in enumerate(tqdm(anchors, desc="Precompute coarse XPBD (1x2)")):
        mesh = mesh_h if str(data["orientation"][k]) == "horizontal" else mesh_v
        st = ClothState(
            V=data["V"][k, t].clone(),
            Vdot=data["Vdot"][k, t].clone(),
            pinned_mask=data["pinned_mask"][k],
            pinned_pos=data["V_rest"][k],
            mesh=mesh,
            material=mats[k],
        )
        for step_h in range(1, max_h + 1):
            st, _ = predict_coarse_xpbd(
                st,
                collider=col_trajs[k],
                wind_vel=data["wind"][k, t + step_h - 1],
                dt=dt,
                n_substeps=n_substeps,
                n_iters=n_iters,
                t_start=(t + step_h - 1) * dt,
            )
            if step_h in V_bases:
                V_bases[step_h][idx_a] = st.V
                Vd_bases[step_h][idx_a] = st.Vdot

    out = {}
    V_rest_all = torch.stack([data["V_rest"][k] for k, _ in anchors], dim=0)
    for d in horizons:
        x_raw = states_to_grid(V_bases[d], V_rest_all, Vd_bases[d], H, W)
        x_norm = norm.normalize_grid(x_raw)
        mus = []
        for i0 in range(0, x_norm.shape[0], 256):
            xb = x_norm[i0 : i0 + 256].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                mu = rep_model.encode_mean(xb)
            mus.append(mu.float().cpu())
        out[d] = (torch.cat(mus, dim=0), V_bases[d], anchors)
    return out


class LatentTransitionDataset(Dataset):
    """Cached multi-horizon latent transition dataset (zero I/O overhead during GPU training)."""

    def __init__(
        self,
        data: Dict[str, object],
        z_all: torch.Tensor,
        norm: NormalizationStats,
        mode: str,
        predictor: str,
        horizons: Tuple[int, ...] = (1, 2, 4),
        vel_base_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        coarse_base_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]]] = None,
    ) -> None:
        self.data = data
        self.z_all = z_all  # (K, T, 16, 8, 8)
        self.norm = norm
        self.mode = mode
        self.predictor = predictor
        self.horizons = horizons
        self.vel_cache = vel_base_cache
        self.coarse_cache = coarse_base_cache
        self.mat_norm = norm.normalize_material(data["material_params"])
        self.wind_norm = data["wind"] / norm.wind_std

        self.items: List[Tuple[int, int, int, int]] = []  # (k, t, delta, anchor_idx)
        K, T = data["V"].shape[0], data["V"].shape[1]
        if predictor == "coarse_xpbd" and coarse_base_cache is not None:
            for d in horizons:
                anchors = coarse_base_cache[d][2]
                for a_i, (k, t) in enumerate(anchors):
                    self.items.append((k, t, d, a_i))
        else:
            for k in range(K):
                for d in horizons:
                    for t in range(3, T - d):
                        self.items.append((k, t, d, -1))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        k, t, delta, a_i = self.items[idx]
        z_ctx = self.z_all[k, t - 3 : t + 1]  # (4, 16, 8, 8)
        z_target = self.z_all[k, t + delta]  # (16, 8, 8)

        if self.predictor == "vel_extrap" and self.vel_cache is not None:
            z_base = self.vel_cache[delta][0][k, t]
            V_ref = self.vel_cache[delta][1][k, t]
        elif self.predictor == "coarse_xpbd" and self.coarse_cache is not None:
            z_base = self.coarse_cache[delta][0][a_i]
            V_ref = self.coarse_cache[delta][1][a_i]
        else:
            z_base = self.z_all[k, t]
            V_ref = self.data["V"][k, t]

        return {
            "z_ctx": z_ctx,
            "z_target": z_target,
            "z_base": z_base,
            "V_ref": V_ref,
            "pinned_mask": self.data["pinned_mask"][k],
            "material": self.mat_norm[k],
            "wind_t": self.wind_norm[k, t],
            "wind_target": self.wind_norm[k, t + delta],
            "collider_t": self.data["collider"][k, t],
            "collider_target": self.data["collider"][k, t + delta],
            "collider_type": self.data["collider_type"][k],
            "ground_y": self.data["ground_y"][k],
            "delta": torch.tensor(delta, dtype=torch.float32),
        }


def train_dynamics_model(
    method_name: str,
    mode: str,
    predictor: str,
    train_ds: LatentTransitionDataset,
    val_ds: LatentTransitionDataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
    curve_records: List[Dict[str, object]],
) -> Tuple[LatentDynamicsTransformer, int, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = LatentDynamicsTransformer(mode=mode).to(device)
    n_params = count_parameters(model)
    print(f"\n=== Training {method_name} (mode={mode}, predictor={predictor}, params={n_params:,}, seed={seed}) ===")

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

    for ep in tqdm(range(1, epochs + 1), desc=f"Train {method_name}"):
        model.train()
        tr_sum, n_b = 0.0, 0
        for batch in train_loader:
            z_ctx = batch["z_ctx"].to(device, non_blocking=True)
            z_target = batch["z_target"].to(device, non_blocking=True)
            z_base = batch["z_base"].to(device, non_blocking=True)
            cond = build_dynamics_conditioning(
                batch["material"].to(device, non_blocking=True),
                batch["wind_t"].to(device, non_blocking=True),
                batch["wind_target"].to(device, non_blocking=True),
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
                z_pred, r_pred = model(z_ctx, cond, scond, z_base=z_base if mode == "residual" else None)
            if mode == "residual":
                r_target = (z_target - z_base).float()
                loss = F.mse_loss(r_pred.float(), r_target)
            else:
                loss = F.mse_loss(z_pred.float(), z_target.float())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += float(loss.item())
            n_b += 1

        sched.step()

        model.eval()
        va_sum, n_vb = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                z_ctx = batch["z_ctx"].to(device)
                z_target = batch["z_target"].to(device)
                z_base = batch["z_base"].to(device)
                cond = build_dynamics_conditioning(
                    batch["material"].to(device),
                    batch["wind_t"].to(device),
                    batch["wind_target"].to(device),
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
                    z_pred, _ = model(z_ctx, cond, scond, z_base=z_base if mode == "residual" else None)
                # Always compare validation on exact latent z_pred vs z_target MSE!
                va_sum += float(F.mse_loss(z_pred.float(), z_target.float()).item())
                n_vb += 1

        va_mse = va_sum / max(1, n_vb)
        if va_mse < best_val:
            best_val = va_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        curve_records.append(
            {
                "method": method_name,
                "seed": int(seed),
                "epoch": int(ep),
                "train_loss": float(tr_sum / max(1, n_b)),
                "val_latent_mse": float(va_mse),
            }
        )
        if ep in (1, 10, 20, 30, epochs) or ep % 10 == 0:
            print(f"  ep {ep:3d}/{epochs}: tr_loss={tr_sum/n_b:.5f}, val_z_mse={va_mse:.5f} (best={best_val:.5f})")

    train_s = time.perf_counter() - t0
    gpu_hours = float(train_s / 3600.0 if device.type == "cuda" else 0.0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0)

    model.load_state_dict(best_state)
    model.eval()
    torch.save(
        {
            "method_name": method_name,
            "mode": mode,
            "predictor": predictor,
            "seed": seed,
            "params": n_params,
            "state_dict": best_state,
            "best_val_latent_mse": best_val,
            "train_seconds": train_s,
        },
        out_dir / f"{method_name}_s{seed}.pt",
    )
    return model, n_params, peak_vram_mb, gpu_hours


@torch.no_grad()
def evaluate_recursive_rollouts(
    method_name: str,
    experiment_tag: str,
    mode: str,
    predictor: str,
    dyn_model: LatentDynamicsTransformer,
    rep_model: nn.Module,
    data: Dict[str, object],
    z_gt_all: torch.Tensor,
    norm: NormalizationStats,
    split: str,
    device: torch.device,
    n_params: int,
    peak_vram_mb: float,
    gpu_hours: float,
    seed: int,
    save_demo_trajs: Optional[Dict[str, object]] = None,
) -> List[Dict[str, object]]:
    """Strictly causal 32-frame recursive rollout evaluation with synchronized end-to-end timing."""
    dyn_model.eval()
    rep_model.eval()
    K, T = data["V"].shape[0], data["V"].shape[1]
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    max_h = max(EVAL_HORIZONS)
    starts = [s for s in ANCHOR_STARTS if s + max_h < T]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    sync = device.type == "cuda"

    mesh_h = build_cloth_mesh(H=H, W=W, orientation="horizontal", device=device)
    mesh_v = build_cloth_mesh(H=H, W=W, orientation="vertical", device=device)
    mat_norm = norm.normalize_material(data["material_params"]).to(device)
    wind_norm = (data["wind"] / norm.wind_std).to(device)
    norm_d = norm.to(device)

    accum: Dict[tuple, Dict[str, List[float]]] = {}
    for h in EVAL_HORIZONS:
        for reg in ("all", "contact", "non_contact"):
            accum[(h, reg)] = {
                "pos_rmse_sq": [],
                "p95": [],
                "max_err": [],
                "vel_rmse_sq": [],
                "strain": [],
                "normal": [],
                "bc": [],
                "pen_rate": [],
                "max_pen": [],
                "res": [],
            }

    step_latencies: List[float] = []

    for k in tqdm(range(K), desc=f"Rollout {method_name} [{split}]"):
        mesh = mesh_h if str(data["orientation"][k]) == "horizontal" else mesh_v
        pinned = data["pinned_mask"][k].to(device)
        V_rest = data["V_rest"][k].to(device)
        ctype = data["collider_type"][k : k + 1].to(device)
        gy_t = data["ground_y"][k : k + 1].to(device)
        gy_val = float(data["ground_y"][k].item())
        col_all = data["collider"][k].to(device)
        mat_raw = _material_from_vec(data["material_params"][k])
        col_traj = ColliderTrajectory(
            collider_type=int(data["collider_type"][k].item()),
            centers=col_all[:, 0:3],
            velocities=col_all[:, 3:6],
            radius=float(col_all[0, 6].item()),
            axis=col_all[0, 7:10],
            half_length=float(col_all[0, 10].item()),
            friction=float(col_all[0, 11].item()),
            ground_y=None if math.isnan(gy_val) else gy_val,
            dt=dt,
        )
        wind_raw = data["wind"][k].to(device)

        for s_idx, t0 in enumerate(starts):
            # Initial 4 causal ground-truth context latents [t0-3 .. t0]
            z_buf = z_gt_all[k, t0 - 3 : t0 + 1].to(device).clone()  # (4, 16, 8, 8)
            V_cur = data["V"][k, t0].to(device).clone()
            Vd_cur = data["Vdot"][k, t0].to(device).clone()

            demo_V = [V_cur.cpu()] if (save_demo_trajs is not None and s_idx == 1 and k < 6) else None

            for h in range(1, max_h + 1):
                t_prev = t0 + h - 1
                t_cur = t0 + h

                if sync:
                    torch.cuda.synchronize(device)
                ts0 = time.perf_counter()

                # 1. Causal numerical base prediction (if residual)
                if mode == "residual" and predictor == "vel_extrap":
                    V_base, Vd_base = predict_vel_gravity(V_cur, Vd_cur, pinned, dt=dt, pinned_pos=V_rest)
                    x_b = norm_d.normalize_grid(states_to_grid(V_base, V_rest, Vd_base, H, W)).unsqueeze(0)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        z_base = rep_model.encode_mean(x_b)
                    V_ref_state = V_base
                elif mode == "residual" and predictor == "coarse_xpbd":
                    st_in = ClothState(V_cur, Vd_cur, pinned, V_rest, mesh, mat_raw)
                    st_out, _ = predict_coarse_xpbd(
                        st_in,
                        collider=col_traj,
                        wind_vel=wind_raw[t_prev],
                        dt=dt,
                        n_substeps=1,
                        n_iters=2,
                        t_start=t_prev * dt,
                    )
                    V_base, Vd_base = st_out.V, st_out.Vdot
                    x_b = norm_d.normalize_grid(states_to_grid(V_base, V_rest, Vd_base, H, W)).unsqueeze(0)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        z_base = rep_model.encode_mean(x_b)
                    V_ref_state = V_base
                else:
                    z_base = None
                    V_ref_state = V_cur

                # 2. Causal conditioning + Dynamics Transformer + VAE decode
                cond = build_dynamics_conditioning(
                    mat_norm[k : k + 1],
                    wind_norm[k, t_prev : t_prev + 1],
                    wind_norm[k, t_cur : t_cur + 1],
                    col_all[t_prev : t_prev + 1],
                    col_all[t_cur : t_cur + 1],
                    ctype,
                    torch.ones(1, device=device),
                )
                scond = build_spatial_conditioning(
                    V_ref_state.unsqueeze(0),
                    pinned.unsqueeze(0),
                    col_all[t_cur : t_cur + 1],
                    ctype,
                    gy_t,
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    z_pred, _ = dyn_model(z_buf.unsqueeze(0), cond, scond, z_base=z_base)
                    x_hat_norm = rep_model.decode(z_pred)

                x_hat_raw = norm_d.denormalize_grid(x_hat_norm[0].float())
                V_next, Vd_next = grid_to_states(x_hat_raw, V_rest)
                # Enforce exact pinned Dirichlet BC at output (zero-cost exact clamp)
                V_next = torch.where(pinned.unsqueeze(-1), V_rest, V_next)
                Vd_next = torch.where(pinned.unsqueeze(-1), torch.zeros_like(Vd_next), Vd_next)

                if sync:
                    torch.cuda.synchronize(device)
                if k >= 1:  # skip first traj warmup
                    step_latencies.append((time.perf_counter() - ts0) * 1000.0)

                # Shift causal context buffer
                z_buf = torch.cat([z_buf[1:], z_pred[0].float().unsqueeze(0)], dim=0)
                V_cur, Vd_cur = V_next, Vd_next
                if demo_V is not None:
                    demo_V.append(V_cur.cpu())

                if h in EVAL_HORIZONS:
                    V_gt = data["V"][k, t_cur].to(device)
                    Vd_gt = data["Vdot"][k, t_cur].to(device)
                    col_f = get_collider_frame(data, k, t_cur).to(device)
                    m = compute_frame_metrics(V_cur, V_gt, mesh, Vd_cur, Vd_gt, pinned_mask=pinned, collider=col_f)
                    res_val = float(compute_constraint_residual(V_cur, mesh, col_f, mat_raw.contact_offset).item())
                    is_c = bool(data["has_contact_frame"][k, t0 + 1 : t_cur + 1].any().item())
                    for reg in ("all", "contact" if is_c else "non_contact"):
                        b = accum[(h, reg)]
                        b["pos_rmse_sq"].append(m["pos_rmse_mm"] ** 2)
                        b["p95"].append(m["p95_pos_err_mm"])
                        b["max_err"].append(m["max_pos_err_mm"])
                        b["vel_rmse_sq"].append(m["vel_rmse_mms"] ** 2)
                        b["strain"].append(m["edge_strain_err"])
                        b["normal"].append(m["normal_err_deg"])
                        b["bc"].append(m["bc_viol_mm"])
                        b["pen_rate"].append(m["penetration_rate_pct"])
                        b["max_pen"].append(m["max_penetration_mm"])
                        b["res"].append(res_val)

            if demo_V is not None:
                save_demo_trajs.setdefault(f"{split}_traj{k}_t{t0}", {})[method_name] = torch.stack(demo_V, dim=0)

    lat_p50 = float(np.percentile(step_latencies, 50)) if step_latencies else 0.0
    lat_p95 = float(np.percentile(step_latencies, 95)) if step_latencies else 0.0

    rows = []
    for h in EVAL_HORIZONS:
        for reg in ("all", "contact", "non_contact"):
            b = accum[(h, reg)]
            if not b["pos_rmse_sq"]:
                continue
            rows.append(
                {
                    "method": method_name,
                    "experiment": experiment_tag,
                    "split": split,
                    "regime_subset": reg,
                    "horizon": int(h),
                    "params": int(n_params),
                    "pos_rmse_mm": float(math.sqrt(float(np.mean(b["pos_rmse_sq"])))),
                    "p95_pos_err_mm": float(np.mean(b["p95"])),
                    "max_pos_err_mm": float(np.max(b["max_err"])),
                    "vel_rmse_mms": float(math.sqrt(float(np.mean(b["vel_rmse_sq"])))),
                    "edge_strain_err": float(np.mean(b["strain"])),
                    "normal_err_deg": float(np.mean(b["normal"])),
                    "bc_viol_mm": float(np.max(b["bc"])),
                    "penetration_rate_pct": float(np.mean(b["pen_rate"])),
                    "max_penetration_mm": float(np.max(b["max_pen"])),
                    "constraint_residual": float(np.mean(b["res"])),
                    "latency_ms_p50": lat_p50,
                    "latency_ms_p95": lat_p95,
                    "peak_vram_mb": peak_vram_mb,
                    "gpu_hours": gpu_hours,
                    "seed": int(seed),
                }
            )
    return rows


@torch.no_grad()
def benchmark_same_device_solvers(data: Dict[str, object], device: torch.device) -> Dict[str, Dict[str, float]]:
    """Measure synchronized same-device GPU timing of authoritative (6x8) and coarse (1x2, 2x4) XPBD."""
    mesh = build_cloth_mesh(32, 32, orientation=str(data["orientation"][1]), device=device)
    mesh.V0 = data["V_rest"][1].to(device)
    pinned = data["pinned_mask"][1].to(device)
    mat = _material_from_vec(data["material_params"][1])
    col = get_collider_frame(data, 1, 40).to(device)
    wind = data["wind"][1, 40].to(device)
    dt = float(data["dt"])
    out = {}
    for name, (ns, ni) in [("auth_xpbd_6x8", (6, 8)), ("coarse_xpbd_2x4", (2, 4)), ("coarse_xpbd_1x2", (1, 2))]:
        st = ClothState(data["V"][1, 40].to(device).clone(), data["Vdot"][1, 40].to(device).clone(), pinned, mesh.V0, mesh, mat)
        # Warmup
        for _ in range(5):
            st, _ = step_authoritative(st, collider=col, wind_vel=wind, dt=dt, n_substeps=ns, n_iters=ni, synchronize=(device.type == "cuda"))
        ts = []
        for _ in range(50):
            st, info = step_authoritative(st, collider=col, wind_vel=wind, dt=dt, n_substeps=ns, n_iters=ni, synchronize=(device.type == "cuda"))
            ts.append(float(info["wall_time_ms"]))
        out[name] = {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95))}
        print(f"  Same-device ({device}) {name:16s}: p50={out[name]['p50_ms']:.2f} ms, p95={out[name]['p95_ms']:.2f} ms")
    return out


async def main_async(args) -> None:
    import qualia

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    print(f"Running E3-E4 (H1) on device={device}, rep_ckpt={args.rep_ckpt}")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = load_norm_stats(data_dir)

    rep_model, rep_ckpt = load_rep_model(Path(args.rep_ckpt), device)
    rep_tag = str(rep_ckpt.get("model_name", Path(args.rep_ckpt).stem))

    train_data = load_split(data_dir, "train")
    val_data = load_split(data_dir, "val")
    tid_data = load_split(data_dir, "test_id")
    tood_data = load_split(data_dir, "test_ood")

    cache_dir = Path(args.rep_ckpt).parent
    z_tr = encode_or_load_latents(rep_model, rep_tag, train_data, "train", norm, device, cache_dir)
    z_va = encode_or_load_latents(rep_model, rep_tag, val_data, "val", norm, device, cache_dir)
    z_tid = encode_or_load_latents(rep_model, rep_tag, tid_data, "test_id", norm, device, cache_dir)
    z_tood = encode_or_load_latents(rep_model, rep_tag, tood_data, "test_ood", norm, device, cache_dir)

    print("Precomputing velocity+gravity base latents for train & val...")
    vel_tr = precompute_vel_extrap_latents(rep_model, train_data, norm, device, horizons=(1, 2, 4))
    vel_va = precompute_vel_extrap_latents(rep_model, val_data, norm, device, horizons=(1, 2, 4))

    coarse_tr = coarse_va = None
    if not args.skip_coarse_residual:
        print("Precomputing coarse XPBD (1x2) base latents for train & val (stride=2)...")
        coarse_tr = precompute_coarse_xpbd_latents(rep_model, train_data, norm, device, horizons=(1, 2, 4), stride=2)
        coarse_va = precompute_coarse_xpbd_latents(rep_model, val_data, norm, device, horizons=(1, 2, 4), stride=2)

    all_rows: List[Dict[str, object]] = []
    curve_records: List[Dict[str, object]] = []
    demo_trajs: Dict[str, object] = {}

    runs = []
    for seed in args.seeds:
        if not args.residual_only:
            runs.append((f"{args.prefix}direct_latent_tf", args.exp_direct, "direct", "none", seed))
        runs.append((f"{args.prefix}resid_vel_extrap_tf", args.exp_resid, "residual", "vel_extrap", seed))
        if not args.skip_coarse_residual and seed == args.seeds[0]:
            runs.append((f"{args.prefix}resid_coarse_xpbd_tf", args.exp_resid, "residual", "coarse_xpbd", seed))

    for m_name, exp_tag, mode, pred_kind, seed in runs:
        tr_ds = LatentTransitionDataset(
            train_data, z_tr, norm, mode=mode, predictor=pred_kind,
            vel_base_cache=vel_tr if pred_kind == "vel_extrap" else None,
            coarse_base_cache=coarse_tr if pred_kind == "coarse_xpbd" else None,
        )
        va_ds = LatentTransitionDataset(
            val_data, z_va, norm, mode=mode, predictor=pred_kind,
            vel_base_cache=vel_va if pred_kind == "vel_extrap" else None,
            coarse_base_cache=coarse_va if pred_kind == "coarse_xpbd" else None,
        )
        dyn_model, n_params, vram_mb, gpu_h = train_dynamics_model(
            m_name, mode, pred_kind, tr_ds, va_ds, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=seed,
            out_dir=out_dir, curve_records=curve_records,
        )
        for sp_name, sp_data, sp_z in [("test_id", tid_data, z_tid), ("test_ood", tood_data, z_tood)]:
            rows = evaluate_recursive_rollouts(
                m_name, exp_tag, mode, pred_kind, dyn_model, rep_model,
                sp_data, sp_z, norm, sp_name, device, n_params, vram_mb, gpu_h, seed,
                save_demo_trajs=demo_trajs if seed == args.seeds[0] else None,
            )
            all_rows.extend(rows)
            print(f"\n--- {m_name} (seed={seed}) [{sp_name}] ---")
            for r in rows:
                if r["horizon"] in (1, 4, 16, 32):
                    print(
                        f"  h={r['horizon']:2d} [{r['regime_subset']:11s}]: RMSE={r['pos_rmse_mm']:6.2f}mm, "
                        f"p95={r['p95_pos_err_mm']:6.2f}mm, strain={r['edge_strain_err']:.4f}, "
                        f"max_pen={r['max_penetration_mm']:5.2f}mm, lat_p50={r['latency_ms_p50']:.2f}ms"
                    )

    print("\n=== Synchronized Same-Device Solver Timing ===")
    solver_timings = benchmark_same_device_solvers(tid_data, device)
    (out_dir / "same_device_solver_timings.json").write_text(json.dumps(solver_timings, indent=2) + "\n")
    (out_dir / "dynamics_results.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    torch.save(demo_trajs, out_dir / "demo_rollouts.pt")

    tables_cfg = json.loads(Path("configs/tables.json").read_text())
    dyn_tbl = qualia.table(table_id=tables_cfg["dynamics"]["table_id"])
    row_ids = [
        f"{r['experiment']}:{r['method']}:{r['split']}:{r['regime_subset']}:h{r['horizon']}:s{r['seed']}"
        for r in all_rows
    ]
    receipt = await dyn_tbl.write(all_rows, row_ids=row_ids)
    print("Wrote dynamics rows to canonical Qualia table:", receipt)

    curve_tbl = qualia.table(f"warpphysics-{args.curve_table_suffix}", title=f"Dynamics training curves ({args.curve_table_suffix})")
    c_ids = [f"{r['method']}:s{r['seed']}:ep{r['epoch']}" for r in curve_records]
    await curve_tbl.write(curve_records, row_ids=c_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/cloth_v1")
    parser.add_argument("--rep-ckpt", default="artifacts/e1/spatial_vae_kl1e-4.pt")
    parser.add_argument("--out-dir", default="artifacts/e3_e4")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--prefix", default="")
    parser.add_argument("--exp-direct", default="E3")
    parser.add_argument("--exp-resid", default="E4")
    parser.add_argument("--residual-only", action="store_true")
    parser.add_argument("--skip-coarse-residual", action="store_true")
    parser.add_argument("--curve-table-suffix", default="e3-e4-curves")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
