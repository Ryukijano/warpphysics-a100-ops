"""Phase 2: Causal Neural Dynamics Models (D0-D3), Recursive Stability & Matched-Hardware Evaluation.

Audited, verified implementation of Phase 2 (`sources/warpphysics_phase2_spec.md`):
  - D0: FullSpaceResidualCNN (32x32 U-Net direct physical residual over velocity+gravity; 0 VAE params)
  - D1: Absolute-state Direct Latent Transformer (predicts z_{t+1} directly; frozen R2 VAE)
  - D2: Absolute-state Latent Residual Transformer (z_pred = z_base + r_pred; frozen R2 VAE)
  - D3: Dedicated Residual VAE Transformer (predicts z_res decoded ONLY into physical residual by
        frozen R4 resid_vae_8x8x16 and added to velocity+gravity; strictly causal history)

Recursive stability comparison (D0 and D3):
  - 1step_tf        : 1-step teacher-forced training
  - 2step_rec       : 2-step differentiable recursive training (consistent pos+vel)
  - 4step_rec_noise : 4-step differentiable recursive training + small physical/latent perturbation

Strict scientific safeguards:
  - Exact same trajectory-disjoint splits (`data/cloth_v1`) and anchor windows `(10, 40, 75, 110, 140)`
    across numerical baselines and D0-D3.
  - Structural zero future data leakage: rollout functions accept ONLY observed 4-frame history
    `[t0-3..t0]` and known causal controls `[t0..t0+H]`; no cached future latents/residuals/contacts.
  - Both predicted positions and velocities evolve consistently with zero GT refresh.
  - Checkpoints selected exclusively on `val` (never `test_id` or `test_ood`), with post-save reload check.
  - Non-finite loss/grad guards, throughput/VRAM/GPU-hour logging, and live streaming to Qualia tables.
  - True pooled vertex p95 (plus explicitly labeled mean-of-per-frame p95 for comparison to E2).
  - Full regime breakdown: `all`, `contact`, `non_contact`, `contact_onset`, `contact_separation`,
    and `contact_transition`.
  - Parameter counts include frozen representation components (with exact dynamics/rep breakdown).
  - Synchronized matched-hardware end-to-end latency (p50/p95) measured on BOTH L4 GPU and CPU
    for numerical solvers (`auth_xpbd_6x8`, `coarse_xpbd_2x4`, `coarse_xpbd_1x2`, `vel_gravity_extrap`)
    and all neural models.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

_FINAL = {}
BIG_C = {}
BIG_T = {}
BM = {"m": 1.0}


def _model_config(arch: str) -> Dict[str, int]:
    """Effective architecture settings, including shape-neutral ones (n_heads) a strict weight load cannot check."""
    if arch == "D0":
        return {"base_ch": int(BIG_C.get("base_ch", 64))}
    return {
        "d_model": int(BIG_T.get("d_model", 192)),
        "n_layers": int(BIG_T.get("n_layers", 4)),
        "n_heads": int(BIG_T.get("n_heads", 6)),
        "mlp_ratio": int(BIG_T.get("mlp_ratio", 4)),
    }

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
from warpphysics.models.residual_models import (
    DedicatedResidualLatentTransformer,
    FullSpaceResidualCNN,
    build_spatial_conditioning_fullres,
)
from warpphysics.models.vae import SpatialClothVAE, count_parameters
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


EVAL_HORIZONS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)
ANCHOR_STARTS: Tuple[int, ...] = (10, 40, 75, 110, 140)
ALL_REGIMES: Tuple[str, ...] = (
    "all",
    "contact",
    "non_contact",
    "contact_onset",
    "contact_separation",
    "contact_transition",
)
CURVE_TABLE_NAME = "phase2-dynamics-training-curves"
DETAIL_TABLE_NAME = "phase2-dynamics-details"


def count_all_parameters(module: Optional[nn.Module]) -> int:
    """Count all parameters (trainable + frozen) in a module."""
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters())


def material_from_vec(vec: torch.Tensor) -> MaterialParams:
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


def load_frozen_vae(ckpt_path: Path, device: torch.device) -> Tuple[SpatialClothVAE, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ch = int(ckpt.get("latent_channels", 16))
    model = SpatialClothVAE(in_channels=6, latent_channels=ch, channels=(64, 128, 128)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def get_param_breakdown(
    arch_kind: str,
    dyn_model: nn.Module,
    abs_vae: Optional[SpatialClothVAE],
    res_vae: Optional[SpatialClothVAE],
) -> Dict[str, int]:
    """Return exact dynamics, active-inference representation, and total checkpoint param counts."""
    dyn_p = count_all_parameters(dyn_model)
    if arch_kind == "D0":
        return {
            "dynamics_params": dyn_p,
            "rep_params_active": 0,
            "rep_params_total": 0,
            "total_params": dyn_p,
        }
    abs_total = count_all_parameters(abs_vae)
    if arch_kind in ("D1", "D2"):
        return {
            "dynamics_params": dyn_p,
            "rep_params_active": abs_total,
            "rep_params_total": abs_total,
            "total_params": dyn_p + abs_total,
        }
    if arch_kind == "D3":
        assert abs_vae is not None and res_vae is not None
        # At causal inference, D3 calls abs_vae.encoder + to_mu (for initial 4 frames, V_base, V_next),
        # res_vae.encoder + to_mu (for initial 3 past residuals), and res_vae.decoder (each rollout step).
        abs_enc_p = count_all_parameters(abs_vae.encoder) + count_all_parameters(abs_vae.to_mu)
        res_active_p = (
            count_all_parameters(res_vae.encoder)
            + count_all_parameters(res_vae.to_mu)
            + count_all_parameters(res_vae.decoder)
        )
        res_total = count_all_parameters(res_vae)
        return {
            "dynamics_params": dyn_p,
            "rep_params_active": abs_enc_p + res_active_p,
            "rep_params_total": abs_total + res_total,
            "total_params": dyn_p + abs_total + res_total,
        }
    raise ValueError(f"Unknown arch_kind={arch_kind}")


def build_gpu_split_pack(
    data: Dict[str, Any],
    abs_norm: NormalizationStats,
    device: torch.device,
) -> Dict[str, Any]:
    """Move compact split tensors to GPU once to eliminate DataLoader bottleneck."""
    return {
        "V": data["V"].to(device, dtype=torch.float32),
        "Vdot": data["Vdot"].to(device, dtype=torch.float32),
        "V_rest": data["V_rest"].to(device, dtype=torch.float32),
        "pinned_mask": data["pinned_mask"].to(device, dtype=torch.bool),
        "material": abs_norm.normalize_material(data["material_params"]).to(device, dtype=torch.float32),
        "wind": (data["wind"] / abs_norm.wind_std).to(device, dtype=torch.float32),
        "collider": data["collider"].to(device, dtype=torch.float32),
        "collider_type": data["collider_type"].to(device, dtype=torch.long),
        "ground_y": data["ground_y"].to(device, dtype=torch.float32),
        "dt": float(data["dt"]),
        "H": int(data["H"]),
        "W": int(data["W"]),
    }


TRAIN_REGIMES = ("smooth_no_contact", "static_sphere", "moving_sphere")


def train_subset_indices(regimes: Sequence[str], n: int) -> Tuple[List[int], Dict[str, int]]:
    """Deterministic regime-stratified subset of a training split (no RNG).

    Counts follow scripts/gen_scaled_v2.py: n_static = n_moving = round(n*62/180), n_smooth = the rest.
    The first trajectories of each regime in file order are kept. Returns sorted indices and counts.
    """
    unknown = sorted(set(regimes) - set(TRAIN_REGIMES))
    if unknown:
        raise ValueError(f"train split has regimes {unknown}; --train-subset knows only {TRAIN_REGIMES}")
    n_s = round(n * 62 / 180)
    want = {"smooth_no_contact": n - 2 * n_s, "static_sphere": n_s, "moving_sphere": n_s}
    if n <= 0 or min(want.values()) < 1:
        raise ValueError(f"--train-subset {n} is too small for a stratified subset ({want})")
    picked: List[int] = []
    for reg, cnt in want.items():
        idx = [i for i, r in enumerate(regimes) if r == reg][:cnt]
        if len(idx) < cnt:
            raise ValueError(f"--train-subset {n} needs {cnt} {reg} trajectories; the split has {len(idx)}")
        picked += idx
    return sorted(picked), want


def subset_split(data: Dict[str, Any], idx: Sequence[int]) -> Dict[str, Any]:
    """Keep trajectories idx of a split dict: tensors and lists whose length is the trajectory count K."""
    K = int(data["V"].shape[0])
    it = torch.tensor(list(idx), dtype=torch.long)
    out: Dict[str, Any] = {}
    for k, v in data.items():
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == K:
            out[k] = v.index_select(0, it)
        elif isinstance(v, list) and len(v) == K:
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v
    return out


def _d0_step(
    model: FullSpaceResidualCNN,
    V_hist: torch.Tensor,  # (B, 4, N, 3)
    Vd_hist: torch.Tensor,  # (B, 4, N, 3)
    V_rest: torch.Tensor,  # (B, N, 3)
    pinned: torch.Tensor,  # (B, N)
    mat_norm: torch.Tensor,
    w_prev: torch.Tensor,
    w_cur: torch.Tensor,
    col_prev: torch.Tensor,
    col_cur: torch.Tensor,
    ctype: torch.Tensor,
    gy: torch.Tensor,
    abs_d: NormalizationStats,
    res_d: NormalizationStats,
    dt: float,
    H: int,
    W: int,
    use_bf16: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One strictly causal differentiable D0 step. Returns (V_next, Vd_next) in FP32."""
    B = V_hist.shape[0]
    V_t, Vd_t = V_hist[:, -1], Vd_hist[:, -1]
    V_base, Vd_base = predict_vel_gravity(V_t, Vd_t, pinned, dt=dt, pinned_pos=V_rest)

    x_ctx = abs_d.normalize_grid(states_to_grid(V_hist, V_rest.unsqueeze(1), Vd_hist, H, W))
    x_base = abs_d.normalize_grid(states_to_grid(V_base, V_rest, Vd_base, H, W))
    scond32 = build_spatial_conditioning_fullres(V_base, pinned, col_cur, ctype, gy, H, W)
    cond = build_dynamics_conditioning(
        mat_norm, w_prev, w_cur, col_prev, col_cur, ctype, torch.ones(B, device=V_t.device)
    )
    with torch.autocast(device_type=V_t.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        r_norm_pred = model(x_ctx, x_base, scond32, cond)

    r_raw = res_d.denormalize_grid(r_norm_pred.float())
    r_flat = r_raw.permute(0, 2, 3, 1).reshape(B, H * W, 6)
    V_next = V_base + r_flat[..., :3]
    Vd_next = Vd_base + r_flat[..., 3:]
    pin_b = pinned.unsqueeze(-1)
    V_next = torch.where(pin_b, V_rest, V_next)
    Vd_next = torch.where(pin_b, torch.zeros_like(Vd_next), Vd_next)
    return V_next, Vd_next


@torch.no_grad()
def causal_rollout_batch(
    arch_kind: str,
    model: nn.Module,
    abs_vae: Optional[SpatialClothVAE],
    res_vae: Optional[SpatialClothVAE],
    V_obs: torch.Tensor,  # (B, 4, N, 3) ONLY observed frames [t0-3..t0]
    Vd_obs: torch.Tensor,  # (B, 4, N, 3) ONLY observed velocities [t0-3..t0]
    V_rest: torch.Tensor,  # (B, N, 3)
    pinned: torch.Tensor,  # (B, N) bool
    mat_norm: torch.Tensor,  # (B, 6)
    wind_seq: torch.Tensor,  # (B, H_max+1, 3) causal wind [t0..t0+H_max]
    col_seq: torch.Tensor,  # (B, H_max+1, 12) causal collider [t0..t0+H_max]
    ctype: torch.Tensor,  # (B,)
    gy: torch.Tensor,  # (B,)
    abs_d: NormalizationStats,
    res_d: NormalizationStats,
    dt: float,
    H: int,
    W: int,
    horizon: int,
    use_bf16: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal batched autoregressive rollout. Zero future state inputs possible!

    Returns:
      - ``V_pred_seq``: ``(B, horizon, N, 3)`` predicted positions for t0+1 .. t0+horizon
      - ``Vd_pred_seq``: ``(B, horizon, N, 3)`` predicted velocities for t0+1 .. t0+horizon
    """
    B, _, N, _ = V_obs.shape
    device = V_obs.device
    V_preds: List[torch.Tensor] = []
    Vd_preds: List[torch.Tensor] = []

    if arch_kind == "D0":
        V_hist = V_obs.clone()
        Vd_hist = Vd_obs.clone()
        for h in range(horizon):
            V_next, Vd_next = _d0_step(
                model,
                V_hist,
                Vd_hist,
                V_rest,
                pinned,
                mat_norm,
                wind_seq[:, h],
                wind_seq[:, h + 1],
                col_seq[:, h],
                col_seq[:, h + 1],
                ctype,
                gy,
                abs_d,
                res_d,
                dt,
                H,
                W,
                use_bf16,
            )
            V_preds.append(V_next)
            Vd_preds.append(Vd_next)
            V_hist = torch.cat([V_hist[:, 1:], V_next.unsqueeze(1)], dim=1)
            Vd_hist = torch.cat([Vd_hist[:, 1:], Vd_next.unsqueeze(1)], dim=1)

    elif arch_kind in ("D1", "D2"):
        assert abs_vae is not None
        x_obs = abs_d.normalize_grid(states_to_grid(V_obs, V_rest.unsqueeze(1), Vd_obs, H, W))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            z_abs_buf = abs_vae.encode_mean(x_obs.reshape(B * 4, 6, H, W)).float().reshape(B, 4, 16, 8, 8)
        V_cur = V_obs[:, -1].clone()
        Vd_cur = Vd_obs[:, -1].clone()
        pin_b = pinned.unsqueeze(-1)
        ones = torch.ones(B, device=device)

        for h in range(horizon):
            if arch_kind == "D2":
                V_base, Vd_base = predict_vel_gravity(V_cur, Vd_cur, pinned, dt=dt, pinned_pos=V_rest)
                xb = abs_d.normalize_grid(states_to_grid(V_base, V_rest, Vd_base, H, W))
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    z_base = abs_vae.encode_mean(xb).float()
                V_ref_s = V_base
            else:
                z_base = None
                V_ref_s = V_cur

            cond = build_dynamics_conditioning(
                mat_norm, wind_seq[:, h], wind_seq[:, h + 1], col_seq[:, h], col_seq[:, h + 1], ctype, ones
            )
            scond = build_spatial_conditioning(V_ref_s, pinned, col_seq[:, h + 1], ctype, gy, H, W)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_pred, _ = model(z_abs_buf, cond, scond, z_base=z_base)
                xh = abs_vae.decode(z_pred)
            V_next, Vd_next = grid_to_states(abs_d.denormalize_grid(xh.float()), V_rest)
            V_next = torch.where(pin_b, V_rest, V_next)
            Vd_next = torch.where(pin_b, torch.zeros_like(Vd_next), Vd_next)

            V_preds.append(V_next)
            Vd_preds.append(Vd_next)
            # Re-encode consistent post-clamped state or shift latent buffer: keep latent shift matching training
            z_abs_buf = torch.cat([z_abs_buf[:, 1:], z_pred.float().unsqueeze(1)], dim=1)
            V_cur, Vd_cur = V_next, Vd_next

    elif arch_kind == "D3":
        assert abs_vae is not None and res_vae is not None
        res_ch = int(res_vae.latent_channels)
        x_obs = abs_d.normalize_grid(states_to_grid(V_obs, V_rest.unsqueeze(1), Vd_obs, H, W))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            z_abs_buf = abs_vae.encode_mean(x_obs.reshape(B * 4, 6, H, W)).float().reshape(B, 4, 16, 8, 8)
        # Strictly causal past residuals from ONLY observed transitions 0->1, 1->2, 2->3
        Vb_p, Vdb_p = predict_vel_gravity(
            V_obs[:, :3],
            Vd_obs[:, :3],
            pinned.unsqueeze(1).expand(B, 3, N),
            dt=dt,
            pinned_pos=V_rest.unsqueeze(1).expand(B, 3, N, 3),
        )
        r_p_raw = (
            torch.cat([V_obs[:, 1:4] - Vb_p, Vd_obs[:, 1:4] - Vdb_p], dim=-1)
            .reshape(B, 3, H, W, 6)
            .permute(0, 1, 4, 2, 3)
            .contiguous()
        )
        r_p_norm = res_d.normalize_grid(r_p_raw)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            z_res_buf = res_vae.encode_mean(r_p_norm.reshape(B * 3, 6, H, W)).float().reshape(B, 3, res_ch, 8, 8)

        V_cur = V_obs[:, -1].clone()
        Vd_cur = Vd_obs[:, -1].clone()
        pin_b = pinned.unsqueeze(-1)
        ones = torch.ones(B, device=device)

        for h in range(horizon):
            V_base, Vd_base = predict_vel_gravity(V_cur, Vd_cur, pinned, dt=dt, pinned_pos=V_rest)
            xb = abs_d.normalize_grid(states_to_grid(V_base, V_rest, Vd_base, H, W))
            cond = build_dynamics_conditioning(
                mat_norm, wind_seq[:, h], wind_seq[:, h + 1], col_seq[:, h], col_seq[:, h + 1], ctype, ones
            )
            scond = build_spatial_conditioning(V_base, pinned, col_seq[:, h + 1], ctype, gy, H, W)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_ab = abs_vae.encode_mean(xb).float()
                z_rp = model(z_abs_buf, z_res_buf, z_ab, cond, scond)
                r_hat_norm = res_vae.decode(z_rp)
            r_raw = res_d.denormalize_grid(r_hat_norm.float()).permute(0, 2, 3, 1).reshape(B, N, 6)
            V_next = torch.where(pin_b, V_rest, V_base + r_raw[..., :3])
            Vd_next = torch.where(pin_b, torch.zeros_like(Vd_base), Vd_base + r_raw[..., 3:])

            V_preds.append(V_next)
            Vd_preds.append(Vd_next)

            xn = abs_d.normalize_grid(states_to_grid(V_next, V_rest, Vd_next, H, W))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_abs_next = abs_vae.encode_mean(xn).float()
            z_abs_buf = torch.cat([z_abs_buf[:, 1:], z_abs_next.unsqueeze(1)], dim=1)
            z_res_buf = torch.cat([z_res_buf[:, 1:], z_rp.float().unsqueeze(1)], dim=1)
            V_cur, Vd_cur = V_next, Vd_next
    else:
        raise ValueError(f"Unknown arch_kind={arch_kind}")

    return torch.stack(V_preds, dim=1), torch.stack(Vd_preds, dim=1)


@torch.no_grad()
def fast_val_rollout_rmse(
    arch_kind: str,
    model: nn.Module,
    abs_vae: Optional[SpatialClothVAE],
    res_vae: Optional[SpatialClothVAE],
    val_pack: Dict[str, Any],
    abs_d: NormalizationStats,
    res_d: NormalizationStats,
    use_bf16: bool,
    chunk_size: int = 95,
) -> Dict[str, float]:
    """Fast batched causal rollout on ALL 190 validation anchor windows (horizons 1, 4, 16, 32)."""
    model.eval()
    K, T = val_pack["V"].shape[0], val_pack["V"].shape[1]
    max_h = 32
    starts = [s for s in ANCHOR_STARTS if s + max_h < T]
    pairs = [(k, t0) for k in range(K) for t0 in starts]

    sq_by_h = {h: [] for h in (1, 4, 16, 32)}
    for i0 in range(0, len(pairs), chunk_size):
        sub = pairs[i0 : i0 + chunk_size]
        ks = torch.tensor([p[0] for p in sub], device=val_pack["V"].device)
        t0s = [p[1] for p in sub]
        V_obs = torch.stack([val_pack["V"][k, t0 - 3 : t0 + 1] for k, t0 in sub], dim=0)
        Vd_obs = torch.stack([val_pack["Vdot"][k, t0 - 3 : t0 + 1] for k, t0 in sub], dim=0)
        wind_seq = torch.stack([val_pack["wind"][k, t0 : t0 + max_h + 1] for k, t0 in sub], dim=0)
        col_seq = torch.stack([val_pack["collider"][k, t0 : t0 + max_h + 1] for k, t0 in sub], dim=0)
        V_gt_seq = torch.stack([val_pack["V"][k, t0 + 1 : t0 + max_h + 1] for k, t0 in sub], dim=0)

        V_pred_seq, _ = causal_rollout_batch(
            arch_kind=arch_kind,
            model=model,
            abs_vae=abs_vae,
            res_vae=res_vae,
            V_obs=V_obs,
            Vd_obs=Vd_obs,
            V_rest=val_pack["V_rest"][ks],
            pinned=val_pack["pinned_mask"][ks],
            mat_norm=val_pack["material"][ks],
            wind_seq=wind_seq,
            col_seq=col_seq,
            ctype=val_pack["collider_type"][ks],
            gy=val_pack["ground_y"][ks],
            abs_d=abs_d,
            res_d=res_d,
            dt=val_pack["dt"],
            H=val_pack["H"],
            W=val_pack["W"],
            horizon=max_h,
            use_bf16=use_bf16,
        )
        for h in (1, 4, 16, 32):
            err_mm = torch.linalg.norm(V_pred_seq[:, h - 1] - V_gt_seq[:, h - 1], dim=-1) * 1000.0
            sq_by_h[h].append((err_mm ** 2).mean(dim=-1))

    out = {}
    for h in (1, 4, 16, 32):
        all_sq = torch.cat(sq_by_h[h], dim=0)
        out[f"val_h{h}_rmse_mm"] = float(torch.sqrt(all_sq.mean()).item())
    # Geometric mean across horizons balances 1-step sharpness and 32-step stability
    out["val_rollout_gmean_mm"] = float(
        (
            max(out["val_h1_rmse_mm"], 1e-6)
            * max(out["val_h4_rmse_mm"], 1e-6)
            * max(out["val_h16_rmse_mm"], 1e-6)
            * max(out["val_h32_rmse_mm"], 1e-6)
        )
        ** 0.25
    )
    return out


def verify_checkpoint_roundtrip(
    model_cls: Any,
    model_kwargs: Dict[str, Any],
    ckpt_path: Path,
    orig_model: nn.Module,
) -> None:
    """Reload saved checkpoint into fresh instance and assert exact parameter equality."""
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fresh = model_cls(**model_kwargs)
    fresh.load_state_dict(loaded["state_dict"])
    fresh.eval()
    for (k1, p1), (k2, p2) in zip(orig_model.state_dict().items(), fresh.state_dict().items()):
        assert k1 == k2
        if not torch.equal(p1.detach().cpu(), p2.detach().cpu()):
            raise RuntimeError(f"Checkpoint roundtrip mismatch in {ckpt_path} key={k1}")


@torch.no_grad()
def precompute_vel_extrap_latents_fast(
    abs_vae: SpatialClothVAE,
    data: Dict[str, Any],
    abs_norm: NormalizationStats,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute 1-step velocity+gravity encoded latents (K, T-1, 16, 8, 8) and V_base (K, T-1, N, 3)."""
    K, T, N, _ = data["V"].shape
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    V_t = data["V"][:, :-1]
    Vd_t = data["Vdot"][:, :-1]
    pin = data["pinned_mask"].unsqueeze(1).expand(K, T - 1, N)
    V_rest = data["V_rest"].unsqueeze(1).expand(K, T - 1, N, 3)
    V_base, Vd_base = predict_vel_gravity(V_t, Vd_t, pin, dt=dt, pinned_pos=V_rest)
    x_raw = states_to_grid(V_base, V_rest, Vd_base, H, W)
    x_norm = abs_norm.normalize_grid(x_raw).reshape(-1, 6, H, W)
    mus = []
    for i0 in range(0, x_norm.shape[0], 512):
        xb = x_norm[i0 : i0 + 512].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            mu = abs_vae.encode_mean(xb)
        mus.append(mu.float().cpu())
    z_base = torch.cat(mus, dim=0).reshape(K, T - 1, 16, 8, 8)
    return z_base, V_base


async def train_d0_cnn(
    tag: str,
    train_pack: Dict[str, Any],
    val_pack: Dict[str, Any],
    abs_norm: NormalizationStats,
    res_norm: NormalizationStats,
    device: torch.device,
    rollout_steps: int,
    input_noise_std: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
    curve_tbl: Any,
    init_ckpt: Optional[Path] = None,
    max_batches_per_epoch: Optional[int] = None,
    select_by_rollout: bool = False,
) -> Tuple[FullSpaceResidualCNN, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = FullSpaceResidualCNN(**BIG_C).to(device)
    if init_ckpt is not None and init_ckpt.exists():
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"Warm-initialized {tag} from {init_ckpt}")

    n_params = count_all_parameters(model)
    print(
        f"\n=== Training {tag} (D0 FullSpaceResidualCNN, S={rollout_steps}, noise={input_noise_std}, "
        f"epochs={epochs}, bs={batch_size}, lr={lr}, params={n_params:,}) ==="
    )

    K_tr, T_tr = train_pack["V"].shape[0], train_pack["V"].shape[1]
    K_va, T_va = val_pack["V"].shape[0], val_pack["V"].shape[1]
    stride = 1 if rollout_steps == 1 else 2

    tr_pairs = torch.tensor(
        [(k, t) for k in range(K_tr) for t in range(3, T_tr - rollout_steps, stride)],
        dtype=torch.long,
        device=device,
    )
    va_pairs = torch.tensor(
        [(k, t) for k in range(K_va) for t in range(3, T_va - rollout_steps, 2)],
        dtype=torch.long,
        device=device,
    )
    n_tr = tr_pairs.shape[0]
    n_va = va_pairs.shape[0]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    abs_d, res_d = abs_norm.to(device), res_norm.to(device)
    dt = train_pack["dt"]
    H, W = train_pack["H"], train_pack["W"]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    win_offs = torch.arange(-3, 1 + rollout_steps, device=device)  # (4+S,)
    ctrl_offs = torch.arange(0, 1 + rollout_steps, device=device)  # (1+S,)

    best_score = float("inf")
    best_ep = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_roll: Dict[str, float] = {}
    t_start_all = time.perf_counter()

    for ep in tqdm(range(1, epochs + 1), desc=f"Train {tag}"):
        ep_t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_sum, n_b, n_samples = 0.0, 0, 0

        for i0 in range(0, n_tr - batch_size + 1, batch_size):
            if max_batches_per_epoch is not None and n_b >= max_batches_per_epoch:
                break
            idx = perm[i0 : i0 + batch_size]
            ks = tr_pairs[idx, 0]
            ts = tr_pairs[idx, 1]
            t_win = ts.unsqueeze(1) + win_offs.unsqueeze(0)  # (B, 4+S)
            t_ctrl = ts.unsqueeze(1) + ctrl_offs.unsqueeze(0)  # (B, 1+S)
            ks_w = ks.unsqueeze(1)

            V_win = train_pack["V"][ks_w, t_win]
            Vd_win = train_pack["Vdot"][ks_w, t_win]
            V_rest = train_pack["V_rest"][ks]
            pinned = train_pack["pinned_mask"][ks]
            mat = train_pack["material"][ks]
            w_win = train_pack["wind"][ks_w, t_ctrl]
            c_win = train_pack["collider"][ks_w, t_ctrl]
            ctype = train_pack["collider_type"][ks]
            gy = train_pack["ground_y"][ks]

            V_hist = V_win[:, :4].clone()
            Vd_hist = Vd_win[:, :4].clone()
            if input_noise_std > 0.0:
                pin4 = pinned[:, None, :, None]
                # Spatially mild noise scaled to physical displacement & velocity scales
                V_hist = torch.where(pin4, V_hist, V_hist + input_noise_std * torch.randn_like(V_hist))
                Vd_hist = torch.where(
                    pin4, Vd_hist, Vd_hist + (input_noise_std * 20.0) * torch.randn_like(Vd_hist)
                )

            opt.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            for s in range(rollout_steps):
                V_next, Vd_next = _d0_step(
                    model,
                    V_hist,
                    Vd_hist,
                    V_rest,
                    pinned,
                    mat,
                    w_win[:, s],
                    w_win[:, s + 1],
                    c_win[:, s],
                    c_win[:, s + 1],
                    ctype,
                    gy,
                    abs_d,
                    res_d,
                    dt,
                    H,
                    W,
                    use_bf16,
                )
                V_gt = V_win[:, 4 + s]
                Vd_gt = Vd_win[:, 4 + s]
                pos_l = F.mse_loss((V_next - V_gt) / res_d.disp_std.view(1, 1, 3), torch.zeros_like(V_gt))
                vel_l = F.mse_loss((Vd_next - Vd_gt) / res_d.vel_std.view(1, 1, 3), torch.zeros_like(Vd_gt))
                total_loss = total_loss + (pos_l + 0.5 * vel_l) / float(rollout_steps)

                V_hist = torch.cat([V_hist[:, 1:], V_next.unsqueeze(1)], dim=1)
                Vd_hist = torch.cat([Vd_hist[:, 1:], Vd_next.unsqueeze(1)], dim=1)

            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite training loss in {tag} epoch {ep} batch {n_b}")
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

            tr_sum += float(total_loss.item())
            n_b += 1
            n_samples += batch_size

        sched.step()
        _FINAL[tag] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Validation S-step loss + full 32-frame validation rollout
        model.eval()
        va_sum, n_vb = 0.0, 0
        with torch.no_grad():
            for i0 in range(0, n_va, 128):
                if max_batches_per_epoch is not None and n_vb >= max_batches_per_epoch:
                    break
                ks = va_pairs[i0 : i0 + 128, 0]
                ts = va_pairs[i0 : i0 + 128, 1]
                t_win = ts.unsqueeze(1) + win_offs.unsqueeze(0)
                t_ctrl = ts.unsqueeze(1) + ctrl_offs.unsqueeze(0)
                ks_w = ks.unsqueeze(1)
                V_win = val_pack["V"][ks_w, t_win]
                Vd_win = val_pack["Vdot"][ks_w, t_win]
                V_rest = val_pack["V_rest"][ks]
                pinned = val_pack["pinned_mask"][ks]
                mat = val_pack["material"][ks]
                w_win = val_pack["wind"][ks_w, t_ctrl]
                c_win = val_pack["collider"][ks_w, t_ctrl]
                ctype = val_pack["collider_type"][ks]
                gy = val_pack["ground_y"][ks]

                V_hist, Vd_hist = V_win[:, :4], Vd_win[:, :4]
                vl_sum = 0.0
                for s in range(rollout_steps):
                    V_next, Vd_next = _d0_step(
                        model,
                        V_hist,
                        Vd_hist,
                        V_rest,
                        pinned,
                        mat,
                        w_win[:, s],
                        w_win[:, s + 1],
                        c_win[:, s],
                        c_win[:, s + 1],
                        ctype,
                        gy,
                        abs_d,
                        res_d,
                        dt,
                        H,
                        W,
                        use_bf16,
                    )
                    pos_l = F.mse_loss((V_next - V_win[:, 4 + s]) / res_d.disp_std.view(1, 1, 3), torch.zeros_like(V_next))
                    vel_l = F.mse_loss((Vd_next - Vd_win[:, 4 + s]) / res_d.vel_std.view(1, 1, 3), torch.zeros_like(Vd_next))
                    vl_sum += float((pos_l + 0.5 * vel_l).item()) / float(rollout_steps)
                    V_hist = torch.cat([V_hist[:, 1:], V_next.unsqueeze(1)], dim=1)
                    Vd_hist = torch.cat([Vd_hist[:, 1:], Vd_next.unsqueeze(1)], dim=1)
                va_sum += vl_sum
                n_vb += 1

        val_loss = va_sum / max(1, n_vb)
        val_roll = fast_val_rollout_rmse("D0", model, None, None, val_pack, abs_d, res_d, use_bf16)
        if not math.isfinite(val_loss) or not math.isfinite(val_roll["val_h32_rmse_mm"]):
            raise RuntimeError(f"Non-finite validation metric in {tag} epoch {ep}")

        sel_metric = val_roll["val_rollout_gmean_mm"] if select_by_rollout else val_loss
        if sel_metric < best_score:
            best_score = sel_metric
            best_ep = ep
            best_val_roll = dict(val_roll)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_sec = time.perf_counter() - ep_t0
        gpu_h_cum = (time.perf_counter() - t_start_all) / 3600.0 if device.type == "cuda" else 0.0
        rec = {
            "method": tag,
            "arch": "D0",
            "seed": int(seed),
            "epoch": int(ep),
            "train_loss": float(tr_sum / max(1, n_b)),
            "val_loss": float(val_loss),
            "val_h1_rmse_mm": float(val_roll["val_h1_rmse_mm"]),
            "val_h4_rmse_mm": float(val_roll["val_h4_rmse_mm"]),
            "val_h16_rmse_mm": float(val_roll["val_h16_rmse_mm"]),
            "val_h32_rmse_mm": float(val_roll["val_h32_rmse_mm"]),
            "val_rollout_gmean_mm": float(val_roll["val_rollout_gmean_mm"]),
            "lr": float(sched.get_last_lr()[0]),
            "epoch_sec": float(ep_sec),
            "samples_per_sec": float(n_samples / max(ep_sec, 1e-6)),
            "gpu_hours_cum": float(gpu_h_cum),
        }
        if curve_tbl is not None:
            await curve_tbl.write([rec], row_ids=[f"{tag}:s{seed}:ep{ep}"])
        if ep in (1, 5, 10, 15, 20, epochs) or ep % 5 == 0:
            print(
                f"  ep {ep:3d}/{epochs} ({ep_sec:.1f}s, {rec['samples_per_sec']:.0f} samp/s): "
                f"tr={rec['train_loss']:.4f} va={val_loss:.4f} | "
                f"val_roll h1={val_roll['val_h1_rmse_mm']:.2f} h4={val_roll['val_h4_rmse_mm']:.2f} "
                f"h16={val_roll['val_h16_rmse_mm']:.2f} h32={val_roll['val_h32_rmse_mm']:.2f} mm "
                f"(best_ep={best_ep})"
            )

    if curve_tbl is not None:
        await curve_tbl.flush()

    assert best_state is not None
    train_s = time.perf_counter() - t_start_all
    gpu_h = float(train_s / 3600.0 if device.type == "cuda" else 0.0)
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0)

    model.load_state_dict(best_state)
    model.eval()
    ckpt_path = out_dir / f"{tag}_s{seed}.pt"
    torch.save({"state_dict": _FINAL.get(tag), "tag": tag, "is_final": True, "seed": seed}, out_dir / f"{tag}_final_s{seed}.pt")
    torch.save(
        {
            "tag": tag,
            "arch": "D0",
            "model_config": _model_config("D0"),
            "dynamics_params": n_params,
            "total_params": n_params,
            "rollout_steps": rollout_steps,
            "input_noise_std": input_noise_std,
            "seed": seed,
            "best_epoch": best_ep, "is_warm_start": bool(best_ep == 0),
            "best_val_rollout": best_val_roll,
            "train_seconds": train_s,
            "gpu_hours": gpu_h,
            "peak_vram_mb": peak_vram,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    verify_checkpoint_roundtrip(FullSpaceResidualCNN, dict(BIG_C), ckpt_path, model)
    return model, {
        "ckpt_path": str(ckpt_path),
        "best_epoch": best_ep, "is_warm_start": bool(best_ep == 0),
        "best_val_rollout": best_val_roll,
        "peak_vram_mb": peak_vram,
        "gpu_hours": gpu_h,
        "train_seconds": train_s,
    }


async def train_d1_or_d2_transformer(
    tag: str,
    arch_kind: str,  # "D1" or "D2"
    train_pack: Dict[str, Any],
    val_pack: Dict[str, Any],
    z_abs_tr: torch.Tensor,  # (K, T, 16, 8, 8) on GPU
    z_abs_va: torch.Tensor,
    vel_tr: Optional[Tuple[torch.Tensor, torch.Tensor]],  # (z_base, V_base) on GPU
    vel_va: Optional[Tuple[torch.Tensor, torch.Tensor]],
    abs_vae: SpatialClothVAE,
    abs_norm: NormalizationStats,
    res_norm: NormalizationStats,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
    curve_tbl: Any,
    max_batches_per_epoch: Optional[int] = None,
) -> Tuple[LatentDynamicsTransformer, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    mode = "direct" if arch_kind == "D1" else "residual"
    model = LatentDynamicsTransformer(mode=mode).to(device)
    pinfo = get_param_breakdown(arch_kind, model, abs_vae, None)
    print(
        f"\n=== Training {tag} ({arch_kind} mode={mode}, epochs={epochs}, bs={batch_size}, lr={lr}, "
        f"dyn_params={pinfo['dynamics_params']:,}, total_params={pinfo['total_params']:,}) ==="
    )

    K_tr, T_tr = train_pack["V"].shape[0], train_pack["V"].shape[1]
    K_va, T_va = val_pack["V"].shape[0], val_pack["V"].shape[1]
    tr_pairs = torch.tensor([(k, t) for k in range(K_tr) for t in range(3, T_tr - 1)], dtype=torch.long, device=device)
    va_pairs = torch.tensor([(k, t) for k in range(K_va) for t in range(3, T_va - 1)], dtype=torch.long, device=device)
    n_tr, n_va = tr_pairs.shape[0], va_pairs.shape[0]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    abs_d, res_d = abs_norm.to(device), res_norm.to(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ctx_offs = torch.arange(-3, 1, device=device)

    best_val = float("inf")
    best_ep = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_roll: Dict[str, float] = {}
    t_start_all = time.perf_counter()

    for ep in tqdm(range(1, epochs + 1), desc=f"Train {tag}"):
        ep_t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_sum, n_b, n_samples = 0.0, 0, 0

        for i0 in range(0, n_tr - batch_size + 1, batch_size):
            if max_batches_per_epoch is not None and n_b >= max_batches_per_epoch:
                break
            idx = perm[i0 : i0 + batch_size]
            ks = tr_pairs[idx, 0]
            ts = tr_pairs[idx, 1]
            t_ctx = ts.unsqueeze(1) + ctx_offs.unsqueeze(0)
            z_ctx = z_abs_tr[ks.unsqueeze(1), t_ctx]
            z_target = z_abs_tr[ks, ts + 1]
            if mode == "residual":
                assert vel_tr is not None
                z_base = vel_tr[0][ks, ts]
                V_ref = vel_tr[1][ks, ts]
            else:
                z_base = None
                V_ref = train_pack["V"][ks, ts]

            cond = build_dynamics_conditioning(
                train_pack["material"][ks],
                train_pack["wind"][ks, ts],
                train_pack["wind"][ks, ts + 1],
                train_pack["collider"][ks, ts],
                train_pack["collider"][ks, ts + 1],
                train_pack["collider_type"][ks],
                torch.ones(ks.shape[0], device=device),
            )
            scond = build_spatial_conditioning(
                V_ref,
                train_pack["pinned_mask"][ks],
                train_pack["collider"][ks, ts + 1],
                train_pack["collider_type"][ks],
                train_pack["ground_y"][ks],
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_pred, r_pred = model(z_ctx, cond, scond, z_base=z_base)
            if mode == "residual":
                loss = F.mse_loss(r_pred.float(), (z_target - z_base).float())
            else:
                loss = F.mse_loss(z_pred.float(), z_target.float())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {tag} epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tr_sum += float(loss.item())
            n_b += 1
            n_samples += batch_size

        sched.step()
        _FINAL[tag] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.eval()
        va_sum, n_vb = 0.0, 0
        with torch.no_grad():
            for i0 in range(0, n_va, 256):
                if max_batches_per_epoch is not None and n_vb >= max_batches_per_epoch:
                    break
                ks = va_pairs[i0 : i0 + 256, 0]
                ts = va_pairs[i0 : i0 + 256, 1]
                t_ctx = ts.unsqueeze(1) + ctx_offs.unsqueeze(0)
                z_ctx = z_abs_va[ks.unsqueeze(1), t_ctx]
                z_target = z_abs_va[ks, ts + 1]
                if mode == "residual":
                    assert vel_va is not None
                    z_base = vel_va[0][ks, ts]
                    V_ref = vel_va[1][ks, ts]
                else:
                    z_base = None
                    V_ref = val_pack["V"][ks, ts]
                cond = build_dynamics_conditioning(
                    val_pack["material"][ks],
                    val_pack["wind"][ks, ts],
                    val_pack["wind"][ks, ts + 1],
                    val_pack["collider"][ks, ts],
                    val_pack["collider"][ks, ts + 1],
                    val_pack["collider_type"][ks],
                    torch.ones(ks.shape[0], device=device),
                )
                scond = build_spatial_conditioning(
                    V_ref,
                    val_pack["pinned_mask"][ks],
                    val_pack["collider"][ks, ts + 1],
                    val_pack["collider_type"][ks],
                    val_pack["ground_y"][ks],
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    z_pred, _ = model(z_ctx, cond, scond, z_base=z_base)
                va_sum += float(F.mse_loss(z_pred.float(), z_target.float()).item())
                n_vb += 1

        val_loss = va_sum / max(1, n_vb)
        val_roll = fast_val_rollout_rmse(arch_kind, model, abs_vae, None, val_pack, abs_d, res_d, use_bf16)
        if not math.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss in {tag} epoch {ep}")

        if val_loss < best_val:
            best_val = val_loss
            best_ep = ep
            best_val_roll = dict(val_roll)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_sec = time.perf_counter() - ep_t0
        gpu_h_cum = (time.perf_counter() - t_start_all) / 3600.0 if device.type == "cuda" else 0.0
        rec = {
            "method": tag,
            "arch": arch_kind,
            "seed": int(seed),
            "epoch": int(ep),
            "train_loss": float(tr_sum / max(1, n_b)),
            "val_loss": float(val_loss),
            "val_h1_rmse_mm": float(val_roll["val_h1_rmse_mm"]),
            "val_h4_rmse_mm": float(val_roll["val_h4_rmse_mm"]),
            "val_h16_rmse_mm": float(val_roll["val_h16_rmse_mm"]),
            "val_h32_rmse_mm": float(val_roll["val_h32_rmse_mm"]),
            "val_rollout_gmean_mm": float(val_roll["val_rollout_gmean_mm"]),
            "lr": float(sched.get_last_lr()[0]),
            "epoch_sec": float(ep_sec),
            "samples_per_sec": float(n_samples / max(ep_sec, 1e-6)),
            "gpu_hours_cum": float(gpu_h_cum),
        }
        if curve_tbl is not None:
            await curve_tbl.write([rec], row_ids=[f"{tag}:s{seed}:ep{ep}"])
        if ep in (1, 5, 10, 15, 20, epochs) or ep % 5 == 0:
            print(
                f"  ep {ep:3d}/{epochs} ({ep_sec:.1f}s, {rec['samples_per_sec']:.0f} samp/s): "
                f"tr={rec['train_loss']:.5f} va_z={val_loss:.5f} | "
                f"val_roll h1={val_roll['val_h1_rmse_mm']:.2f} h4={val_roll['val_h4_rmse_mm']:.2f} "
                f"h16={val_roll['val_h16_rmse_mm']:.2f} h32={val_roll['val_h32_rmse_mm']:.2f} mm "
                f"(best_ep={best_ep})"
            )

    if curve_tbl is not None:
        await curve_tbl.flush()

    assert best_state is not None
    train_s = time.perf_counter() - t_start_all
    gpu_h = float(train_s / 3600.0 if device.type == "cuda" else 0.0)
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0)

    model.load_state_dict(best_state)
    model.eval()
    ckpt_path = out_dir / f"{tag}_s{seed}.pt"
    torch.save({"state_dict": _FINAL.get(tag), "tag": tag, "is_final": True, "seed": seed}, out_dir / f"{tag}_final_s{seed}.pt")
    torch.save(
        {
            "tag": tag,
            "arch": arch_kind,
            "mode": mode,
            "dynamics_params": pinfo["dynamics_params"],
            "rep_params_active": pinfo["rep_params_active"],
            "rep_params_total": pinfo["rep_params_total"],
            "total_params": pinfo["total_params"],
            "seed": seed,
            "best_epoch": best_ep, "is_warm_start": bool(best_ep == 0),
            "best_val_rollout": best_val_roll,
            "train_seconds": train_s,
            "gpu_hours": gpu_h,
            "peak_vram_mb": peak_vram,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    verify_checkpoint_roundtrip(LatentDynamicsTransformer, {"mode": mode}, ckpt_path, model)
    return model, {
        "ckpt_path": str(ckpt_path),
        "best_epoch": best_ep, "is_warm_start": bool(best_ep == 0),
        "best_val_rollout": best_val_roll,
        "peak_vram_mb": peak_vram,
        "gpu_hours": gpu_h,
        "train_seconds": train_s,
    }


async def train_d3_1step(
    tag: str,
    res_ch: int,
    train_pack: Dict[str, Any],
    val_pack: Dict[str, Any],
    z_abs_tr: torch.Tensor,
    z_abs_va: torch.Tensor,
    z_res_tr: torch.Tensor,
    z_res_va: torch.Tensor,
    vel_tr: Tuple[torch.Tensor, torch.Tensor],
    vel_va: Tuple[torch.Tensor, torch.Tensor],
    abs_vae: SpatialClothVAE,
    res_vae: SpatialClothVAE,
    abs_norm: NormalizationStats,
    res_norm: NormalizationStats,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
    curve_tbl: Any,
    input_noise_std: float = 0.0,
    max_batches_per_epoch: Optional[int] = None,
) -> Tuple[DedicatedResidualLatentTransformer, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = DedicatedResidualLatentTransformer(abs_latent_ch=16, res_latent_ch=res_ch, **BIG_T).to(device)
    pinfo = get_param_breakdown("D3", model, abs_vae, res_vae)
    print(
        f"\n=== Training {tag} (D3 DedicatedResidualLatentTransformer 1-step, res_ch={res_ch}, "
        f"epochs={epochs}, bs={batch_size}, lr={lr}, dyn_params={pinfo['dynamics_params']:,}, "
        f"total_params={pinfo['total_params']:,}) ==="
    )

    K_tr, T_tr = train_pack["V"].shape[0], train_pack["V"].shape[1]
    K_va, T_va = val_pack["V"].shape[0], val_pack["V"].shape[1]
    # t >= 3 so past residuals [t-3, t-2, t-1] use ONLY observed frames [t-3..t]
    tr_pairs = torch.tensor([(k, t) for k in range(K_tr) for t in range(3, T_tr - 1)], dtype=torch.long, device=device)
    va_pairs = torch.tensor([(k, t) for k in range(K_va) for t in range(3, T_va - 1)], dtype=torch.long, device=device)
    n_tr, n_va = tr_pairs.shape[0], va_pairs.shape[0]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    abs_d, res_d = abs_norm.to(device), res_norm.to(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    abs_offs = torch.arange(-3, 1, device=device)  # (4,)
    res_offs = torch.arange(-3, 0, device=device)  # (3,)

    best_val = float("inf")
    best_ep = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_roll: Dict[str, float] = {}
    t_start_all = time.perf_counter()

    for ep in tqdm(range(1, epochs + 1), desc=f"Train {tag}"):
        ep_t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_sum, n_b, n_samples = 0.0, 0, 0

        for i0 in range(0, n_tr - batch_size + 1, batch_size):
            if max_batches_per_epoch is not None and n_b >= max_batches_per_epoch:
                break
            idx = perm[i0 : i0 + batch_size]
            ks = tr_pairs[idx, 0]
            ts = tr_pairs[idx, 1]
            ks_u = ks.unsqueeze(1)
            z_ac = z_abs_tr[ks_u, ts.unsqueeze(1) + abs_offs.unsqueeze(0)]
            z_rc = z_res_tr[ks_u, ts.unsqueeze(1) + res_offs.unsqueeze(0)]
            z_ab = vel_tr[0][ks, ts]
            z_rt = z_res_tr[ks, ts]
            V_base = vel_tr[1][ks, ts]

            if input_noise_std > 0.0:
                z_ac = z_ac + input_noise_std * torch.randn_like(z_ac)
                z_rc = z_rc + input_noise_std * torch.randn_like(z_rc)
                z_ab = z_ab + input_noise_std * torch.randn_like(z_ab)

            cond = build_dynamics_conditioning(
                train_pack["material"][ks],
                train_pack["wind"][ks, ts],
                train_pack["wind"][ks, ts + 1],
                train_pack["collider"][ks, ts],
                train_pack["collider"][ks, ts + 1],
                train_pack["collider_type"][ks],
                torch.ones(ks.shape[0], device=device),
            )
            scond = build_spatial_conditioning(
                V_base,
                train_pack["pinned_mask"][ks],
                train_pack["collider"][ks, ts + 1],
                train_pack["collider_type"][ks],
                train_pack["ground_y"][ks],
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_rp = model(z_ac, z_rc, z_ab, cond, scond)
            loss = F.mse_loss(z_rp.float(), z_rt.float())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {tag} epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tr_sum += float(loss.item())
            n_b += 1
            n_samples += batch_size

        sched.step()
        _FINAL[tag] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.eval()
        va_sum, n_vb = 0.0, 0
        with torch.no_grad():
            for i0 in range(0, n_va, 256):
                if max_batches_per_epoch is not None and n_vb >= max_batches_per_epoch:
                    break
                ks = va_pairs[i0 : i0 + 256, 0]
                ts = va_pairs[i0 : i0 + 256, 1]
                ks_u = ks.unsqueeze(1)
                z_ac = z_abs_va[ks_u, ts.unsqueeze(1) + abs_offs.unsqueeze(0)]
                z_rc = z_res_va[ks_u, ts.unsqueeze(1) + res_offs.unsqueeze(0)]
                z_ab = vel_va[0][ks, ts]
                z_rt = z_res_va[ks, ts]
                V_base = vel_va[1][ks, ts]
                cond = build_dynamics_conditioning(
                    val_pack["material"][ks],
                    val_pack["wind"][ks, ts],
                    val_pack["wind"][ks, ts + 1],
                    val_pack["collider"][ks, ts],
                    val_pack["collider"][ks, ts + 1],
                    val_pack["collider_type"][ks],
                    torch.ones(ks.shape[0], device=device),
                )
                scond = build_spatial_conditioning(
                    V_base,
                    val_pack["pinned_mask"][ks],
                    val_pack["collider"][ks, ts + 1],
                    val_pack["collider_type"][ks],
                    val_pack["ground_y"][ks],
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    z_rp = model(z_ac, z_rc, z_ab, cond, scond)
                va_sum += float(F.mse_loss(z_rp.float(), z_rt.float()).item())
                n_vb += 1

        val_loss = va_sum / max(1, n_vb)
        val_roll = fast_val_rollout_rmse("D3", model, abs_vae, res_vae, val_pack, abs_d, res_d, use_bf16)
        if not math.isfinite(val_loss) or not math.isfinite(val_roll["val_h32_rmse_mm"]):
            raise RuntimeError(f"Non-finite validation metric in {tag} epoch {ep}")

        # Select 1-step checkpoint strictly on validation z_res MSE (or physical h=1 RMSE)
        if val_loss < best_val:
            best_val = val_loss
            best_ep = ep
            best_val_roll = dict(val_roll)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_sec = time.perf_counter() - ep_t0
        gpu_h_cum = (time.perf_counter() - t_start_all) / 3600.0 if device.type == "cuda" else 0.0
        rec = {
            "method": tag,
            "arch": "D3",
            "seed": int(seed),
            "epoch": int(ep),
            "train_loss": float(tr_sum / max(1, n_b)),
            "val_loss": float(val_loss),
            "val_h1_rmse_mm": float(val_roll["val_h1_rmse_mm"]),
            "val_h4_rmse_mm": float(val_roll["val_h4_rmse_mm"]),
            "val_h16_rmse_mm": float(val_roll["val_h16_rmse_mm"]),
            "val_h32_rmse_mm": float(val_roll["val_h32_rmse_mm"]),
            "val_rollout_gmean_mm": float(val_roll["val_rollout_gmean_mm"]),
            "lr": float(sched.get_last_lr()[0]),
            "epoch_sec": float(ep_sec),
            "samples_per_sec": float(n_samples / max(ep_sec, 1e-6)),
            "gpu_hours_cum": float(gpu_h_cum),
        }
        if curve_tbl is not None:
            await curve_tbl.write([rec], row_ids=[f"{tag}:s{seed}:ep{ep}"])
        if ep in (1, 5, 10, 15, 20, epochs) or ep % 5 == 0:
            print(
                f"  ep {ep:3d}/{epochs} ({ep_sec:.1f}s, {rec['samples_per_sec']:.0f} samp/s): "
                f"tr_z={rec['train_loss']:.5f} va_z={val_loss:.5f} | "
                f"val_roll h1={val_roll['val_h1_rmse_mm']:.2f} h4={val_roll['val_h4_rmse_mm']:.2f} "
                f"h16={val_roll['val_h16_rmse_mm']:.2f} h32={val_roll['val_h32_rmse_mm']:.2f} mm "
                f"(best_ep={best_ep})"
            )

    if curve_tbl is not None:
        await curve_tbl.flush()

    assert best_state is not None
    train_s = time.perf_counter() - t_start_all
    gpu_h = float(train_s / 3600.0 if device.type == "cuda" else 0.0)
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0)

    model.load_state_dict(best_state)
    model.eval()
    ckpt_path = out_dir / f"{tag}_s{seed}.pt"
    torch.save({"state_dict": _FINAL.get(tag), "tag": tag, "is_final": True, "seed": seed}, out_dir / f"{tag}_final_s{seed}.pt")
    torch.save(
        {
            "tag": tag,
            "arch": "D3",
            "model_config": _model_config("D3"),
            "res_ch": res_ch,
            "dynamics_params": pinfo["dynamics_params"],
            "rep_params_active": pinfo["rep_params_active"],
            "rep_params_total": pinfo["rep_params_total"],
            "total_params": pinfo["total_params"],
            "seed": seed,
            "best_epoch": best_ep, "is_warm_start": bool(best_ep == 0),
            "best_val_rollout": best_val_roll,
            "train_seconds": train_s,
            "gpu_hours": gpu_h,
            "peak_vram_mb": peak_vram,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    verify_checkpoint_roundtrip(
        DedicatedResidualLatentTransformer, {"abs_latent_ch": 16, "res_latent_ch": res_ch, **BIG_T}, ckpt_path, model
    )
    return model, {
        "ckpt_path": str(ckpt_path),
        "best_epoch": best_ep, "is_warm_start": bool(best_ep == 0),
        "best_val_rollout": best_val_roll,
        "peak_vram_mb": peak_vram,
        "gpu_hours": gpu_h,
        "train_seconds": train_s,
    }


async def finetune_d3_recursive(
    tag: str,
    res_ch: int,
    init_ckpt: Path,
    train_pack: Dict[str, Any],
    val_pack: Dict[str, Any],
    abs_vae: SpatialClothVAE,
    res_vae: SpatialClothVAE,
    abs_norm: NormalizationStats,
    res_norm: NormalizationStats,
    device: torch.device,
    rollout_steps: int,
    input_noise_std: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
    curve_tbl: Any,
    max_batches_per_epoch: Optional[int] = None,
) -> Tuple[DedicatedResidualLatentTransformer, Dict[str, Any]]:
    """Differentiable multi-step physical fine-tuning of D3 through frozen R2 & R4 VAEs,
    with strict validation rollout checkpoint selection and non-finite guards.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = DedicatedResidualLatentTransformer(abs_latent_ch=16, res_latent_ch=res_ch, **BIG_T).to(device)
    init_meta = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(init_meta["state_dict"])
    prior_gpu_h = float(init_meta.get("gpu_hours", 0.0))
    pinfo = get_param_breakdown("D3", model, abs_vae, res_vae)
    print(
        f"\n=== Recursive Fine-Tuning {tag} (D3 S={rollout_steps}, noise={input_noise_std}, "
        f"epochs={epochs}, bs={batch_size}, lr={lr}, warm_from={init_ckpt.name}) ==="
    )

    K_tr, T_tr = train_pack["V"].shape[0], train_pack["V"].shape[1]
    stride = 2 if rollout_steps == 2 else 3
    tr_pairs = torch.tensor(
        [(k, t) for k in range(K_tr) for t in range(3, T_tr - rollout_steps, stride)],
        dtype=torch.long,
        device=device,
    )
    n_tr = tr_pairs.shape[0]
    win_offs = torch.arange(-3, 1 + rollout_steps, device=device)
    ctrl_offs = torch.arange(0, 1 + rollout_steps, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)
    abs_d, res_d = abs_norm.to(device), res_norm.to(device)
    dt = train_pack["dt"]
    H, W = train_pack["H"], train_pack["W"]
    N = H * W
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # Baseline validation rollout BEFORE fine-tuning so we never accept a degraded model!
    val_roll_0 = fast_val_rollout_rmse("D3", model, abs_vae, res_vae, val_pack, abs_d, res_d, use_bf16)
    best_score = val_roll_0["val_rollout_gmean_mm"]
    best_ep = 0
    best_val_roll = dict(val_roll_0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        f"  init (ep 0): val_roll h1={val_roll_0['val_h1_rmse_mm']:.2f} h4={val_roll_0['val_h4_rmse_mm']:.2f} "
        f"h16={val_roll_0['val_h16_rmse_mm']:.2f} h32={val_roll_0['val_h32_rmse_mm']:.2f} mm "
        f"(gmean={best_score:.2f})"
    )

    t_start_all = time.perf_counter()

    for ep in tqdm(range(1, epochs + 1), desc=f"RecFT {tag}"):
        ep_t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_sum, n_b, n_samples = 0.0, 0, 0

        for i0 in range(0, n_tr - batch_size + 1, batch_size):
            if max_batches_per_epoch is not None and n_b >= max_batches_per_epoch:
                break
            idx = perm[i0 : i0 + batch_size]
            ks = tr_pairs[idx, 0]
            ts = tr_pairs[idx, 1]
            ks_u = ks.unsqueeze(1)
            V_win = train_pack["V"][ks_u, ts.unsqueeze(1) + win_offs.unsqueeze(0)]
            Vd_win = train_pack["Vdot"][ks_u, ts.unsqueeze(1) + win_offs.unsqueeze(0)]
            V_rest = train_pack["V_rest"][ks]
            pinned = train_pack["pinned_mask"][ks]
            mat = train_pack["material"][ks]
            w_win = train_pack["wind"][ks_u, ts.unsqueeze(1) + ctrl_offs.unsqueeze(0)]
            c_win = train_pack["collider"][ks_u, ts.unsqueeze(1) + ctrl_offs.unsqueeze(0)]
            ctype = train_pack["collider_type"][ks]
            gy = train_pack["ground_y"][ks]
            B = V_win.shape[0]
            pin_b = pinned.unsqueeze(-1)
            ones = torch.ones(B, device=device)

            V_obs = V_win[:, :4].clone()
            Vd_obs = Vd_win[:, :4].clone()
            if input_noise_std > 0.0:
                pin4 = pinned[:, None, :, None]
                V_obs = torch.where(pin4, V_obs, V_obs + input_noise_std * torch.randn_like(V_obs))
                Vd_obs = torch.where(
                    pin4, Vd_obs, Vd_obs + (input_noise_std * 20.0) * torch.randn_like(Vd_obs)
                )

            with torch.no_grad():
                x_c = abs_d.normalize_grid(states_to_grid(V_obs, V_rest.unsqueeze(1), Vd_obs, H, W))
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    z_abs_buf = abs_vae.encode_mean(x_c.reshape(B * 4, 6, H, W)).float().reshape(B, 4, 16, 8, 8)
                Vb_p, Vdb_p = predict_vel_gravity(
                    V_obs[:, :3],
                    Vd_obs[:, :3],
                    pinned.unsqueeze(1).expand(B, 3, N),
                    dt=dt,
                    pinned_pos=V_rest.unsqueeze(1).expand(B, 3, N, 3),
                )
                r_p_raw = (
                    torch.cat([V_obs[:, 1:4] - Vb_p, Vd_obs[:, 1:4] - Vdb_p], dim=-1)
                    .reshape(B, 3, H, W, 6)
                    .permute(0, 1, 4, 2, 3)
                    .contiguous()
                )
                r_p_norm = res_d.normalize_grid(r_p_raw)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    z_res_buf = (
                        res_vae.encode_mean(r_p_norm.reshape(B * 3, 6, H, W))
                        .float()
                        .reshape(B, 3, res_ch, 8, 8)
                    )

            V_cur, Vd_cur = V_obs[:, 3], Vd_obs[:, 3]
            opt.zero_grad(set_to_none=True)
            tot_l = torch.zeros((), device=device)

            for s in range(rollout_steps):
                V_base, Vd_base = predict_vel_gravity(V_cur, Vd_cur, pinned, dt=dt, pinned_pos=V_rest)
                xb = abs_d.normalize_grid(states_to_grid(V_base, V_rest, Vd_base, H, W))
                cond = build_dynamics_conditioning(
                    mat, w_win[:, s], w_win[:, s + 1], c_win[:, s], c_win[:, s + 1], ctype, ones
                )
                scond = build_spatial_conditioning(V_base, pinned, c_win[:, s + 1], ctype, gy, H, W)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    z_ab = abs_vae.encode_mean(xb).float()
                    z_rp = model(z_abs_buf, z_res_buf, z_ab, cond, scond)
                    r_hat_norm = res_vae.decode(z_rp)
                r_hat_raw = res_d.denormalize_grid(r_hat_norm.float()).permute(0, 2, 3, 1).reshape(B, N, 6)
                V_next = torch.where(pin_b, V_rest, V_base + r_hat_raw[..., :3])
                Vd_next = torch.where(pin_b, torch.zeros_like(Vd_base), Vd_base + r_hat_raw[..., 3:])

                V_gt, Vd_gt = V_win[:, 4 + s], Vd_win[:, 4 + s]
                pl = F.mse_loss((V_next - V_gt) / res_d.disp_std.view(1, 1, 3), torch.zeros_like(V_gt))
                vl = F.mse_loss((Vd_next - Vd_gt) / res_d.vel_std.view(1, 1, 3), torch.zeros_like(Vd_gt))
                tot_l = tot_l + (pl + 0.5 * vl) / float(rollout_steps)

                if s + 1 < rollout_steps:
                    xn = abs_d.normalize_grid(states_to_grid(V_next, V_rest, Vd_next, H, W))
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        z_abs_next = abs_vae.encode_mean(xn).float()
                    z_abs_buf = torch.cat([z_abs_buf[:, 1:], z_abs_next.unsqueeze(1)], dim=1)
                    z_res_buf = torch.cat([z_res_buf[:, 1:], z_rp.float().unsqueeze(1)], dim=1)
                    V_cur, Vd_cur = V_next, Vd_next

            if not torch.isfinite(tot_l):
                raise RuntimeError(f"Non-finite training loss in {tag} epoch {ep}")
            tot_l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tr_sum += float(tot_l.item())
            n_b += 1
            n_samples += batch_size

        sched.step()
        _FINAL[tag] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        val_roll = fast_val_rollout_rmse("D3", model, abs_vae, res_vae, val_pack, abs_d, res_d, use_bf16)
        if not math.isfinite(val_roll["val_h32_rmse_mm"]):
            raise RuntimeError(f"Non-finite validation rollout in {tag} epoch {ep}")

        if val_roll["val_rollout_gmean_mm"] < best_score:
            best_score = val_roll["val_rollout_gmean_mm"]
            best_ep = ep
            best_val_roll = dict(val_roll)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_sec = time.perf_counter() - ep_t0
        gpu_h_cum = (time.perf_counter() - t_start_all) / 3600.0 if device.type == "cuda" else 0.0
        rec = {
            "method": tag,
            "arch": "D3",
            "seed": int(seed),
            "epoch": int(ep),
            "train_loss": float(tr_sum / max(1, n_b)),
            "val_loss": float(val_roll["val_rollout_gmean_mm"]),
            "val_h1_rmse_mm": float(val_roll["val_h1_rmse_mm"]),
            "val_h4_rmse_mm": float(val_roll["val_h4_rmse_mm"]),
            "val_h16_rmse_mm": float(val_roll["val_h16_rmse_mm"]),
            "val_h32_rmse_mm": float(val_roll["val_h32_rmse_mm"]),
            "val_rollout_gmean_mm": float(val_roll["val_rollout_gmean_mm"]),
            "lr": float(sched.get_last_lr()[0]),
            "epoch_sec": float(ep_sec),
            "samples_per_sec": float(n_samples / max(ep_sec, 1e-6)),
            "gpu_hours_cum": float(gpu_h_cum),
        }
        if curve_tbl is not None:
            await curve_tbl.write([rec], row_ids=[f"{tag}:s{seed}:ep{ep}"])
        print(
            f"  rec ep {ep:2d}/{epochs} ({ep_sec:.1f}s, {rec['samples_per_sec']:.0f} samp/s): "
            f"tr={rec['train_loss']:.4f} | val_roll h1={val_roll['val_h1_rmse_mm']:.2f} "
            f"h4={val_roll['val_h4_rmse_mm']:.2f} h16={val_roll['val_h16_rmse_mm']:.2f} "
            f"h32={val_roll['val_h32_rmse_mm']:.2f} mm (gmean={val_roll['val_rollout_gmean_mm']:.2f}, best_ep={best_ep})"
        )

    if curve_tbl is not None:
        await curve_tbl.flush()

    train_s = time.perf_counter() - t_start_all
    gpu_h = prior_gpu_h + float(train_s / 3600.0 if device.type == "cuda" else 0.0)
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0)

    model.load_state_dict(best_state)
    model.eval()
    ckpt_path = out_dir / f"{tag}_s{seed}.pt"
    torch.save({"state_dict": _FINAL.get(tag), "tag": tag, "is_final": True, "seed": seed}, out_dir / f"{tag}_final_s{seed}.pt")
    torch.save(
        {
            "tag": tag,
            "arch": "D3",
            "model_config": _model_config("D3"),
            "res_ch": res_ch,
            "rollout_steps": rollout_steps,
            "input_noise_std": input_noise_std,
            "dynamics_params": pinfo["dynamics_params"],
            "rep_params_active": pinfo["rep_params_active"],
            "rep_params_total": pinfo["rep_params_total"],
            "total_params": pinfo["total_params"],
            "seed": seed,
            "best_epoch": best_ep, "is_warm_start": bool(best_ep == 0),
            "best_val_rollout": best_val_roll,
            "train_seconds": train_s,
            "gpu_hours": gpu_h,
            "peak_vram_mb": peak_vram,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    verify_checkpoint_roundtrip(
        DedicatedResidualLatentTransformer, {"abs_latent_ch": 16, "res_latent_ch": res_ch, **BIG_T}, ckpt_path, model
    )
    return model, {
        "ckpt_path": str(ckpt_path),
        "best_epoch": best_ep, "is_warm_start": bool(best_ep == 0),
        "best_val_rollout": best_val_roll,
        "peak_vram_mb": peak_vram,
        "gpu_hours": gpu_h,
        "train_seconds": train_s,
    }


def _aggregate_bucket_metrics(
    method_name: str,
    experiment_tag: str,
    split: str,
    pinfo: Dict[str, int],
    latent_dim: int,
    eval_device_label: str,
    lat_p50_ms: float,
    lat_p95_ms: float,
    cpu_lat_p50_ms: float,
    cpu_lat_p95_ms: float,
    peak_vram_mb: float,
    gpu_hours: float,
    seed: int,
    accum: Dict[Tuple[int, str], Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build both canonical C-41521a42571b rows and rich detailed rows with pooled + frame-mean p95."""
    canon_rows: List[Dict[str, Any]] = []
    detail_rows: List[Dict[str, Any]] = []

    for h in EVAL_HORIZONS:
        for reg in ALL_REGIMES:
            b = accum[(h, reg)]
            n_win = len(b["err_vecs"])
            if n_win == 0:
                continue
            pooled_err = np.concatenate(b["err_vecs"], axis=0)  # (n_win * 1024,)
            pooled_rmse = float(np.sqrt(np.mean(pooled_err ** 2)))
            pooled_p95 = float(np.quantile(pooled_err, 0.95))
            pooled_max = float(np.max(pooled_err))
            mean_frame_p95 = float(np.mean(b["frame_p95"]))
            vel_rmse = float(math.sqrt(float(np.mean(b["vel_rmse_sq"]))))
            strain = float(np.mean(b["strain"]))
            normal = float(np.mean(b["normal"]))
            bc = float(np.max(b["bc"]))
            pen_rate = float(np.mean(b["pen_rate"]))
            max_pen = float(np.max(b["max_pen"]))
            cres = float(np.mean(b["res"]))

            canon_rows.append(
                {
                    "method": method_name,
                    "experiment": experiment_tag,
                    "split": split,
                    "regime_subset": reg,
                    "horizon": int(h),
                    "params": int(pinfo["total_params"]),
                    "pos_rmse_mm": pooled_rmse,
                    "p95_pos_err_mm": pooled_p95,  # True pooled vertex p95 across all vertices x windows
                    "max_pos_err_mm": pooled_max,
                    "vel_rmse_mms": vel_rmse,
                    "edge_strain_err": strain,
                    "normal_err_deg": normal,
                    "bc_viol_mm": bc,
                    "penetration_rate_pct": pen_rate,
                    "max_penetration_mm": max_pen,
                    "constraint_residual": cres,
                    "latency_ms_p50": float(lat_p50_ms),
                    "latency_ms_p95": float(lat_p95_ms),
                    "peak_vram_mb": float(peak_vram_mb),
                    "gpu_hours": float(gpu_hours),
                    "seed": int(seed),
                }
            )
            detail_rows.append(
                {
                    "method": method_name,
                    "experiment": experiment_tag,
                    "split": split,
                    "regime_subset": reg,
                    "horizon": int(h),
                    "n_windows": int(n_win),
                    "n_vertices": int(pooled_err.shape[0]),
                    "dynamics_params": int(pinfo["dynamics_params"]),
                    "rep_params_active": int(pinfo["rep_params_active"]),
                    "rep_params_total": int(pinfo["rep_params_total"]),
                    "total_params": int(pinfo["total_params"]),
                    "latent_dim": int(latent_dim),
                    "pos_rmse_mm": pooled_rmse,
                    "pooled_p95_pos_err_mm": pooled_p95,
                    "mean_frame_p95_pos_err_mm": mean_frame_p95,
                    "max_pos_err_mm": pooled_max,
                    "vel_rmse_mms": vel_rmse,
                    "edge_strain_err": strain,
                    "normal_err_deg": normal,
                    "bc_viol_mm": bc,
                    "penetration_rate_pct": pen_rate,
                    "max_penetration_mm": max_pen,
                    "constraint_residual": cres,
                    "eval_device": eval_device_label,
                    "gpu_latency_ms_p50": float(lat_p50_ms),
                    "gpu_latency_ms_p95": float(lat_p95_ms),
                    "cpu_latency_ms_p50": float(cpu_lat_p50_ms),
                    "cpu_latency_ms_p95": float(cpu_lat_p95_ms),
                    "peak_vram_mb": float(peak_vram_mb),
                    "gpu_hours": float(gpu_hours),
                    "seed": int(seed),
                }
            )
    return canon_rows, detail_rows


@torch.no_grad()
def benchmark_neural_step_latency(
    arch_kind: str,
    model: nn.Module,
    abs_vae: Optional[SpatialClothVAE],
    res_vae: Optional[SpatialClothVAE],
    sample_data: Dict[str, Any],
    abs_norm: NormalizationStats,
    res_norm: NormalizationStats,
    device: torch.device,
    n_warmup: int = 10,
    n_steps: int = 100,
) -> Dict[str, float]:
    """Measure synchronized batch-1 end-to-end single-frame rollout latency on specified device."""
    model_d = model.to(device).eval()
    abs_v = abs_vae.to(device).eval() if abs_vae is not None else None
    res_v = res_vae.to(device).eval() if res_vae is not None else None
    abs_d, res_d = abs_norm.to(device), res_norm.to(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    sync = device.type == "cuda"

    k, t0 = 1, 40
    H, W = int(sample_data["H"]), int(sample_data["W"])
    N = H * W
    dt = float(sample_data["dt"])
    V_obs = sample_data["V"][k, t0 - 3 : t0 + 1].unsqueeze(0).to(device)
    Vd_obs = sample_data["Vdot"][k, t0 - 3 : t0 + 1].unsqueeze(0).to(device)
    V_rest = sample_data["V_rest"][k].unsqueeze(0).to(device)
    pinned = sample_data["pinned_mask"][k].unsqueeze(0).to(device)
    pin_b = pinned.unsqueeze(-1)
    mat_norm = abs_norm.normalize_material(sample_data["material_params"][k : k + 1]).to(device)
    w0 = (sample_data["wind"][k, t0 : t0 + 1] / abs_norm.wind_std).to(device)
    w1 = (sample_data["wind"][k, t0 + 1 : t0 + 2] / abs_norm.wind_std).to(device)
    c0 = sample_data["collider"][k, t0 : t0 + 1].to(device)
    c1 = sample_data["collider"][k, t0 + 1 : t0 + 2].to(device)
    ctype = sample_data["collider_type"][k : k + 1].to(device)
    gy = sample_data["ground_y"][k : k + 1].to(device)
    ones = torch.ones(1, device=device)

    # Pre-encode initial 4-frame context (steady-state rollout timing per step)
    z_abs_buf = None
    z_res_buf = None
    if arch_kind in ("D1", "D2", "D3"):
        assert abs_v is not None
        x_obs = abs_d.normalize_grid(states_to_grid(V_obs, V_rest.unsqueeze(1), Vd_obs, H, W))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            z_abs_buf = abs_v.encode_mean(x_obs.reshape(4, 6, H, W)).float().reshape(1, 4, 16, 8, 8)
    if arch_kind == "D3":
        assert res_v is not None
        Vb_p, Vdb_p = predict_vel_gravity(
            V_obs[:, :3], Vd_obs[:, :3], pinned.unsqueeze(1).expand(1, 3, N), dt=dt, pinned_pos=V_rest.unsqueeze(1).expand(1, 3, N, 3)
        )
        r_p_raw = torch.cat([V_obs[:, 1:4] - Vb_p, Vd_obs[:, 1:4] - Vdb_p], dim=-1).reshape(1, 3, H, W, 6).permute(0, 1, 4, 2, 3)
        r_p_norm = res_d.normalize_grid(r_p_raw)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            z_res_buf = res_v.encode_mean(r_p_norm.reshape(3, 6, H, W)).float().reshape(1, 3, int(res_v.latent_channels), 8, 8)

    V_cur = V_obs[:, -1]
    Vd_cur = Vd_obs[:, -1]

    def _one_step():
        if arch_kind == "D0":
            _d0_step(model_d, V_obs, Vd_obs, V_rest, pinned, mat_norm, w0, w1, c0, c1, ctype, gy, abs_d, res_d, dt, H, W, use_bf16)
        elif arch_kind in ("D1", "D2"):
            assert abs_v is not None and z_abs_buf is not None
            if arch_kind == "D2":
                Vb, Vdb = predict_vel_gravity(V_cur, Vd_cur, pinned, dt=dt, pinned_pos=V_rest)
                xb = abs_d.normalize_grid(states_to_grid(Vb, V_rest, Vdb, H, W))
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    zb = abs_v.encode_mean(xb).float()
                Vref = Vb
            else:
                zb, Vref = None, V_cur
            cond = build_dynamics_conditioning(mat_norm, w0, w1, c0, c1, ctype, ones)
            scond = build_spatial_conditioning(Vref, pinned, c1, ctype, gy, H, W)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                zp, _ = model_d(z_abs_buf, cond, scond, z_base=zb)
                xh = abs_v.decode(zp)
            Vn, Vdn = grid_to_states(abs_d.denormalize_grid(xh.float()), V_rest)
            _ = torch.where(pin_b, V_rest, Vn), torch.where(pin_b, torch.zeros_like(Vdn), Vdn)
        elif arch_kind == "D3":
            assert abs_v is not None and res_v is not None and z_abs_buf is not None and z_res_buf is not None
            Vb, Vdb = predict_vel_gravity(V_cur, Vd_cur, pinned, dt=dt, pinned_pos=V_rest)
            xb = abs_d.normalize_grid(states_to_grid(Vb, V_rest, Vdb, H, W))
            cond = build_dynamics_conditioning(mat_norm, w0, w1, c0, c1, ctype, ones)
            scond = build_spatial_conditioning(Vb, pinned, c1, ctype, gy, H, W)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                zab = abs_v.encode_mean(xb).float()
                zrp = model_d(z_abs_buf, z_res_buf, zab, cond, scond)
                rh = res_v.decode(zrp)
            rr = res_d.denormalize_grid(rh.float()).permute(0, 2, 3, 1).reshape(1, N, 6)
            Vn = torch.where(pin_b, V_rest, Vb + rr[..., :3])
            Vdn = torch.where(pin_b, torch.zeros_like(Vdb), Vdb + rr[..., 3:])
            xn = abs_d.normalize_grid(states_to_grid(Vn, V_rest, Vdn, H, W))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _ = abs_v.encode_mean(xn)

    for _ in range(n_warmup):
        _one_step()
    ts = []
    for _ in range(n_steps):
        if sync:
            torch.cuda.synchronize(device)
        t_a = time.perf_counter()
        _one_step()
        if sync:
            torch.cuda.synchronize(device)
        ts.append((time.perf_counter() - t_a) * 1000.0)
    return {
        "p50_ms": float(np.percentile(ts, 50)),
        "p95_ms": float(np.percentile(ts, 95)),
        "mean_ms": float(np.mean(ts)),
    }


@torch.no_grad()
def benchmark_numerical_solvers(
    sample_data: Dict[str, Any],
    device: torch.device,
    n_warmup: int = 5,
    n_steps: int = 40,
) -> Dict[str, Dict[str, float]]:
    """Measure synchronized single-trajectory per-frame latency of numerical baselines on `device`."""
    k, t0 = 12, 40  # static_sphere contact frame so collider SDF work is exercised!
    dt = float(sample_data["dt"])
    mesh = build_cloth_mesh(32, 32, orientation=str(sample_data["orientation"][k]), device=device)
    mesh.V0 = sample_data["V_rest"][k].to(device)
    pinned = sample_data["pinned_mask"][k].to(device)
    mat = material_from_vec(sample_data["material_params"][k])
    col = get_collider_frame(sample_data, k, t0).to(device)
    wind = sample_data["wind"][k, t0].to(device)
    sync = device.type == "cuda"
    out: Dict[str, Dict[str, float]] = {}

    # 1. Velocity+gravity
    Vc = sample_data["V"][k, t0].to(device).clone()
    Vdc = sample_data["Vdot"][k, t0].to(device).clone()
    for _ in range(n_warmup):
        _ = predict_vel_gravity(Vc, Vdc, pinned, dt=dt, pinned_pos=mesh.V0)
    ts = []
    for _ in range(n_steps):
        if sync:
            torch.cuda.synchronize(device)
        t_a = time.perf_counter()
        _ = predict_vel_gravity(Vc, Vdc, pinned, dt=dt, pinned_pos=mesh.V0)
        if sync:
            torch.cuda.synchronize(device)
        ts.append((time.perf_counter() - t_a) * 1000.0)
    out["vel_gravity_extrap"] = {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95))}

    # 2. XPBD solvers
    for name, (ns, ni) in [("coarse_xpbd_1x2", (1, 2)), ("coarse_xpbd_2x4", (2, 4)), ("auth_xpbd_6x8", (6, 8))]:
        st = ClothState(Vc.clone(), Vdc.clone(), pinned, mesh.V0, mesh, mat)
        for _ in range(n_warmup):
            st, _ = step_authoritative(st, collider=col, wind_vel=wind, dt=dt, n_substeps=ns, n_iters=ni, synchronize=sync)
        ts = []
        for _ in range(n_steps):
            st, info = step_authoritative(st, collider=col, wind_vel=wind, dt=dt, n_substeps=ns, n_iters=ni, synchronize=sync)
            ts.append(float(info["wall_time_ms"]))
        out[name] = {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95))}
    return out


@torch.no_grad()
def evaluate_neural_on_split(
    method_name: str,
    experiment_tag: str,
    arch_kind: str,
    model: nn.Module,
    abs_vae: Optional[SpatialClothVAE],
    res_vae: Optional[SpatialClothVAE],
    data: Dict[str, Any],
    abs_norm: NormalizationStats,
    res_norm: NormalizationStats,
    split: str,
    device: torch.device,
    pinfo: Dict[str, int],
    latent_dim: int,
    gpu_lat: Dict[str, float],
    cpu_lat: Dict[str, float],
    peak_vram: float,
    gpu_hours: float,
    seed: int,
    demo_store: Optional[Dict[str, Any]] = None,
    demo_keys: Optional[Sequence[Tuple[str, int, int]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Evaluate strictly causal 32-frame rollouts across all 5 anchor windows and all 6 regimes."""
    model.eval()
    K, T = data["V"].shape[0], data["V"].shape[1]
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    max_h = max(EVAL_HORIZONS)
    starts = [s for s in ANCHOR_STARTS if s + max_h < T]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    abs_d, res_d = abs_norm.to(device), res_norm.to(device)
    pack = build_gpu_split_pack(data, abs_norm, device)
    mesh_h = build_cloth_mesh(H=H, W=W, orientation="horizontal", device=device)
    mesh_v = build_cloth_mesh(H=H, W=W, orientation="vertical", device=device)

    accum = {
        (h, reg): {
            "err_vecs": [],
            "frame_p95": [],
            "vel_rmse_sq": [],
            "strain": [],
            "normal": [],
            "bc": [],
            "pen_rate": [],
            "max_pen": [],
            "res": [],
        }
        for h in EVAL_HORIZONS
        for reg in ALL_REGIMES
    }

    demo_set = set(demo_keys or ())
    pairs = [(k, t0) for k in range(K) for t0 in starts]
    chunk_size = 64

    for i0 in tqdm(range(0, len(pairs), chunk_size), desc=f"Eval {method_name} [{split}]"):
        sub = pairs[i0 : i0 + chunk_size]
        ks = torch.tensor([p[0] for p in sub], device=device)
        V_obs = torch.stack([pack["V"][k, t0 - 3 : t0 + 1] for k, t0 in sub], dim=0)
        Vd_obs = torch.stack([pack["Vdot"][k, t0 - 3 : t0 + 1] for k, t0 in sub], dim=0)
        wind_seq = torch.stack([pack["wind"][k, t0 : t0 + max_h + 1] for k, t0 in sub], dim=0)
        col_seq = torch.stack([pack["collider"][k, t0 : t0 + max_h + 1] for k, t0 in sub], dim=0)

        V_pred_seq, Vd_pred_seq = causal_rollout_batch(
            arch_kind=arch_kind,
            model=model,
            abs_vae=abs_vae,
            res_vae=res_vae,
            V_obs=V_obs,
            Vd_obs=Vd_obs,
            V_rest=pack["V_rest"][ks],
            pinned=pack["pinned_mask"][ks],
            mat_norm=pack["material"][ks],
            wind_seq=wind_seq,
            col_seq=col_seq,
            ctype=pack["collider_type"][ks],
            gy=pack["ground_y"][ks],
            abs_d=abs_d,
            res_d=res_d,
            dt=dt,
            H=H,
            W=W,
            horizon=max_h,
            use_bf16=use_bf16,
        )

        for b_idx, (k, t0) in enumerate(sub):
            mesh = mesh_h if str(data["orientation"][k]) == "horizontal" else mesh_v
            pinned = pack["pinned_mask"][k]
            mat_raw = material_from_vec(data["material_params"][k])
            hc_traj = data["has_contact_frame"][k]

            if demo_store is not None and (split, k, t0) in demo_set:
                key = f"{split}_traj{k}_t{t0}"
                seq_full = torch.cat([V_obs[b_idx, -1:].cpu(), V_pred_seq[b_idx].cpu()], dim=0)  # (33, N, 3)
                demo_store.setdefault(key, {})[method_name] = seq_full

            for h in EVAL_HORIZONS:
                t_cur = t0 + h
                Vp = V_pred_seq[b_idx, h - 1]
                Vdp = Vd_pred_seq[b_idx, h - 1]
                V_gt = pack["V"][k, t_cur]
                Vd_gt = pack["Vdot"][k, t_cur]
                col_f = get_collider_frame(data, k, t_cur).to(device)
                m = compute_frame_metrics(Vp, V_gt, mesh, Vdp, Vd_gt, pinned_mask=pinned, collider=col_f)
                res_v = float(compute_constraint_residual(Vp, mesh, col_f, mat_raw.contact_offset).item())
                err_vec = (torch.linalg.norm(Vp - V_gt, dim=-1) * 1000.0).detach().cpu().numpy().astype(np.float32)

                win_c = hc_traj[t0 : t_cur + 1]
                is_c = bool(win_c[1:].any().item())
                has_onset = bool(((~win_c[:-1]) & win_c[1:]).any().item())
                has_sep = bool((win_c[:-1] & (~win_c[1:])).any().item())
                target_regs = ["all", "contact" if is_c else "non_contact"]
                if has_onset:
                    target_regs.append("contact_onset")
                if has_sep:
                    target_regs.append("contact_separation")
                if has_onset or has_sep:
                    target_regs.append("contact_transition")

                for reg in target_regs:
                    b = accum[(h, reg)]
                    b["err_vecs"].append(err_vec)
                    b["frame_p95"].append(m["p95_pos_err_mm"])
                    b["vel_rmse_sq"].append(m["vel_rmse_mms"] ** 2)
                    b["strain"].append(m["edge_strain_err"])
                    b["normal"].append(m["normal_err_deg"])
                    b["bc"].append(m["bc_viol_mm"])
                    b["pen_rate"].append(m["penetration_rate_pct"])
                    b["max_pen"].append(m["max_penetration_mm"])
                    b["res"].append(res_v)

    eval_dev = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    return _aggregate_bucket_metrics(
        method_name=method_name,
        experiment_tag=experiment_tag,
        split=split,
        pinfo=pinfo,
        latent_dim=latent_dim,
        eval_device_label=eval_dev,
        lat_p50_ms=gpu_lat["p50_ms"],
        lat_p95_ms=gpu_lat["p95_ms"],
        cpu_lat_p50_ms=cpu_lat["p50_ms"],
        cpu_lat_p95_ms=cpu_lat["p95_ms"],
        peak_vram_mb=peak_vram,
        gpu_hours=gpu_hours,
        seed=seed,
        accum=accum,
    )


@torch.no_grad()
def evaluate_numerical_baselines_exact(
    data: Dict[str, Any],
    split: str,
    gpu_timings: Dict[str, Dict[str, float]],
    cpu_timings: Dict[str, Dict[str, float]],
    demo_store: Optional[Dict[str, Any]] = None,
    demo_keys: Optional[Sequence[Tuple[str, int, int]]] = None,
) -> List[Dict[str, Any]]:
    """Recompute numerical baselines on exact ANCHOR_STARTS with true pooled p95 & onset/separation."""
    device = torch.device("cpu")
    dt = float(data["dt"])
    K, T = data["V"].shape[0], data["V"].shape[1]
    H, W = int(data["H"]), int(data["W"])
    max_h = max(EVAL_HORIZONS)
    starts = [s for s in ANCHOR_STARTS if s + max_h < T]
    methods = [
        ("persistence", None),
        ("vel_gravity_extrap", None),
        ("coarse_xpbd_1x2", (1, 2)),
        ("coarse_xpbd_2x4", (2, 4)),
    ]
    accum = {
        (m, h, reg): {
            "err_vecs": [],
            "frame_p95": [],
            "vel_rmse_sq": [],
            "strain": [],
            "normal": [],
            "bc": [],
            "pen_rate": [],
            "max_pen": [],
            "res": [],
        }
        for m, _ in methods
        for h in EVAL_HORIZONS
        for reg in ALL_REGIMES
    }
    demo_set = set(demo_keys or ())

    for k in tqdm(range(K), desc=f"NumBaselines [{split}]"):
        mesh = build_cloth_mesh(H=H, W=W, orientation=str(data["orientation"][k]), device=device)
        mesh.V0 = data["V_rest"][k].to(device=device, dtype=torch.float32)
        mat = material_from_vec(data["material_params"][k])
        pinned = data["pinned_mask"][k].to(device)
        V_rest = data["V_rest"][k].to(device)
        wind_traj = data["wind"][k].to(device)
        gy_val = float(data["ground_y"][k].item())
        col_arr = data["collider"][k]
        col_traj = ColliderTrajectory(
            collider_type=int(data["collider_type"][k].item()),
            centers=col_arr[:, 0:3].to(device),
            velocities=col_arr[:, 3:6].to(device),
            radius=float(col_arr[0, 6].item()),
            axis=col_arr[0, 7:10].to(device),
            half_length=float(col_arr[0, 10].item()),
            friction=float(col_arr[0, 11].item()),
            ground_y=None if math.isnan(gy_val) else gy_val,
            dt=dt,
        )
        hc_traj = data["has_contact_frame"][k]

        for t0 in starts:
            V_init = data["V"][k, t0].to(device)
            Vd_init = data["Vdot"][k, t0].to(device)
            is_demo = demo_store is not None and (split, k, t0) in demo_set

            for m_name, xpbd_cfg in methods:
                V_cur, Vd_cur = V_init.clone(), Vd_init.clone()
                st_cur = ClothState(V_cur, Vd_cur, pinned, V_rest, mesh, mat)
                demo_seq = [V_cur.clone()] if (is_demo and m_name in ("vel_gravity_extrap", "coarse_xpbd_2x4")) else None

                for h in range(1, max_h + 1):
                    t_cur = t0 + h
                    if m_name == "persistence":
                        pass
                    elif m_name == "vel_gravity_extrap":
                        V_cur, Vd_cur = predict_vel_gravity(V_cur, Vd_cur, pinned, dt=dt, pinned_pos=V_rest)
                    else:
                        n_sub, n_it = xpbd_cfg
                        st_cur, _ = predict_coarse_xpbd(
                            st_cur,
                            collider=col_traj,
                            wind_vel=wind_traj[t_cur - 1],
                            dt=dt,
                            n_substeps=n_sub,
                            n_iters=n_it,
                            t_start=(t_cur - 1) * dt,
                            synchronize=False,
                        )
                        V_cur, Vd_cur = st_cur.V, st_cur.Vdot

                    if demo_seq is not None:
                        demo_seq.append(V_cur.clone())

                    if h in EVAL_HORIZONS:
                        V_gt = data["V"][k, t_cur].to(device)
                        Vd_gt = data["Vdot"][k, t_cur].to(device)
                        col_f = get_collider_frame(data, k, t_cur).to(device)
                        met = compute_frame_metrics(V_cur, V_gt, mesh, Vd_cur, Vd_gt, pinned_mask=pinned, collider=col_f)
                        res_v = float(compute_constraint_residual(V_cur, mesh, col_f, mat.contact_offset).item())
                        err_vec = (torch.linalg.norm(V_cur - V_gt, dim=-1) * 1000.0).numpy().astype(np.float32)

                        win_c = hc_traj[t0 : t_cur + 1]
                        is_c = bool(win_c[1:].any().item())
                        has_onset = bool(((~win_c[:-1]) & win_c[1:]).any().item())
                        has_sep = bool((win_c[:-1] & (~win_c[1:])).any().item())
                        target_regs = ["all", "contact" if is_c else "non_contact"]
                        if has_onset:
                            target_regs.append("contact_onset")
                        if has_sep:
                            target_regs.append("contact_separation")
                        if has_onset or has_sep:
                            target_regs.append("contact_transition")

                        for reg in target_regs:
                            b = accum[(m_name, h, reg)]
                            b["err_vecs"].append(err_vec)
                            b["frame_p95"].append(met["p95_pos_err_mm"])
                            b["vel_rmse_sq"].append(met["vel_rmse_mms"] ** 2)
                            b["strain"].append(met["edge_strain_err"])
                            b["normal"].append(met["normal_err_deg"])
                            b["bc"].append(met["bc_viol_mm"])
                            b["pen_rate"].append(met["penetration_rate_pct"])
                            b["max_pen"].append(met["max_penetration_mm"])
                            b["res"].append(res_v)

                if demo_seq is not None and demo_store is not None:
                    key = f"{split}_traj{k}_t{t0}"
                    d_name = "vel_gravity_V" if m_name == "vel_gravity_extrap" else f"{m_name}_V"
                    demo_store.setdefault(key, {})[d_name] = torch.stack(demo_seq, dim=0)

    detail_rows: List[Dict[str, Any]] = []
    zero_p = {"dynamics_params": 0, "rep_params_active": 0, "rep_params_total": 0, "total_params": 0}
    for m_name, _ in methods:
        g_lat = gpu_timings.get(m_name, {"p50_ms": 0.0, "p95_ms": 0.0})
        c_lat = cpu_timings.get(m_name, {"p50_ms": 0.0, "p95_ms": 0.0})
        sub_acc = {(h, reg): accum[(m_name, h, reg)] for h in EVAL_HORIZONS for reg in ALL_REGIMES}
        _, d_rows = _aggregate_bucket_metrics(
            method_name=m_name,
            experiment_tag="P2_Num",
            split=split,
            pinfo=zero_p,
            latent_dim=0,
            eval_device_label="cpu_c99_and_cuda_bench",
            lat_p50_ms=g_lat["p50_ms"],
            lat_p95_ms=g_lat["p95_ms"],
            cpu_lat_p50_ms=c_lat["p50_ms"],
            cpu_lat_p95_ms=c_lat["p95_ms"],
            peak_vram_mb=0.0,
            gpu_hours=0.0,
            seed=0,
            accum=sub_acc,
        )
        detail_rows.extend(d_rows)
    return detail_rows


def populate_demo_metadata(
    demo_store: Dict[str, Any],
    tid_data: Dict[str, Any],
    tood_data: Dict[str, Any],
    demo_keys: Sequence[Tuple[str, int, int]],
) -> None:
    for split, k_idx, t0_idx in demo_keys:
        key = f"{split}_traj{k_idx}_t{t0_idx}"
        sp_d = tid_data if split == "test_id" else tood_data
        entry = demo_store.setdefault(key, {})
        entry["split"] = split
        entry["traj_idx"] = int(k_idx)
        entry["t0"] = int(t0_idx)
        entry["gt_V"] = sp_d["V"][k_idx, t0_idx : t0_idx + 33].clone()
        entry["gt_Vdot"] = sp_d["Vdot"][k_idx, t0_idx : t0_idx + 33].clone()
        entry["V_rest"] = sp_d["V_rest"][k_idx].clone()
        entry["pinned_mask"] = sp_d["pinned_mask"][k_idx].clone()
        entry["collider"] = sp_d["collider"][k_idx, t0_idx : t0_idx + 33].clone()
        entry["collider_type"] = int(sp_d["collider_type"][k_idx].item())
        entry["ground_y"] = float(sp_d["ground_y"][k_idx].item())
        entry["regime"] = str(sp_d["regime"][k_idx])
        if "vel_gravity_V" not in entry:
            Vc = sp_d["V"][k_idx, t0_idx].clone()
            Vdc = sp_d["Vdot"][k_idx, t0_idx].clone()
            vg_list = [Vc.clone()]
            for _ in range(32):
                Vc, Vdc = predict_vel_gravity(
                    Vc, Vdc, sp_d["pinned_mask"][k_idx], float(sp_d["dt"]), pinned_pos=sp_d["V_rest"][k_idx]
                )
                vg_list.append(Vc.clone())
            entry["vel_gravity_V"] = torch.stack(vg_list, dim=0)


def _print_compact_table(tag: str, detail_rows: List[Dict[str, Any]]) -> None:
    print(f"\n--- {tag} [test_id & test_ood, pooled p95] ---")
    for sp in ("test_id", "test_ood"):
        for r in detail_rows:
            if r["split"] == sp and r["horizon"] in (1, 4, 16, 32) and r["regime_subset"] in (
                "all", "contact", "non_contact", "contact_onset", "contact_separation"
            ):
                print(
                    f"  [{sp:8s}] h={r['horizon']:2d} {r['regime_subset']:18s} (n={r['n_windows']:3d}): "
                    f"RMSE={r['pos_rmse_mm']:6.2f}mm, pooled_p95={r['pooled_p95_pos_err_mm']:6.2f}mm "
                    f"(frm_p95={r['mean_frame_p95_pos_err_mm']:6.2f}), max={r['max_pos_err_mm']:6.1f}mm, "
                    f"vel={r['vel_rmse_mms']:6.1f}mm/s, strain={r['edge_strain_err']:.4f}, "
                    f"max_pen={r['max_penetration_mm']:5.2f}mm | GPU={r['gpu_latency_ms_p50']:.2f}ms CPU={r['cpu_latency_ms_p50']:.2f}ms"
                )


def load_resume_1step(
    arch: str, ckpt: Path, seed: int, res_ch: int, out_dir: Path,
    evaluated_here: bool = False, vae_paths: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Validate an existing 1-step checkpoint and return the metadata the 2-step stage needs.

    Checks the recorded arch, tag and seed, then loads the weights strictly into a model built
    from the current --cnn-base-ch / --d-model / --n-layers / --n-heads flags, so a width or
    depth mismatch fails here instead of silently. Writes resume_1step.json (path, sha256 of the
    file, recorded metadata) into out_dir for provenance.
    """
    import hashlib

    expected_tag = {"D0": "D0_cnn_1step_tf", "D3": "D3_ded_resid_tf_1step"}[arch]
    if not ckpt.is_file():
        raise FileNotFoundError(f"--init-1step: {ckpt} not found")
    meta = torch.load(ckpt, map_location="cpu", weights_only=False)
    problems = []
    if meta.get("arch") != arch:
        problems.append(f"arch {meta.get('arch')!r} != {arch!r}")
    if meta.get("tag") != expected_tag:
        problems.append(f"tag {meta.get('tag')!r} != {expected_tag!r}")
    if int(meta.get("seed", -1)) != seed:
        problems.append(f"seed {meta.get('seed')!r} != --seed {seed}")
    if arch == "D3" and int(meta.get("res_ch", -1)) != res_ch:
        problems.append(f"res_ch {meta.get('res_ch')!r} != residual VAE latent channels {res_ch}")
    if meta.get("is_final"):
        problems.append("this is a last-epoch *_final_s* file; pass the selected checkpoint")
    cfg_now = _model_config(arch)
    cfg_ckpt = meta.get("model_config")
    if cfg_ckpt is not None and dict(cfg_ckpt) != cfg_now:
        problems.append(f"model_config {dict(cfg_ckpt)} != current flags {cfg_now}")
    if problems:
        raise ValueError(f"--init-1step {ckpt}: " + "; ".join(problems))
    if arch == "D0":
        probe = FullSpaceResidualCNN(**BIG_C)
    else:
        probe = DedicatedResidualLatentTransformer(abs_latent_ch=16, res_latent_ch=res_ch, **BIG_T)
    probe.load_state_dict(meta["state_dict"], strict=True)
    del probe

    def _sha(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        return h.hexdigest()

    ckpt_sha = _sha(ckpt)
    record = {
        "arch": arch,
        "init_1step": str(ckpt),
        "sha256": ckpt_sha,
        "best_epoch": meta.get("best_epoch"),
        "is_warm_start": meta.get("is_warm_start"),
        "best_val_rollout": meta.get("best_val_rollout"),
        "gpu_hours": meta.get("gpu_hours"),
        "model_config_now": cfg_now,
        "model_config_checked": cfg_ckpt is not None,
        "vae_files_now": {str(p): _sha(p) for p in vae_paths if Path(p).is_file()},
        "note": (
            "1-step checkpoint not retrained; evaluated in this run (--eval-1step-only) on this run's test splits. "
            "peak_vram_mb and gpu_hours in the eval rows are copied from the checkpoint's training run."
            if evaluated_here else
            "1-step stage not retrained or re-evaluated in this run; its eval JSON lives with the original run."
        ),
    }
    if cfg_ckpt is None:
        record["unverified"] = (
            "checkpoint has no model_config (saved before it was recorded): shape-neutral settings such as "
            "n_heads cannot be checked; the strict weight load confirms parameter shapes only"
        )
        print(f"WARNING: {ckpt.name} has no model_config; n_heads and other shape-neutral settings are unverified")
    (out_dir / "resume_1step.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Resuming {arch} from 1-step checkpoint {ckpt} (sha256 {record['sha256'][:12]}, best_epoch {record['best_epoch']})")
    return {
        "ckpt_path": str(ckpt),
        "sha256": ckpt_sha,
        "best_epoch": meta.get("best_epoch"),
        "is_warm_start": meta.get("is_warm_start"),
        "best_val_rollout": meta.get("best_val_rollout"),
        "peak_vram_mb": float(meta.get("peak_vram_mb", 0.0)),
        "gpu_hours": float(meta.get("gpu_hours", 0.0)),
        "train_seconds": float(meta.get("train_seconds", 0.0)),
    }


def _load_1step_model(arch: str, ckpt: Path, res_ch: int, device: torch.device) -> nn.Module:
    """Build the model from the current width flags and strictly load a 1-step checkpoint (for --eval-1step-only)."""
    meta = torch.load(ckpt, map_location="cpu", weights_only=False)
    if arch == "D0":
        model = FullSpaceResidualCNN(**BIG_C)
    else:
        model = DedicatedResidualLatentTransformer(abs_latent_ch=16, res_latent_ch=res_ch, **BIG_T)
    model.load_state_dict(meta["state_dict"], strict=True)
    return model.to(device).eval()


async def main_async(args: argparse.Namespace) -> None:
    import qualia

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    print(
        f"WarpPhysics Phase 2 Dynamics | stage={args.stage} | device={device} "
        f"({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}) | seed={seed}"
    )

    abs_norm = load_norm_stats(data_dir)
    abs_vae, abs_ckpt = load_frozen_vae(Path(args.abs_vae_ckpt), device)
    res_vae, res_ckpt = load_frozen_vae(Path(args.res_vae_ckpt), device)
    res_ch = int(res_ckpt["latent_channels"])
    res_norm = NormalizationStats.from_dict(res_ckpt["res_norm"])

    train_data = load_split(data_dir, "train")
    subset_idx: Optional[List[int]] = None
    subset_record: Dict[str, Any] = {}
    if args.train_subset:
        k_full = int(train_data["V"].shape[0])
        subset_idx, subset_counts = train_subset_indices(train_data["regime"], args.train_subset)
        train_data = subset_split(train_data, subset_idx)
        subset_sha = hashlib.sha256(json.dumps(subset_idx).encode()).hexdigest()
        subset_record = {
            "train_subset_n": len(subset_idx), "train_subset_sha256": subset_sha, "train_pool_n": k_full,
            "counts_per_regime": subset_counts, "rule": "first n per regime in file order (train_subset_indices)",
            "indices": subset_idx, "seeds": [int(s) for s in train_data["seeds"].tolist()] if "seeds" in train_data else None,
        }
        (out_dir / "train_subset.json").write_text(json.dumps(subset_record, indent=2) + "\n")
        print(f"Train subset: {len(subset_idx)} of {k_full} trajectories {subset_counts} sha256={subset_sha[:16]}")
    val_data = load_split(data_dir, "val")
    tid_data = load_split(data_dir, "test_id")
    tood_data = load_split(data_dir, "test_ood")

    train_pack = build_gpu_split_pack(train_data, abs_norm, device)
    val_pack = build_gpu_split_pack(val_data, abs_norm, device)

    abs_cache = Path(args.abs_cache) if args.abs_cache else Path(args.abs_vae_ckpt).parent
    res_cache = Path(args.res_cache) if args.res_cache else Path(args.res_vae_ckpt).parent
    abs_tag = str(abs_ckpt.get("model_name", Path(args.abs_vae_ckpt).stem))
    res_tag = str(res_ckpt.get("model_name", Path(args.res_vae_ckpt).stem))

    z_abs_tr = torch.load(abs_cache / f"latents_{abs_tag}_train.pt", map_location="cpu", weights_only=False).to(device, dtype=torch.float32)
    z_abs_va = torch.load(abs_cache / f"latents_{abs_tag}_val.pt", map_location="cpu", weights_only=False).to(device, dtype=torch.float32)
    z_res_tr = torch.load(res_cache / f"res_latents_{res_tag}_train.pt", map_location="cpu", weights_only=False).to(device, dtype=torch.float32)
    z_res_va = torch.load(res_cache / f"res_latents_{res_tag}_val.pt", map_location="cpu", weights_only=False).to(device, dtype=torch.float32)
    if subset_idx is not None:
        # The train caches hold one entry per pool trajectory, in train.pt order; keep the same rows.
        k_pool = subset_record["train_pool_n"]
        for name, z in (("abs", z_abs_tr), ("res", z_res_tr)):
            if int(z.shape[0]) != k_pool:
                raise ValueError(f"{name} train latent cache has {z.shape[0]} trajectories; train.pt has {k_pool}")
        it = torch.tensor(subset_idx, dtype=torch.long, device=device)
        z_abs_tr = z_abs_tr.index_select(0, it)
        z_res_tr = z_res_tr.index_select(0, it)

    # Precompute 1-step vel+gravity base latents on train/val once (cached to disk for resume)
    vel_cache_p = out_dir / "vel_base_latents_train_val.pt"
    if vel_cache_p.exists():
        vc = torch.load(vel_cache_p, map_location="cpu", weights_only=False)
        vel_tr = (vc["z_tr"].to(device), vc["V_tr"].to(device))
        vel_va = (vc["z_va"].to(device), vc["V_va"].to(device))
    else:
        print("Precomputing 1-step velocity+gravity base latents for train & val...")
        zt, Vt = precompute_vel_extrap_latents_fast(abs_vae, train_data, abs_norm, device)
        zv, Vv = precompute_vel_extrap_latents_fast(abs_vae, val_data, abs_norm, device)
        torch.save({"z_tr": zt, "V_tr": Vt, "z_va": zv, "V_va": Vv}, vel_cache_p)
        vel_tr = (zt.to(device), Vt.to(device))
        vel_va = (zv.to(device), Vv.to(device))

    curve_tbl = qualia.table(CURVE_TABLE_NAME, title="Phase 2 D0-D3 training and validation rollout curves")

    # Representative synchronized trajectories for comparison_rollouts.pt (contact, onset, separation, cylinder, non-contact)
    demo_keys = [
        ("test_id", 0, 40),   # smooth_no_contact
        ("test_id", 12, 40),  # static_sphere sustained contact
        ("test_id", 25, 40),  # moving_sphere sustained contact
        ("test_id", 26, 40),  # moving_sphere contact onset
        ("test_ood", 0, 40),  # OOD smooth_no_contact
        ("test_ood", 4, 40),  # OOD static_sphere
        ("test_ood", 10, 40), # OOD moving_sphere onset + separation
        ("test_ood", 28, 40), # OOD cylinder collider
    ]

    if args.stage == "pilot":
        print("\n================ STAGE: PILOT (D0 1-step + D3 1-step, 6 epochs) ================")
        _, meta_d0 = await train_d0_cnn(
            "D0_pilot_1step",
            train_pack, val_pack, abs_norm, res_norm, device,
            rollout_steps=1, input_noise_std=0.0, epochs=args.pilot_epochs,
            batch_size=max(8, int(128 * BM["m"])), lr=args.lr, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
        )
        _, meta_d3 = await train_d3_1step(
            "D3_pilot_1step",
            res_ch, train_pack, val_pack, z_abs_tr, z_abs_va, z_res_tr, z_res_va, vel_tr, vel_va,
            abs_vae, res_vae, abs_norm, res_norm, device,
            epochs=args.pilot_epochs, batch_size=max(8, int(128 * BM["m"])), lr=args.lr, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
        )
        pilot_summary = {"D0_pilot_1step": meta_d0, "D3_pilot_1step": meta_d3}
        (out_dir / "pilot_summary.json").write_text(json.dumps(pilot_summary, indent=2) + "\n")
        print("\nPilot summary:", json.dumps(pilot_summary, indent=2))
        return

    # Load existing demo store / results when running modularly
    rollouts_p = out_dir / "comparison_rollouts.pt"
    demo_store: Dict[str, Any] = torch.load(rollouts_p, map_location="cpu", weights_only=False) if rollouts_p.exists() else {}
    populate_demo_metadata(demo_store, tid_data, tood_data, demo_keys)

    canon_all: List[Dict[str, Any]] = []
    detail_all: List[Dict[str, Any]] = []
    timings_record: Dict[str, Any] = {}
    timings_p = out_dir / "matched_hardware_timings.json"
    if timings_p.exists():
        timings_record = json.loads(timings_p.read_text())

    tables_cfg = json.loads(Path("configs/tables.json").read_text())
    dyn_tbl = qualia.table(table_id=tables_cfg["dynamics"]["table_id"])
    det_tbl = qualia.table(
        DETAIL_TABLE_NAME,
        title="Phase 2 dynamics detailed metrics (pooled p95, frame-mean p95, onset/separation, GPU/CPU latency)",
    )

    async def _flush_model_rows(c_rows_m: List[Dict[str, Any]], d_rows_m: List[Dict[str, Any]]) -> None:
        if c_rows_m:
            c_ids = [
                f"P2:{r['method']}:{r['split']}:{r['regime_subset']}:h{r['horizon']}:s{r['seed']}"
                for r in c_rows_m
            ]
            c_rec = await dyn_tbl.write(c_rows_m, row_ids=c_ids)
            await dyn_tbl.flush()
            print(f"  [Qualia] Wrote {len(c_rows_m)} rows to C-41521a42571b: {c_rec}")
            canon_p = out_dir / "phase2_dynamics_canonical.json"
            existing_c = json.loads(canon_p.read_text()) if canon_p.exists() else []
            by_id = {
                f"P2:{r['method']}:{r['split']}:{r['regime_subset']}:h{r['horizon']}:s{r['seed']}": r
                for r in existing_c
            }
            for rid, r in zip(c_ids, c_rows_m):
                by_id[rid] = r
            canon_p.write_text(json.dumps(list(by_id.values()), indent=2) + "\n")
        if d_rows_m:
            d_ids = [
                f"P2:{r['method']}:{r['split']}:{r['regime_subset']}:h{r['horizon']}:s{r['seed']}"
                for r in d_rows_m
            ]
            d_rec = await det_tbl.write(d_rows_m, row_ids=d_ids)
            await det_tbl.flush()
            print(f"  [Qualia] Wrote {len(d_rows_m)} rows to {DETAIL_TABLE_NAME}: {d_rec}")
            det_p = out_dir / "phase2_dynamics_details.json"
            existing_d = json.loads(det_p.read_text()) if det_p.exists() else []
            by_id_d = {
                f"P2:{r['method']}:{r['split']}:{r['regime_subset']}:h{r['horizon']}:s{r['seed']}": r
                for r in existing_d
            }
            for rid, r in zip(d_ids, d_rows_m):
                by_id_d[rid] = r
            det_p.write_text(json.dumps(list(by_id_d.values()), indent=2) + "\n")

    row_extra: Dict[str, Any] = {}  # provenance keys added to every eval row (set when resuming)
    if subset_record:
        row_extra.update(train_subset_n=subset_record["train_subset_n"],
                         train_subset_sha256=subset_record["train_subset_sha256"],
                         train_pool_n=subset_record["train_pool_n"])

    async def _eval_and_record(
        method_name: str,
        exp_tag: str,
        arch_kind: str,
        model: nn.Module,
        meta: Dict[str, Any],
    ) -> None:
        a_vae = abs_vae if arch_kind in ("D1", "D2", "D3") else None
        r_vae = res_vae if arch_kind == "D3" else None
        pinfo = get_param_breakdown(arch_kind, model, a_vae, r_vae)
        latent_dim = 0 if arch_kind == "D0" else (1024 if arch_kind in ("D1", "D2") else 8 * 8 * res_ch)

        gpu_lat = benchmark_neural_step_latency(arch_kind, model, a_vae, r_vae, tid_data, abs_norm, res_norm, device, n_warmup=10, n_steps=100)
        if arch_kind == "D0":
            m_cpu = FullSpaceResidualCNN(**BIG_C)
        elif arch_kind in ("D1", "D2"):
            m_cpu = LatentDynamicsTransformer(mode="direct" if arch_kind == "D1" else "residual")
        else:
            m_cpu = DedicatedResidualLatentTransformer(abs_latent_ch=16, res_latent_ch=res_ch, **BIG_T)
        m_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
        a_cpu = None
        r_cpu = None
        if a_vae is not None:
            a_cpu = SpatialClothVAE(in_channels=6, latent_channels=16, channels=(64, 128, 128))
            a_cpu.load_state_dict({k: v.detach().cpu() for k, v in a_vae.state_dict().items()})
        if r_vae is not None:
            r_cpu = SpatialClothVAE(in_channels=6, latent_channels=res_ch, channels=(64, 128, 128))
            r_cpu.load_state_dict({k: v.detach().cpu() for k, v in r_vae.state_dict().items()})
        cpu_lat = benchmark_neural_step_latency(arch_kind, m_cpu, a_cpu, r_cpu, tid_data, abs_norm, res_norm, torch.device("cpu"), n_warmup=3, n_steps=20)
        timings_record[method_name] = {"gpu": gpu_lat, "cpu": cpu_lat, "params": pinfo}
        timings_p.write_text(json.dumps(timings_record, indent=2) + "\n")

        c_rows_m: List[Dict[str, Any]] = []
        d_rows_m: List[Dict[str, Any]] = []
        for sp_name, sp_data in [("test_id", tid_data), ("test_ood", tood_data)]:
            cr, dr = evaluate_neural_on_split(
                method_name=method_name,
                experiment_tag=exp_tag,
                arch_kind=arch_kind,
                model=model,
                abs_vae=a_vae,
                res_vae=r_vae,
                data=sp_data,
                abs_norm=abs_norm,
                res_norm=res_norm,
                split=sp_name,
                device=device,
                pinfo=pinfo,
                latent_dim=latent_dim,
                gpu_lat=gpu_lat,
                cpu_lat=cpu_lat,
                peak_vram=float(meta["peak_vram_mb"]),
                gpu_hours=float(meta["gpu_hours"]),
                seed=seed,
                demo_store=demo_store,
                demo_keys=demo_keys,
            )
            c_rows_m.extend(cr)
            d_rows_m.extend(dr)
        for r in c_rows_m + d_rows_m:
            r.update(row_extra)

        _print_compact_table(method_name, d_rows_m)
        # Write to a temp name and rename, so a reader (isambard/aggregate_seeds.py) never sees half a file.
        eval_p = out_dir / f"eval_{method_name}_s{seed}.json"
        eval_tmp = eval_p.with_name(eval_p.name + ".tmp")
        eval_tmp.write_text(json.dumps(d_rows_m, indent=2) + "\n")
        os.replace(eval_tmp, eval_p)
        torch.save(demo_store, rollouts_p)
        await _flush_model_rows(c_rows_m, d_rows_m)

    # --- Stage: D0 & D3 ---
    if args.stage in ("d0_d3", "all"):
        if __import__("os").environ.get("ONLY","") in ("","d0"):
            if args.init_1step:
                # Resume: reuse an existing, already evaluated D0 1-step checkpoint
                m_d0_1s = load_resume_1step(
                    "D0", Path(args.init_1step), seed, res_ch, out_dir,
                    evaluated_here=args.eval_1step_only, vae_paths=[Path(args.abs_vae_ckpt), Path(args.res_vae_ckpt)],
                )
                row_extra.update(init_1step_sha256=m_d0_1s["sha256"])
                if args.eval_1step_only:
                    row_extra.update(
                        eval_only_of_checkpoint=True,
                        train_cost_source="peak_vram_mb and gpu_hours copied from the checkpoint's training run",
                    )
                    await _eval_and_record("D0_cnn_1step_tf", "P2_D0", "D0", _load_1step_model("D0", Path(args.init_1step), res_ch, device), m_d0_1s)
                    return
                row_extra.update(gpu_hours_note="includes the 1-step stage's gpu_hours from the checkpoint's training run")
            else:
                # D0 1-step TF
                d0_1s, m_d0_1s = await train_d0_cnn(
                    "D0_cnn_1step_tf",
                    train_pack, val_pack, abs_norm, res_norm, device,
                    rollout_steps=1, input_noise_std=0.0, epochs=args.epochs_d0,
                    batch_size=max(8, int(128 * BM["m"])), lr=args.lr, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
                    select_by_rollout=False,
                )
                await _eval_and_record("D0_cnn_1step_tf", "P2_D0", "D0", d0_1s, m_d0_1s)

            # D0 2-step recursive (warm-started from D0 1-step)
            d0_2s, m_d0_2s = await train_d0_cnn(
                "D0_cnn_2step_rec",
                train_pack, val_pack, abs_norm, res_norm, device,
                rollout_steps=2, input_noise_std=0.0, epochs=args.rec_epochs_d0,
                batch_size=max(8, int(96 * BM["m"])), lr=args.lr * 0.4, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
                init_ckpt=Path(m_d0_1s["ckpt_path"]),
                select_by_rollout=True,
            )
            m_d0_2s["gpu_hours"] += m_d0_1s["gpu_hours"]
            await _eval_and_record("D0_cnn_2step_rec", "P2_D0", "D0", d0_2s, m_d0_2s)

            # D0 4-step recursive + mild input noise (0.0008m = 0.8mm, physically matched to 1-step residual scale)
            d0_4s, m_d0_4s = await train_d0_cnn(
                "D0_cnn_4step_rec_noise",
                train_pack, val_pack, abs_norm, res_norm, device,
                rollout_steps=4, input_noise_std=0.0008, epochs=args.rec_epochs_d0,
                batch_size=max(8, int(64 * BM["m"])), lr=args.lr * 0.25, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
                init_ckpt=Path(m_d0_2s["ckpt_path"]),
                select_by_rollout=True,
            )
            m_d0_4s["gpu_hours"] += m_d0_2s["gpu_hours"]
            await _eval_and_record("D0_cnn_4step_rec_noise", "P2_D0", "D0", d0_4s, m_d0_4s)

        if __import__("os").environ.get("ONLY","") in ("","d3"):
            if args.init_1step:
                # Resume: reuse an existing, already evaluated D3 1-step checkpoint
                m_d3_1s = load_resume_1step(
                    "D3", Path(args.init_1step), seed, res_ch, out_dir,
                    evaluated_here=args.eval_1step_only, vae_paths=[Path(args.abs_vae_ckpt), Path(args.res_vae_ckpt)],
                )
                row_extra.update(init_1step_sha256=m_d3_1s["sha256"])
                if args.eval_1step_only:
                    row_extra.update(
                        eval_only_of_checkpoint=True,
                        train_cost_source="peak_vram_mb and gpu_hours copied from the checkpoint's training run",
                    )
                    await _eval_and_record("D3_ded_resid_tf_1step", "P2_D3", "D3", _load_1step_model("D3", Path(args.init_1step), res_ch, device), m_d3_1s)
                    return
                row_extra.update(gpu_hours_note="includes the 1-step stage's gpu_hours from the checkpoint's training run")
            else:
                # D3 1-step TF
                d3_1s, m_d3_1s = await train_d3_1step(
                    "D3_ded_resid_tf_1step",
                    res_ch, train_pack, val_pack, z_abs_tr, z_abs_va, z_res_tr, z_res_va, vel_tr, vel_va,
                    abs_vae, res_vae, abs_norm, res_norm, device,
                    epochs=args.epochs_tf, batch_size=max(8, int(128 * BM["m"])), lr=args.lr, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
                )
                await _eval_and_record("D3_ded_resid_tf_1step", "P2_D3", "D3", d3_1s, m_d3_1s)

            # D3 2-step recursive fine-tuning (warm-started from D3 1-step)
            d3_2s, m_d3_2s = await finetune_d3_recursive(
                "D3_ded_resid_tf_2step_rec",
                res_ch, Path(m_d3_1s["ckpt_path"]), train_pack, val_pack, abs_vae, res_vae, abs_norm, res_norm,
                device, rollout_steps=2, input_noise_std=0.0, epochs=args.rec_epochs_d3,
                batch_size=max(8, int(64 * BM["m"])), lr=args.lr * 0.25, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
            )
            await _eval_and_record("D3_ded_resid_tf_2step_rec", "P2_D3", "D3", d3_2s, m_d3_2s)

            # D3 4-step recursive + mild noise (warm-started from D3 2-step)
            d3_4s, m_d3_4s = await finetune_d3_recursive(
                "D3_ded_resid_tf_4step_rec_noise",
                res_ch, Path(m_d3_2s["ckpt_path"]), train_pack, val_pack, abs_vae, res_vae, abs_norm, res_norm,
                device, rollout_steps=4, input_noise_std=0.0008, epochs=args.rec_epochs_d3,
                batch_size=max(8, int(48 * BM["m"])), lr=args.lr * 0.15, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
            )
            await _eval_and_record("D3_ded_resid_tf_4step_rec_noise", "P2_D3", "D3", d3_4s, m_d3_4s)

    # --- Stage: D1 & D2 ---
    if args.stage in ("d1_d2", "all"):
        d1_m, m_d1 = await train_d1_or_d2_transformer(
            "D1_direct_abs_tf", "D1", train_pack, val_pack, z_abs_tr, z_abs_va, None, None,
            abs_vae, abs_norm, res_norm, device,
            epochs=args.epochs_tf, batch_size=max(8, int(128 * BM["m"])), lr=args.lr, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
        )
        await _eval_and_record("D1_direct_abs_tf", "P2_D1", "D1", d1_m, m_d1)

        d2_m, m_d2 = await train_d1_or_d2_transformer(
            "D2_abs_resid_tf", "D2", train_pack, val_pack, z_abs_tr, z_abs_va, vel_tr, vel_va,
            abs_vae, abs_norm, res_norm, device,
            epochs=args.epochs_tf, batch_size=max(8, int(128 * BM["m"])), lr=args.lr, seed=seed, out_dir=out_dir, curve_tbl=curve_tbl,
        )
        await _eval_and_record("D2_abs_resid_tf", "P2_D2", "D2", d2_m, m_d2)

    # --- Stage: Numerical baselines & matched-hardware solver timing ---
    if args.stage in ("baselines", "all"):
        print("\n=== Matched-Hardware Synchronized Solver Benchmarks (GPU & CPU) ===")
        gpu_solvers = benchmark_numerical_solvers(tid_data, device)
        cpu_solvers = benchmark_numerical_solvers(tid_data, torch.device("cpu"))
        timings_record["numerical_gpu"] = gpu_solvers
        timings_record["numerical_cpu"] = cpu_solvers
        timings_p.write_text(json.dumps(timings_record, indent=2) + "\n")
        for s_name in ("vel_gravity_extrap", "coarse_xpbd_1x2", "coarse_xpbd_2x4", "auth_xpbd_6x8"):
            print(
                f"  {s_name:20s}: GPU p50={gpu_solvers[s_name]['p50_ms']:6.2f}ms (p95={gpu_solvers[s_name]['p95_ms']:6.2f}ms) | "
                f"CPU p50={cpu_solvers[s_name]['p50_ms']:6.2f}ms (p95={cpu_solvers[s_name]['p95_ms']:6.2f}ms)"
            )

        num_detail_rows: List[Dict[str, Any]] = []
        for sp_name, sp_data in [("test_id", tid_data), ("test_ood", tood_data)]:
            nr = evaluate_numerical_baselines_exact(
                sp_data, sp_name, gpu_solvers, cpu_solvers, demo_store=demo_store, demo_keys=demo_keys
            )
            num_detail_rows.extend(nr)
        (out_dir / "numerical_baselines_exact.json").write_text(json.dumps(num_detail_rows, indent=2) + "\n")
        torch.save(demo_store, rollouts_p)
        await _flush_model_rows([], num_detail_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["pilot", "d0_d3", "d1_d2", "baselines", "all"],
        default="pilot",
    )
    parser.add_argument("--data-dir", default="data/cloth_v1")
    parser.add_argument("--abs-cache", default="")
    parser.add_argument("--res-cache", default="")
    parser.add_argument("--abs-vae-ckpt", default="artifacts/e1/spatial_vae_kl1e-4.pt")
    parser.add_argument("--res-vae-ckpt", default="artifacts/phase2_reps/resid_vae_8x8x16.pt")
    parser.add_argument("--out-dir", default="artifacts/phase2_dynamics")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pilot-epochs", type=int, default=6)
    parser.add_argument("--epochs-d0", type=int, default=30)
    parser.add_argument("--rec-epochs-d0", type=int, default=12)
    parser.add_argument("--epochs-tf", type=int, default=25)
    parser.add_argument("--rec-epochs-d3", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn-base-ch", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--batch-mult", type=float, default=1.0)
    parser.add_argument(
        "--train-subset", type=int, default=0,
        help="Train on a regime-stratified subset of N trajectories of the train split (first N per regime in "
        "file order, counts as in gen_scaled_v2.py). Val and test splits are untouched. 0 (default): full split.",
    )
    parser.add_argument(
        "--init-1step", default="",
        help="Existing 1-step checkpoint (D0_cnn_1step_tf_s<seed>.pt or D3_ded_resid_tf_1step_s<seed>.pt). "
        "Skips 1-step training and evaluation and runs only the 2-step and 4-step stages from it. "
        "Needs --stage d0_d3 and ONLY=d0 or ONLY=d3; architecture flags and --seed must match the checkpoint.",
    )
    parser.add_argument(
        "--eval-1step-only", action="store_true",
        help="With --init-1step: evaluate that checkpoint on this run's test_id/test_ood splits, then stop "
        "(no training). Gives a same-data, same-hardware 1-step row next to resumed 2/4-step rows.",
    )
    parser.add_argument(
        "--grad-ckpt", action="store_true",
        help="Activation checkpointing in the D3 transformer (recompute instead of store). Same arithmetic, "
        "less GPU memory; off by default. Used for D3 configs whose recursive stages do not fit in memory.",
    )
    args = parser.parse_args()
    DedicatedResidualLatentTransformer.grad_checkpoint = bool(args.grad_ckpt)
    if args.train_subset < 0:
        parser.error("--train-subset must be >= 0")
    if args.train_subset and args.init_1step:
        parser.error("--train-subset cannot be combined with --init-1step (the checkpoint was trained on another set)")
    if args.eval_1step_only and not args.init_1step:
        parser.error("--eval-1step-only needs --init-1step")
    if args.init_1step:
        only = __import__("os").environ.get("ONLY", "")
        if args.stage != "d0_d3" or only not in ("d0", "d3"):
            parser.error("--init-1step needs --stage d0_d3 and ONLY=d0 or ONLY=d3")
    if args.cnn_base_ch != 64:
        BIG_C["base_ch"] = args.cnn_base_ch
    if (args.d_model, args.n_layers, args.n_heads) != (192, 4, 6):
        BIG_T.update(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads)
    BM["m"] = args.batch_mult
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
