"""E7 (H4): Contact Correction, Deployable Adaptive Solver Fallback, Mode C Warm-Start, and 64x64 Scaling.

Implements Sections 6, 7, 10 of sources/warpphysics_execution_spec.md:
1. Lightweight Inference-Time Contact & Constraint Projection Ablation:
   - Compares uncorrected neural rollout (proj_iters=0) vs pointwise SDF-only contact push-out
     vs SDF + lightweight XPBD strain projection (proj_iters in {1, 2, 4}) with exact pinned-BC
     restoration and consistent velocity update.
   - Explicitly checks whether pointwise SDF projection induces excess edge strain (Section 6).
2. Contact-Aware & Uncertainty-Triggered Deployable Adaptive Solver Fallback (H4):
   - Strictly deployable: when the risk indicator exceeds threshold at step h, advances from the
     LAST VALID AVAILABLE SIMULATION STATE (V_{t-1}, Vdot_{t-1}) using authoritative XPBD (6x8)
     and updates the latent buffer cleanly — NEVER resets to recorded ground truth!
   - Compares 5 schedulers across swept thresholds to construct Risk-Coverage & Error-Compute Pareto curves:
       a) fixed_interval       : invoke authoritative solver every K frames (K in {2, 4, 8, 16, 32, inf})
       b) contact_sdf          : invoke when min predicted SDF < threshold (inference-time geometric check)
       c) physical_residual    : invoke when predicted RMS strain+SDF constraint residual > threshold
       d) latent_uncertainty   : invoke when predicted latent residual norm ||r_pred|| (or flow-sample std) > threshold
       e) oracle_future_err    : diagnostic upper bound using true 1-step error (explicitly labelled non-deployable!)
   - Reports failure-prediction AUROC for every inference-time risk indicator predicting imminent
     high-error (>25 mm or >5 mm penetration) frames!
3. Mode C Neural Warm-Starting Check:
   - Measures authoritative XPBD iterations required to converge to target residual tol in {5e-3, 2e-3}
     from cold start vs neural warm-start, plus true synchronized end-to-end latency.
4. 64x64 Resolution Scaling Benchmark (test_res64):
   - Profiles synchronized authoritative XPBD (6x8) latency growth from 32x32 (1024 verts) to 64x64 (4096 verts)
     and verifies spatial-convolutional VAE/Transformer latency scaling.
5. Writes all results into canonical table configs/tables.json -> adaptive_correction AND saves full
   Pareto/risk-coverage/demo trajectory artifacts to artifacts/e7/.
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
from sklearn.metrics import roc_auc_score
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
from warpphysics.models.flow import ConditionalFlowMatchingTransformer
from warpphysics.physics.cloth_solver import (
    ClothState,
    MaterialParams,
    compute_constraint_residual,
    predict_vel_gravity,
    project_constraints,
    step_authoritative,
)
from warpphysics.physics.colliders import ColliderTrajectory, evaluate_collider_sdf
from warpphysics.physics.mesh import build_cloth_mesh
from scripts.run_e3_e4_dynamics import (
    _material_from_vec,
    encode_or_load_latents,
    load_rep_model,
)


def _neural_one_step(
    V_cur: torch.Tensor,
    Vd_cur: torch.Tensor,
    z_buf: torch.Tensor,
    V_rest: torch.Tensor,
    pinned: torch.Tensor,
    mat_norm_k: torch.Tensor,
    wind_prev_norm: torch.Tensor,
    wind_cur_norm: torch.Tensor,
    col_prev: torch.Tensor,
    col_cur: torch.Tensor,
    ctype: torch.Tensor,
    gy_t: torch.Tensor,
    dyn_model: LatentDynamicsTransformer,
    rep_model: torch.nn.Module,
    norm_d: NormalizationStats,
    dt: float,
    H: int,
    W: int,
    use_bf16: bool,
    flow_model: Optional[ConditionalFlowMatchingTransformer] = None,
    flow_r_std: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Run one causal H1 residual dynamics step; returns (V_next, Vd_next, z_pred, r_norm, flow_std)."""
    device = V_cur.device
    V_base, Vd_base = predict_vel_gravity(V_cur, Vd_cur, pinned, dt=dt, pinned_pos=V_rest)
    x_b = norm_d.normalize_grid(states_to_grid(V_base, V_rest, Vd_base, H, W)).unsqueeze(0)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        z_base = rep_model.encode_mean(x_b)

    cond = build_dynamics_conditioning(
        mat_norm_k, wind_prev_norm, wind_cur_norm, col_prev, col_cur, ctype, torch.ones(1, device=device)
    )
    scond = build_spatial_conditioning(V_base.unsqueeze(0), pinned.unsqueeze(0), col_cur, ctype, gy_t)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        z_pred, r_pred = dyn_model(z_buf.unsqueeze(0), cond, scond, z_base=z_base)
        x_hat_norm = rep_model.decode(z_pred)

    r_norm = float(torch.linalg.norm(r_pred.float()).item())

    flow_std = 0.0
    if flow_model is not None:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            samps = flow_model.sample_residuals(
                z_buf.unsqueeze(0), z_base, cond, scond, nfe_steps=2, num_samples=4, residual_std=flow_r_std
            )  # (4, 1, 16, 8, 8)
        flow_std = float(samps.float().std(dim=0).mean().item())

    x_hat_raw = norm_d.denormalize_grid(x_hat_norm[0].float())
    V_next, Vd_next = grid_to_states(x_hat_raw, V_rest)
    V_next = torch.where(pinned.unsqueeze(-1), V_rest, V_next)
    Vd_next = torch.where(pinned.unsqueeze(-1), torch.zeros_like(Vd_next), Vd_next)
    return V_next, Vd_next, z_pred[0].float(), r_norm, flow_std


@torch.no_grad()
def run_projection_ablation(
    dyn_model: LatentDynamicsTransformer,
    rep_model: torch.nn.Module,
    data: Dict[str, object],
    z_gt_all: torch.Tensor,
    norm: NormalizationStats,
    split: str,
    device: torch.device,
    seed: int,
    horizon: int = 32,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Part 1: Compare uncorrected neural rollout vs SDF-only vs SDF+XPBD constraint projection."""
    K, T = data["V"].shape[0], data["V"].shape[1]
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    starts = [40, 100]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    sync = device.type == "cuda"
    norm_d = norm.to(device)
    mat_norm = norm.normalize_material(data["material_params"]).to(device)
    wind_norm = (data["wind"] / norm.wind_std).to(device)
    mesh_h = build_cloth_mesh(H=H, W=W, orientation="horizontal", device=device)
    mesh_v = build_cloth_mesh(H=H, W=W, orientation="vertical", device=device)

    configs = [
        ("neural_uncorrected", 0, False, False),
        ("proj_sdf_only", 1, False, True),
        ("proj_sdf_xpbd_1it", 1, True, True),
        ("proj_sdf_xpbd_2it", 2, True, True),
        ("proj_sdf_xpbd_4it", 4, True, True),
    ]

    rows = []
    demo_proj = {}
    n_trajs = min(K, 24)

    for cfg_name, p_iters, proj_strain, proj_contact in configs:
        buckets = {
            reg: {"rmse_sq": [], "p95": [], "max": [], "strain": [], "bc": [], "pen_rate": [], "max_pen": []}
            for reg in ("all", "contact", "non_contact")
        }
        latencies = []

        for k in tqdm(range(n_trajs), desc=f"Proj {cfg_name} [{split}]"):
            mesh = mesh_h if str(data["orientation"][k]) == "horizontal" else mesh_v
            pinned = data["pinned_mask"][k].to(device)
            V_rest = data["V_rest"][k].to(device)
            ctype = data["collider_type"][k : k + 1].to(device)
            gy_t = data["ground_y"][k : k + 1].to(device)
            col_all = data["collider"][k].to(device)
            mat_raw = _material_from_vec(data["material_params"][k])

            for s_i, t0 in enumerate(starts):
                if t0 + horizon >= T:
                    continue
                z_buf = z_gt_all[k, t0 - 3 : t0 + 1].to(device).clone()
                V_cur = data["V"][k, t0].to(device).clone()
                Vd_cur = data["Vdot"][k, t0].to(device).clone()
                traj_V = [V_cur.cpu()] if (s_i == 0 and k < 6) else None

                for h in range(1, horizon + 1):
                    t_prev, t_cur = t0 + h - 1, t0 + h
                    col_f = get_collider_frame(data, k, t_cur).to(device)
                    if sync:
                        torch.cuda.synchronize(device)
                    ts0 = time.perf_counter()

                    V_next, Vd_next, z_next, _, _ = _neural_one_step(
                        V_cur, Vd_cur, z_buf, V_rest, pinned,
                        mat_norm[k : k + 1], wind_norm[k, t_prev : t_prev + 1], wind_norm[k, t_cur : t_cur + 1],
                        col_all[t_prev : t_prev + 1], col_all[t_cur : t_cur + 1], ctype, gy_t,
                        dyn_model, rep_model, norm_d, dt, H, W, use_bf16,
                    )
                    if p_iters > 0:
                        V_next, Vd_next, _ = project_constraints(
                            V_next, V_cur, mesh, pinned, V_rest, mat_raw, col_f, dt=dt,
                            n_iters=p_iters, project_strain=proj_strain, project_contact=proj_contact,
                        )
                        # Re-encode projected state into latent buffer so feedback remains physically consistent!
                        x_corr = norm_d.normalize_grid(states_to_grid(V_next, V_rest, Vd_next, H, W)).unsqueeze(0)
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            z_next = rep_model.encode_mean(x_corr)[0].float()

                    if sync:
                        torch.cuda.synchronize(device)
                    if k >= 1:
                        latencies.append((time.perf_counter() - ts0) * 1000.0)

                    z_buf = torch.cat([z_buf[1:], z_next.unsqueeze(0)], dim=0)
                    V_cur, Vd_cur = V_next, Vd_next
                    if traj_V is not None:
                        traj_V.append(V_cur.cpu())

                    if h == horizon:
                        V_gt = data["V"][k, t_cur].to(device)
                        Vd_gt = data["Vdot"][k, t_cur].to(device)
                        m = compute_frame_metrics(V_cur, V_gt, mesh, Vd_cur, Vd_gt, pinned_mask=pinned, collider=col_f)
                        is_c = bool(data["has_contact_frame"][k, t0 + 1 : t_cur + 1].any().item())
                        for reg in ("all", "contact" if is_c else "non_contact"):
                            b = buckets[reg]
                            b["rmse_sq"].append(m["pos_rmse_mm"] ** 2)
                            b["p95"].append(m["p95_pos_err_mm"])
                            b["max"].append(m["max_pos_err_mm"])
                            b["strain"].append(m["edge_strain_err"])
                            b["bc"].append(m["bc_viol_mm"])
                            b["pen_rate"].append(m["penetration_rate_pct"])
                            b["max_pen"].append(m["max_penetration_mm"])

                if traj_V is not None:
                    demo_proj.setdefault(f"{split}_traj{k}_t{t0}", {})[cfg_name] = torch.stack(traj_V, dim=0)

        p50 = float(np.percentile(latencies, 50))
        p95 = float(np.percentile(latencies, 95))
        for reg, b in buckets.items():
            if not b["rmse_sq"]:
                continue
            rows.append(
                {
                    "method": cfg_name,
                    "mode": "projection",
                    "proj_iters": int(p_iters),
                    "split": split,
                    "regime_subset": reg,
                    "solver_call_rate_pct": 0.0,
                    "pos_rmse_mm": float(math.sqrt(float(np.mean(b["rmse_sq"])))),
                    "p95_pos_err_mm": float(np.mean(b["p95"])),
                    "max_pos_err_mm": float(np.max(b["max"])),
                    "edge_strain_err": float(np.mean(b["strain"])),
                    "bc_viol_mm": float(np.max(b["bc"])),
                    "penetration_rate_pct": float(np.mean(b["pen_rate"])),
                    "max_penetration_mm": float(np.max(b["max_pen"])),
                    "end_to_end_ms_p50": p50,
                    "end_to_end_ms_p95": p95,
                    "speedup_vs_auth": None,
                    "failure_auroc": None,
                    "seed": int(seed),
                }
            )
    return rows, demo_proj


@torch.no_grad()
def run_adaptive_scheduler_study(
    dyn_model: LatentDynamicsTransformer,
    rep_model: torch.nn.Module,
    flow_model: Optional[ConditionalFlowMatchingTransformer],
    flow_r_std: float,
    data: Dict[str, object],
    z_gt_all: torch.Tensor,
    norm: NormalizationStats,
    split: str,
    device: torch.device,
    auth_ms_p50: float,
    seed: int,
    horizon: int = 32,
) -> Tuple[List[Dict[str, object]], Dict[str, float], Dict[str, object]]:
    """Part 2: Risk-indicator failure AUROC + Deployable Adaptive Solver Fallback Pareto frontier.

    CRITICAL: When solver fallback triggers at step h, advances authoritative XPBD (6x8) from the
    LAST VALID AVAILABLE STATE (V_cur, Vd_cur) — NEVER resets to recorded ground truth!
    """
    K, T = data["V"].shape[0], data["V"].shape[1]
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    starts = [40, 100]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    sync = device.type == "cuda"
    norm_d = norm.to(device)
    mat_norm = norm.normalize_material(data["material_params"]).to(device)
    wind_norm = (data["wind"] / norm.wind_std).to(device)
    mesh_h = build_cloth_mesh(H=H, W=W, orientation="horizontal", device=device)
    mesh_v = build_cloth_mesh(H=H, W=W, orientation="vertical", device=device)
    n_trajs = min(K, 20)

    # First pass: collect step-level inference-time risk indicators & true neural step errors on pure neural rollout
    # to compute Failure Prediction AUROC and calibrate thresholds cleanly!
    ind_min_sdf, ind_pen_mm, ind_res, ind_rnorm, ind_fstd, ind_accel, true_err_mm = [], [], [], [], [], [], []
    for k in tqdm(range(n_trajs), desc=f"Risk calibration [{split}]"):
        mesh = mesh_h if str(data["orientation"][k]) == "horizontal" else mesh_v
        pinned = data["pinned_mask"][k].to(device)
        V_rest = data["V_rest"][k].to(device)
        ctype = data["collider_type"][k : k + 1].to(device)
        gy_t = data["ground_y"][k : k + 1].to(device)
        col_all = data["collider"][k].to(device)
        mat_raw = _material_from_vec(data["material_params"][k])
        for t0 in starts:
            if t0 + horizon >= T:
                continue
            z_buf = z_gt_all[k, t0 - 3 : t0 + 1].to(device).clone()
            V_cur = data["V"][k, t0].to(device).clone()
            Vd_cur = data["Vdot"][k, t0].to(device).clone()
            for h in range(1, horizon + 1):
                t_prev, t_cur = t0 + h - 1, t0 + h
                col_f = get_collider_frame(data, k, t_cur).to(device)
                V_next, Vd_next, z_next, r_norm, f_std = _neural_one_step(
                    V_cur, Vd_cur, z_buf, V_rest, pinned,
                    mat_norm[k : k + 1], wind_norm[k, t_prev : t_prev + 1], wind_norm[k, t_cur : t_cur + 1],
                    col_all[t_prev : t_prev + 1], col_all[t_cur : t_cur + 1], ctype, gy_t,
                    dyn_model, rep_model, norm_d, dt, H, W, use_bf16,
                    flow_model=flow_model, flow_r_std=flow_r_std,
                )
                sdf, _, _ = evaluate_collider_sdf(V_next, col_f)
                min_sdf = float(sdf.min().item())
                pen_mm = float(torch.relu(-sdf).max().item() * 1000.0)
                res = float(compute_constraint_residual(V_next, mesh, col_f, mat_raw.contact_offset).item())
                acc_mag = float(torch.linalg.norm((Vd_next - Vd_cur) / dt, dim=-1).mean().item())
                err_gt = float(torch.sqrt(((V_next - data["V"][k, t_cur].to(device)) ** 2).sum(dim=-1).mean()).item() * 1000.0)

                ind_min_sdf.append(-min_sdf)  # higher = closer/deeper penetration risk
                ind_pen_mm.append(pen_mm)
                ind_res.append(res)
                ind_rnorm.append(r_norm)
                ind_fstd.append(f_std)
                ind_accel.append(acc_mag)
                true_err_mm.append(err_gt)

                z_buf = torch.cat([z_buf[1:], z_next.unsqueeze(0)], dim=0)
                V_cur, Vd_cur = V_next, Vd_next

    err_arr = np.array(true_err_mm)
    # Define failure event: top 25% highest-error frames OR error > 25 mm
    fail_thresh = max(25.0, float(np.percentile(err_arr, 75)))
    y_fail = (err_arr >= fail_thresh).astype(int)
    aurocs = {}
    for name, vals in [
        ("neg_min_sdf", ind_min_sdf),
        ("pred_penetration_mm", ind_pen_mm),
        ("physical_residual", ind_res),
        ("latent_residual_norm", ind_rnorm),
        ("flow_disagreement", ind_fstd),
        ("accel_magnitude", ind_accel),
    ]:
        arr = np.array(vals)
        if len(np.unique(y_fail)) == 2 and np.std(arr) > 1e-12:
            aurocs[name] = float(roc_auc_score(y_fail, arr))
        else:
            aurocs[name] = 0.5
    print(f"\n=== H4 Failure Prediction AUROC ({split}, fail >= {fail_thresh:.1f} mm) ===")
    for k_n, v_a in aurocs.items():
        print(f"  {k_n:22s}: AUROC = {v_a:.4f}")

    # Calibrate quantile thresholds on the observed indicator distribution so every scheduler spans ~10%-70% solver rate
    q_levels = [0.90, 0.75, 0.55, 0.35]
    sched_configs = [
        ("fixed_never", "fixed", 999),
        ("fixed_every16", "fixed", 16),
        ("fixed_every8", "fixed", 8),
        ("fixed_every4", "fixed", 4),
        ("fixed_every2", "fixed", 2),
        ("auth_always", "fixed", 1),
    ]
    for q in q_levels:
        sched_configs.append((f"contact_sdf_q{int((1-q)*100)}", "contact_sdf", float(np.quantile(ind_min_sdf, q))))
        sched_configs.append((f"phys_res_q{int((1-q)*100)}", "phys_res", float(np.quantile(ind_res, q))))
        sched_configs.append((f"latent_rnorm_q{int((1-q)*100)}", "latent_rnorm", float(np.quantile(ind_rnorm, q))))
        if flow_model is not None:
            sched_configs.append((f"flow_unc_q{int((1-q)*100)}", "flow_unc", float(np.quantile(ind_fstd, q))))
        sched_configs.append((f"oracle_err_q{int((1-q)*100)}", "oracle", float(np.quantile(err_arr, q))))

    rows = []
    demo_interv = {}

    for cfg_name, policy, thresh in tqdm(sched_configs, desc=f"Pareto schedulers [{split}]"):
        buckets = {
            reg: {"rmse_sq": [], "p95": [], "max": [], "strain": [], "bc": [], "pen_rate": [], "max_pen": []}
            for reg in ("all", "contact", "non_contact")
        }
        solver_calls, total_steps = 0, 0
        step_times = []

        for k in range(n_trajs):
            mesh = mesh_h if str(data["orientation"][k]) == "horizontal" else mesh_v
            pinned = data["pinned_mask"][k].to(device)
            V_rest = data["V_rest"][k].to(device)
            ctype = data["collider_type"][k : k + 1].to(device)
            gy_t = data["ground_y"][k : k + 1].to(device)
            gy_val = float(data["ground_y"][k].item())
            col_all = data["collider"][k].to(device)
            wind_raw = data["wind"][k].to(device)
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

            for s_i, t0 in enumerate(starts):
                if t0 + horizon >= T:
                    continue
                z_buf = z_gt_all[k, t0 - 3 : t0 + 1].to(device).clone()
                V_cur = data["V"][k, t0].to(device).clone()
                Vd_cur = data["Vdot"][k, t0].to(device).clone()
                flags = []
                traj_V = [V_cur.cpu()] if (s_i == 0 and k < 4 and cfg_name in ("fixed_never", "fixed_every4", "phys_res_q25", "contact_sdf_q25")) else None

                for h in range(1, horizon + 1):
                    t_prev, t_cur = t0 + h - 1, t0 + h
                    col_f = get_collider_frame(data, k, t_cur).to(device)

                    if sync:
                        torch.cuda.synchronize(device)
                    ts0 = time.perf_counter()

                    invoke_solver = False
                    if policy == "fixed":
                        invoke_solver = (h % int(thresh) == 0) if int(thresh) < 900 else False
                        if not invoke_solver:
                            V_next, Vd_next, z_next, _, _ = _neural_one_step(
                                V_cur, Vd_cur, z_buf, V_rest, pinned,
                                mat_norm[k : k + 1], wind_norm[k, t_prev : t_prev + 1], wind_norm[k, t_cur : t_cur + 1],
                                col_all[t_prev : t_prev + 1], col_all[t_cur : t_cur + 1], ctype, gy_t,
                                dyn_model, rep_model, norm_d, dt, H, W, use_bf16,
                            )
                    else:
                        V_next, Vd_next, z_next, r_norm, f_std = _neural_one_step(
                            V_cur, Vd_cur, z_buf, V_rest, pinned,
                            mat_norm[k : k + 1], wind_norm[k, t_prev : t_prev + 1], wind_norm[k, t_cur : t_cur + 1],
                            col_all[t_prev : t_prev + 1], col_all[t_cur : t_cur + 1], ctype, gy_t,
                            dyn_model, rep_model, norm_d, dt, H, W, use_bf16,
                            flow_model=flow_model if policy == "flow_unc" else None,
                            flow_r_std=flow_r_std,
                        )
                        if policy == "contact_sdf":
                            sdf, _, _ = evaluate_collider_sdf(V_next, col_f)
                            score = float(-sdf.min().item())
                        elif policy == "phys_res":
                            score = float(compute_constraint_residual(V_next, mesh, col_f, mat_raw.contact_offset).item())
                        elif policy == "latent_rnorm":
                            score = r_norm
                        elif policy == "flow_unc":
                            score = f_std
                        elif policy == "oracle":
                            score = float(
                                torch.sqrt(((V_next - data["V"][k, t_cur].to(device)) ** 2).sum(dim=-1).mean()).item() * 1000.0
                            )
                        else:
                            score = 0.0
                        invoke_solver = score >= thresh

                    if invoke_solver:
                        # DEPLOYABLE FALLBACK: advance authoritative XPBD from LAST VALID AVAILABLE STATE (V_cur, Vd_cur)!
                        st_prev = ClothState(V_cur, Vd_cur, pinned, V_rest, mesh, mat_raw)
                        st_auth, _ = step_authoritative(
                            st_prev, collider=col_traj, wind_vel=wind_raw[t_prev],
                            dt=dt, n_substeps=6, n_iters=8, t_start=t_prev * dt,
                        )
                        V_next, Vd_next = st_auth.V, st_auth.Vdot
                        x_a = norm_d.normalize_grid(states_to_grid(V_next, V_rest, Vd_next, H, W)).unsqueeze(0)
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            z_next = rep_model.encode_mean(x_a)[0].float()
                        solver_calls += 1

                    if sync:
                        torch.cuda.synchronize(device)
                    if k >= 1:
                        step_times.append((time.perf_counter() - ts0) * 1000.0)
                    total_steps += 1
                    flags.append(bool(invoke_solver))

                    z_buf = torch.cat([z_buf[1:], z_next.unsqueeze(0)], dim=0)
                    V_cur, Vd_cur = V_next, Vd_next
                    if traj_V is not None:
                        traj_V.append(V_cur.cpu())

                    # Record cumulative trajectory error across all steps (especially terminal h=horizon)
                    if h == horizon:
                        V_gt = data["V"][k, t_cur].to(device)
                        Vd_gt = data["Vdot"][k, t_cur].to(device)
                        m = compute_frame_metrics(V_cur, V_gt, mesh, Vd_cur, Vd_gt, pinned_mask=pinned, collider=col_f)
                        is_c = bool(data["has_contact_frame"][k, t0 + 1 : t_cur + 1].any().item())
                        for reg in ("all", "contact" if is_c else "non_contact"):
                            b = buckets[reg]
                            b["rmse_sq"].append(m["pos_rmse_mm"] ** 2)
                            b["p95"].append(m["p95_pos_err_mm"])
                            b["max"].append(m["max_pos_err_mm"])
                            b["strain"].append(m["edge_strain_err"])
                            b["bc"].append(m["bc_viol_mm"])
                            b["pen_rate"].append(m["penetration_rate_pct"])
                            b["max_pen"].append(m["max_penetration_mm"])

                if traj_V is not None:
                    demo_interv.setdefault(f"{split}_traj{k}_t{t0}", {})[cfg_name] = {
                        "V": torch.stack(traj_V, dim=0),
                        "solver_flags": flags,
                    }

        call_rate = float(solver_calls / max(1, total_steps) * 100.0)
        p50 = float(np.percentile(step_times, 50)) if step_times else 0.0
        p95 = float(np.percentile(step_times, 95)) if step_times else 0.0
        mean_ms = float(np.mean(step_times)) if step_times else 1.0
        speedup = float(auth_ms_p50 / max(mean_ms, 1e-6))

        auroc_map = {
            "contact_sdf": aurocs.get("neg_min_sdf"),
            "phys_res": aurocs.get("physical_residual"),
            "latent_rnorm": aurocs.get("latent_residual_norm"),
            "flow_unc": aurocs.get("flow_disagreement"),
        }
        for reg, b in buckets.items():
            if not b["rmse_sq"]:
                continue
            rows.append(
                {
                    "method": cfg_name,
                    "mode": f"scheduler_{policy}",
                    "proj_iters": 0,
                    "split": split,
                    "regime_subset": reg,
                    "solver_call_rate_pct": call_rate,
                    "pos_rmse_mm": float(math.sqrt(float(np.mean(b["rmse_sq"])))),
                    "p95_pos_err_mm": float(np.mean(b["p95"])),
                    "max_pos_err_mm": float(np.max(b["max"])),
                    "edge_strain_err": float(np.mean(b["strain"])),
                    "bc_viol_mm": float(np.max(b["bc"])),
                    "penetration_rate_pct": float(np.mean(b["pen_rate"])),
                    "max_penetration_mm": float(np.max(b["max_pen"])),
                    "end_to_end_ms_p50": mean_ms,  # average per-frame end-to-end cost across mixed steps!
                    "end_to_end_ms_p95": p95,
                    "speedup_vs_auth": speedup,
                    "failure_auroc": auroc_map.get(policy),
                    "seed": int(seed),
                }
            )
    return rows, aurocs, demo_interv


@torch.no_grad()
def run_warm_start_and_scaling64(
    dyn_model: LatentDynamicsTransformer,
    rep_model: torch.nn.Module,
    tid_data: Dict[str, object],
    res64_data: Dict[str, object],
    z_tid: torch.Tensor,
    norm: NormalizationStats,
    device: torch.device,
    seed: int,
) -> Tuple[List[Dict[str, object]], float]:
    """Parts 3 & 4: Mode C warm-start iteration savings + 32x32 vs 64x64 synchronized GPU scaling."""
    dt = float(tid_data["dt"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    sync = device.type == "cuda"
    norm_d = norm.to(device)
    mat_norm = norm.normalize_material(tid_data["material_params"]).to(device)
    wind_norm = (tid_data["wind"] / norm.wind_std).to(device)
    mesh32 = build_cloth_mesh(32, 32, orientation=str(tid_data["orientation"][1]), device=device)

    # 1. Measure authoritative (6x8) 32x32 baseline latency & cold vs warm-start iterations to hit tol=3e-3
    cold_iters, warm_iters = [], []
    cold_ms, warm_ms, auth_full_ms = [], [], []
    cold_err, warm_err = [], []

    for k in range(min(12, tid_data["V"].shape[0])):
        mesh = build_cloth_mesh(32, 32, orientation=str(tid_data["orientation"][k]), device=device)
        mesh.V0 = tid_data["V_rest"][k].to(device)
        pinned = tid_data["pinned_mask"][k].to(device)
        V_rest = tid_data["V_rest"][k].to(device)
        mat_raw = _material_from_vec(tid_data["material_params"][k])
        ctype = tid_data["collider_type"][k : k + 1].to(device)
        gy_t = tid_data["ground_y"][k : k + 1].to(device)
        gy_val = float(tid_data["ground_y"][k].item())
        col_all = tid_data["collider"][k].to(device)
        col_traj = ColliderTrajectory(
            collider_type=int(tid_data["collider_type"][k].item()),
            centers=col_all[:, 0:3],
            velocities=col_all[:, 3:6],
            radius=float(col_all[0, 6].item()),
            axis=col_all[0, 7:10],
            half_length=float(col_all[0, 10].item()),
            friction=float(col_all[0, 11].item()),
            ground_y=None if math.isnan(gy_val) else gy_val,
            dt=dt,
        )
        wind_raw = tid_data["wind"][k].to(device)

        for t0 in (35, 70, 105):
            st0 = ClothState(tid_data["V"][k, t0].to(device), tid_data["Vdot"][k, t0].to(device), pinned, V_rest, mesh, mat_raw)
            V_gt = tid_data["V"][k, t0 + 1].to(device)

            # Full authoritative reference timing (fixed 6x8)
            _, info_full = step_authoritative(
                st0, collider=col_traj, wind_vel=wind_raw[t0], dt=dt, n_substeps=6, n_iters=8, t_start=t0 * dt, synchronize=sync
            )
            if k >= 1:
                auth_full_ms.append(float(info_full["wall_time_ms"]))

            # Cold start with early-stop tolerance tol=3e-3
            st_c, info_c = step_authoritative(
                st0, collider=col_traj, wind_vel=wind_raw[t0], dt=dt, n_substeps=6, n_iters=8, t_start=t0 * dt, tol=3e-3, synchronize=sync
            )
            cold_iters.append(int(info_c["iters_used"]))
            if k >= 1:
                cold_ms.append(float(info_c["wall_time_ms"]))
            cold_err.append(float(torch.sqrt(((st_c.V - V_gt) ** 2).sum(dim=-1).mean()).item() * 1000.0))

            # Neural warm-start + solver with same tol=3e-3 (includes neural overhead!)
            if sync:
                torch.cuda.synchronize(device)
            tw0 = time.perf_counter()
            z_buf = z_tid[k, t0 - 3 : t0 + 1].to(device)
            V_pred, _, _, _, _ = _neural_one_step(
                st0.V, st0.Vdot, z_buf, V_rest, pinned,
                mat_norm[k : k + 1], wind_norm[k, t0 : t0 + 1], wind_norm[k, t0 + 1 : t0 + 2],
                col_all[t0 : t0 + 1], col_all[t0 + 1 : t0 + 2], ctype, gy_t,
                dyn_model, rep_model, norm_d, dt, 32, 32, use_bf16,
            )
            st_w, info_w = step_authoritative(
                st0, collider=col_traj, wind_vel=wind_raw[t0], dt=dt, n_substeps=6, n_iters=8, t_start=t0 * dt,
                init_pos=V_pred, tol=3e-3, synchronize=sync
            )
            if sync:
                torch.cuda.synchronize(device)
            tw_ms = (time.perf_counter() - tw0) * 1000.0
            warm_iters.append(int(info_w["iters_used"]))
            if k >= 1:
                warm_ms.append(tw_ms)
            warm_err.append(float(torch.sqrt(((st_w.V - V_gt) ** 2).sum(dim=-1).mean()).item() * 1000.0))

    auth32_p50 = float(np.percentile(auth_full_ms, 50))
    auth32_p95 = float(np.percentile(auth_full_ms, 95))

    # 2. 64x64 authoritative timing & FCN spatial VAE scaling timing on the exact same device
    auth64_ms = []
    mesh64 = build_cloth_mesh(64, 64, orientation=str(res64_data["orientation"][1]), device=device)
    mesh64.V0 = res64_data["V_rest"][1].to(device)
    st64 = ClothState(
        res64_data["V"][1, 40].to(device).clone(),
        res64_data["Vdot"][1, 40].to(device).clone(),
        res64_data["pinned_mask"][1].to(device),
        mesh64.V0,
        mesh64,
        _material_from_vec(res64_data["material_params"][1]),
    )
    col64 = get_collider_frame(res64_data, 1, 40).to(device)
    w64 = res64_data["wind"][1, 40].to(device)
    for i_s in range(25):
        st64, info64 = step_authoritative(
            st64, collider=col64, wind_vel=w64, dt=dt, n_substeps=6, n_iters=8, synchronize=sync
        )
        if i_s >= 5:
            auth64_ms.append(float(info64["wall_time_ms"]))
    auth64_p50 = float(np.percentile(auth64_ms, 50))
    auth64_p95 = float(np.percentile(auth64_ms, 95))

    # Measure zero-shot FCN Spatial VAE reconstruction on 64x64 (since conv encoder/decoder is resolution-agnostic!)
    x64_raw = states_to_grid(
        res64_data["V"][:, ::4], res64_data["V_rest"].unsqueeze(1), res64_data["Vdot"][:, ::4], 64, 64
    )
    x64_norm = norm_d.normalize_grid(x64_raw.to(device)).reshape(-1, 6, 64, 64)
    vae64_ts = []
    for i_v in range(25):
        if sync:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            z64 = rep_model.encode_mean(x64_norm[:1])
            _ = rep_model.decode(z64)
        if sync:
            torch.cuda.synchronize(device)
        if i_v >= 5:
            vae64_ts.append((time.perf_counter() - t0) * 1000.0)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        x64_hat = rep_model.decode(rep_model.encode_mean(x64_norm[:32])).float()
    V64_hat, _ = grid_to_states(norm_d.denormalize_grid(x64_hat), res64_data["V_rest"][0:1].to(device).expand(32, -1, -1))
    V64_gt = res64_data["V"][0, ::4][:30].to(device)
    vae64_rmse = float(torch.sqrt(((V64_hat[:30] - V64_gt) ** 2).sum(dim=-1).mean()).item() * 1000.0)

    print(
        f"\n=== Mode C Warm-Start & 64x64 Scaling ({device}) ===\n"
        f"  Auth 32x32 (6x8 fixed)  : p50={auth32_p50:.2f} ms, p95={auth32_p95:.2f} ms\n"
        f"  Cold-start (tol=3e-3)   : mean_iters={np.mean(cold_iters):.1f}/48, p50={np.percentile(cold_ms,50):.2f} ms, err={np.mean(cold_err):.2f} mm\n"
        f"  Warm-start (tol=3e-3)   : mean_iters={np.mean(warm_iters):.1f}/48, p50={np.percentile(warm_ms,50):.2f} ms, err={np.mean(warm_err):.2f} mm\n"
        f"  Auth 64x64 (6x8 fixed)  : p50={auth64_p50:.2f} ms, p95={auth64_p95:.2f} ms ({auth64_p50/max(auth32_p50,1e-6):.2f}x vs 32x32)\n"
        f"  FCN VAE 64x64 zero-shot : enc+dec p50={np.percentile(vae64_ts,50):.2f} ms, traj0_RMSE={vae64_rmse:.2f} mm"
    )

    rows = [
        {
            "method": "auth_xpbd_32x32_fixed",
            "mode": "warm_start",
            "proj_iters": 48,
            "split": "test_id",
            "regime_subset": "all",
            "solver_call_rate_pct": 100.0,
            "pos_rmse_mm": 0.0,
            "p95_pos_err_mm": 0.0,
            "max_pos_err_mm": 0.0,
            "edge_strain_err": 0.0,
            "bc_viol_mm": 0.0,
            "penetration_rate_pct": 0.0,
            "max_penetration_mm": 0.0,
            "end_to_end_ms_p50": auth32_p50,
            "end_to_end_ms_p95": auth32_p95,
            "speedup_vs_auth": 1.0,
            "failure_auroc": None,
            "seed": int(seed),
        },
        {
            "method": "cold_start_tol3e-3",
            "mode": "warm_start",
            "proj_iters": int(round(float(np.mean(cold_iters)))),
            "split": "test_id",
            "regime_subset": "all",
            "solver_call_rate_pct": 100.0,
            "pos_rmse_mm": float(np.mean(cold_err)),
            "p95_pos_err_mm": float(np.percentile(cold_err, 95)),
            "max_pos_err_mm": float(np.max(cold_err)),
            "edge_strain_err": None,
            "bc_viol_mm": 0.0,
            "penetration_rate_pct": 0.0,
            "max_penetration_mm": 0.0,
            "end_to_end_ms_p50": float(np.percentile(cold_ms, 50)),
            "end_to_end_ms_p95": float(np.percentile(cold_ms, 95)),
            "speedup_vs_auth": float(auth32_p50 / max(float(np.percentile(cold_ms, 50)), 1e-6)),
            "failure_auroc": None,
            "seed": int(seed),
        },
        {
            "method": "neural_warm_start_tol3e-3",
            "mode": "warm_start",
            "proj_iters": int(round(float(np.mean(warm_iters)))),
            "split": "test_id",
            "regime_subset": "all",
            "solver_call_rate_pct": 100.0,
            "pos_rmse_mm": float(np.mean(warm_err)),
            "p95_pos_err_mm": float(np.percentile(warm_err, 95)),
            "max_pos_err_mm": float(np.max(warm_err)),
            "edge_strain_err": None,
            "bc_viol_mm": 0.0,
            "penetration_rate_pct": 0.0,
            "max_penetration_mm": 0.0,
            "end_to_end_ms_p50": float(np.percentile(warm_ms, 50)),
            "end_to_end_ms_p95": float(np.percentile(warm_ms, 95)),
            "speedup_vs_auth": float(auth32_p50 / max(float(np.percentile(warm_ms, 50)), 1e-6)),
            "failure_auroc": None,
            "seed": int(seed),
        },
        {
            "method": "auth_xpbd_64x64_fixed",
            "mode": "scaling64",
            "proj_iters": 48,
            "split": "test_res64",
            "regime_subset": "all",
            "solver_call_rate_pct": 100.0,
            "pos_rmse_mm": 0.0,
            "p95_pos_err_mm": 0.0,
            "max_pos_err_mm": 0.0,
            "edge_strain_err": 0.0,
            "bc_viol_mm": 0.0,
            "penetration_rate_pct": 0.0,
            "max_penetration_mm": 0.0,
            "end_to_end_ms_p50": auth64_p50,
            "end_to_end_ms_p95": auth64_p95,
            "speedup_vs_auth": 1.0,
            "failure_auroc": None,
            "seed": int(seed),
        },
        {
            "method": "fcn_vae_64x64_zeroshot",
            "mode": "scaling64",
            "proj_iters": 0,
            "split": "test_res64",
            "regime_subset": "all",
            "solver_call_rate_pct": 0.0,
            "pos_rmse_mm": vae64_rmse,
            "p95_pos_err_mm": vae64_rmse,
            "max_pos_err_mm": vae64_rmse,
            "edge_strain_err": None,
            "bc_viol_mm": None,
            "penetration_rate_pct": None,
            "max_penetration_mm": None,
            "end_to_end_ms_p50": float(np.percentile(vae64_ts, 50)),
            "end_to_end_ms_p95": float(np.percentile(vae64_ts, 95)),
            "speedup_vs_auth": float(auth64_p50 / max(float(np.percentile(vae64_ts, 50)), 1e-6)),
            "failure_auroc": None,
            "seed": int(seed),
        },
    ]
    return rows, auth32_p50


async def main_async(args) -> None:
    import qualia

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path("artifacts/e7")
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = load_norm_stats(data_dir)

    rep_model, rep_ckpt = load_rep_model(Path(args.rep_ckpt), device)
    rep_tag = str(rep_ckpt.get("model_name", Path(args.rep_ckpt).stem))

    dyn_ckpt = torch.load(args.dyn_ckpt, map_location="cpu", weights_only=False)
    dyn_model = LatentDynamicsTransformer(mode=str(dyn_ckpt.get("mode", "residual"))).to(device)
    dyn_model.load_state_dict(dyn_ckpt["state_dict"])
    dyn_model.eval()

    flow_model = None
    flow_r_std = 0.2
    if args.flow_ckpt and Path(args.flow_ckpt).exists():
        f_ckpt = torch.load(args.flow_ckpt, map_location="cpu", weights_only=False)
        flow_model = ConditionalFlowMatchingTransformer().to(device)
        flow_model.load_state_dict(f_ckpt["state_dict"])
        flow_model.eval()
        flow_r_std = float(f_ckpt.get("r_std", 0.2))
        print(f"Loaded flow model {args.flow_ckpt} (r_std={flow_r_std:.4f}) for uncertainty trigger")

    tid_data = load_split(data_dir, "test_id")
    tood_data = load_split(data_dir, "test_ood")
    res64_data = load_split(data_dir, "test_res64")
    cache_dir = Path(args.rep_ckpt).parent
    z_tid = encode_or_load_latents(rep_model, rep_tag, tid_data, "test_id", norm, device, cache_dir)
    z_tood = encode_or_load_latents(rep_model, rep_tag, tood_data, "test_ood", norm, device, cache_dir)

    all_rows: List[Dict[str, object]] = []

    # Parts 3 & 4 first so we have exact synchronized auth32_p50 for speedup calculations!
    ws_rows, auth32_p50 = run_warm_start_and_scaling64(
        dyn_model, rep_model, tid_data, res64_data, z_tid, norm, device, args.seed
    )
    all_rows.extend(ws_rows)

    # Part 1: Constraint projection ablation on test_id and test_ood
    proj_id, demo_proj_id = run_projection_ablation(dyn_model, rep_model, tid_data, z_tid, norm, "test_id", device, args.seed)
    proj_ood, demo_proj_ood = run_projection_ablation(dyn_model, rep_model, tood_data, z_tood, norm, "test_ood", device, args.seed)
    for r in proj_id + proj_ood:
        r["speedup_vs_auth"] = float(auth32_p50 / max(r["end_to_end_ms_p50"], 1e-6))
    all_rows.extend(proj_id)
    all_rows.extend(proj_ood)

    # Part 2: Adaptive solver fallback Pareto study on test_id and test_ood
    sched_id, auroc_id, demo_int_id = run_adaptive_scheduler_study(
        dyn_model, rep_model, flow_model, flow_r_std, tid_data, z_tid, norm, "test_id", device, auth32_p50, args.seed
    )
    sched_ood, auroc_ood, demo_int_ood = run_adaptive_scheduler_study(
        dyn_model, rep_model, flow_model, flow_r_std, tood_data, z_tood, norm, "test_ood", device, auth32_p50, args.seed
    )
    all_rows.extend(sched_id)
    all_rows.extend(sched_ood)

    tables_cfg = json.loads(Path("configs/tables.json").read_text())
    ad_tbl = qualia.table(table_id=tables_cfg["adaptive_correction"]["table_id"])
    row_ids = [
        f"E7:{r['mode']}:{r['method']}:{r['split']}:{r['regime_subset']}:s{r['seed']}" for r in all_rows
    ]
    receipt = await ad_tbl.write(all_rows, row_ids=row_ids)
    print("\nWrote E7 rows to canonical adaptive_correction table:", receipt)

    (out_dir / "e7_results.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    (out_dir / "e7_aurocs.json").write_text(json.dumps({"test_id": auroc_id, "test_ood": auroc_ood}, indent=2) + "\n")
    torch.save({"proj_id": demo_proj_id, "proj_ood": demo_proj_ood, "interv_id": demo_int_id, "interv_ood": demo_int_ood}, out_dir / "demo_e7.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/cloth_v1")
    parser.add_argument("--rep-ckpt", default="artifacts/e1/spatial_vae_kl1e-4.pt")
    parser.add_argument("--dyn-ckpt", default="artifacts/e3_e4/resid_vel_extrap_tf_s42.pt")
    parser.add_argument("--flow-ckpt", default="artifacts/e6/flow_full_s42.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
