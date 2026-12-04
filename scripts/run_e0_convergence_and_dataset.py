"""E0: Numerical convergence validation and procedural cloth dataset generator (data/cloth_v1).

Supports two modes:
  --mode convergence : Benchmarks (substeps, iters) against ultra-converged FP64 (16, 16) reference
                       on representative smooth non-contact and moving-sphere contact 32x32 trajectories,
                       plus profiles generation throughput and storage.
  --mode generate    : Generates the reproducible, trajectory-disjoint 32x32 corpus (A/B/C/D) plus
                       64x64 scaling subset, saves norm_stats.json & manifest.json, and records
                       E0 validation metrics in Qualia.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from warpphysics.data.dataset import NormalizationStats
from warpphysics.metrics import compute_frame_metrics
from warpphysics.physics.cloth_solver import (
    ClothState,
    MaterialParams,
    step_authoritative,
)
from warpphysics.physics.colliders import (
    COLLIDER_CYLINDER,
    COLLIDER_NONE,
    COLLIDER_PLANE,
    COLLIDER_SPHERE,
    ColliderFrame,
    ColliderTrajectory,
)
from warpphysics.physics.mesh import build_cloth_mesh


DT = 1.0 / 60.0


def _build_pinned_mask(H: int, W: int, pattern: str) -> torch.Tensor:
    mask = torch.zeros((H, W), dtype=torch.bool)
    if pattern == "top_corners":
        mask[0, 0] = True
        mask[0, W - 1] = True
    elif pattern == "top_edge":
        mask[0, :] = True
    elif pattern == "top_three":
        mask[0, 0] = True
        mask[0, W // 2] = True
        mask[0, W - 1] = True
    elif pattern == "one_corner":
        mask[0, 0] = True
    elif pattern == "diagonal_corners":
        mask[0, 0] = True
        mask[H - 1, W - 1] = True
    elif pattern == "four_corners":
        mask[0, 0] = True
        mask[0, W - 1] = True
        mask[H - 1, 0] = True
        mask[H - 1, W - 1] = True
    elif pattern == "center_pin":
        mask[H // 2, W // 2] = True
    elif pattern == "unpinned":
        pass
    else:
        raise ValueError(f"Unknown pin pattern: {pattern}")
    return mask.reshape(-1)


def _sample_scenario(
    seed: int,
    regime: str,
    H: int = 32,
    W: int = 32,
    T: int = 120,
    ood_kind: Optional[str] = None,
) -> Dict[str, object]:
    """Deterministically sample a physically diverse cloth trajectory configuration."""
    rng = np.random.default_rng(seed)

    # Material parameters (ID vs OOD)
    if ood_kind == "ood_material":
        # Outside training range: either ultra-stiff or ultra-stretchy, and extreme damping
        if rng.random() < 0.5:
            stretch_c = 10.0 ** rng.uniform(-5.2, -4.6)
            bend_c = 10.0 ** rng.uniform(-2.6, -2.1)
            damping = float(rng.uniform(0.05, 0.25))
        else:
            stretch_c = 10.0 ** rng.uniform(-3.1, -2.6)
            bend_c = 10.0 ** rng.uniform(-0.7, -0.3)
            damping = float(rng.uniform(2.2, 3.5))
    else:
        stretch_c = 10.0 ** rng.uniform(-4.4, -3.4)
        bend_c = 10.0 ** rng.uniform(-1.9, -0.9)
        damping = float(rng.uniform(0.35, 1.6))

    shear_c = stretch_c * float(rng.uniform(1.8, 3.2))
    area_density = float(rng.uniform(0.18, 0.36))
    drag_coeff = float(rng.uniform(0.06, 0.14))
    lift_coeff = drag_coeff * 0.25
    material = MaterialParams(
        stretch_compliance=float(stretch_c),
        shear_compliance=float(shear_c),
        bend_compliance=float(bend_c),
        damping=damping,
        area_density=area_density,
        drag_coeff=drag_coeff,
        lift_coeff=lift_coeff,
        contact_offset=0.004,
    )

    times = np.arange(T, dtype=np.float32) * DT

    # Wind profile (smooth gusts or OOD abrupt reversals)
    wind = np.zeros((T, 3), dtype=np.float32)
    if ood_kind == "ood_wind":
        amp = rng.uniform(5.0, 8.0)
        freq = rng.uniform(1.2, 2.2)
        dir_ang = rng.uniform(0, 2 * math.pi)
        # Step reversal mid-trajectory
        t_flip = rng.uniform(0.5, 1.3)
        sign = np.where(times < t_flip, 1.0, -1.0)
        envelope = sign * (0.6 + 0.4 * np.sin(2 * math.pi * freq * times))
        wind[:, 0] = amp * math.cos(dir_ang) * envelope
        wind[:, 2] = amp * math.sin(dir_ang) * envelope
        wind[:, 1] = rng.uniform(-1.0, 1.5) * np.sin(2 * math.pi * 0.8 * times)
    elif regime in ("smooth_no_contact", "moving_sphere") or rng.random() < 0.65:
        amp = rng.uniform(0.8, 3.8)
        freq = rng.uniform(0.3, 1.0)
        phase = rng.uniform(0, 2 * math.pi)
        dir_ang = rng.uniform(0, 2 * math.pi)
        gust = 0.55 + 0.45 * np.sin(2 * math.pi * freq * times + phase)
        wind[:, 0] = amp * math.cos(dir_ang) * gust
        wind[:, 2] = amp * math.sin(dir_ang) * gust

    # Orientation, pins, initial velocity, collider
    ground_y: Optional[float] = 0.0
    collider_type = COLLIDER_NONE
    centers = np.zeros((T, 3), dtype=np.float32)
    velocities = np.zeros((T, 3), dtype=np.float32)
    radius = 0.0
    axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    half_length = 0.0
    friction = float(rng.uniform(0.2, 0.55))

    if regime == "smooth_no_contact":
        orientation = "vertical" if rng.random() < 0.75 else "horizontal"
        center = (0.0, 1.45 if orientation == "vertical" else 1.25, 0.0)
        euler = (
            float(rng.uniform(-0.18, 0.18)),
            float(rng.uniform(-0.25, 0.25)),
            float(rng.uniform(-0.18, 0.18)),
        )
        if ood_kind == "ood_boundary":
            pin_pat = str(rng.choice(["one_corner", "diagonal_corners", "center_pin"]))
        else:
            pin_pat = str(rng.choice(["top_corners", "top_edge", "top_three"]))
        ground_y = None
        collider_type = COLLIDER_NONE
    elif regime == "static_sphere":
        orientation = "horizontal"
        center = (float(rng.uniform(-0.12, 0.12)), float(rng.uniform(0.82, 0.98)), float(rng.uniform(-0.12, 0.12)))
        euler = (
            float(rng.uniform(-0.12, 0.12)),
            float(rng.uniform(-0.35, 0.35)),
            float(rng.uniform(-0.12, 0.12)),
        )
        if ood_kind == "ood_boundary":
            pin_pat = str(rng.choice(["diagonal_corners", "one_corner", "four_corners"]))
        else:
            pin_pat = str(rng.choice(["unpinned", "unpinned", "top_corners"]))
        if ood_kind == "ood_collider" and rng.random() < 0.5:
            collider_type = COLLIDER_CYLINDER
            radius = float(rng.uniform(0.18, 0.26))
            ang = rng.uniform(0, math.pi)
            axis = np.array([math.cos(ang), 0.0, math.sin(ang)], dtype=np.float32)
            half_length = 0.85
            c0 = np.array([rng.uniform(-0.08, 0.08), rng.uniform(0.42, 0.55), rng.uniform(-0.08, 0.08)], dtype=np.float32)
            centers[:] = c0
        else:
            collider_type = COLLIDER_SPHERE
            radius = float(rng.uniform(0.24, 0.32) if ood_kind == "ood_collider" else rng.uniform(0.15, 0.23))
            c0 = np.array([rng.uniform(-0.10, 0.10), rng.uniform(0.42, 0.56), rng.uniform(-0.10, 0.10)], dtype=np.float32)
            centers[:] = c0
        ground_y = 0.0
    elif regime == "moving_sphere":
        use_vertical = rng.random() < 0.55
        orientation = "vertical" if use_vertical else "horizontal"
        if use_vertical:
            center = (0.0, 1.35, 0.0)
            euler = (float(rng.uniform(-0.10, 0.10)), float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.08, 0.08)))
            if ood_kind == "ood_boundary":
                pin_pat = str(rng.choice(["one_corner", "center_pin"]))
            else:
                pin_pat = str(rng.choice(["top_corners", "top_edge", "top_three"]))
            collider_type = COLLIDER_SPHERE
            radius = float(rng.uniform(0.22, 0.29) if ood_kind == "ood_collider" else rng.uniform(0.14, 0.21))
            # Sphere sweeps horizontally through the hanging cloth along Z and oscillates in X
            speed_scale = 1.65 if ood_kind == "ood_collider" else 1.0
            z_start = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.32, 0.45))
            vz_base = -np.sign(z_start) * float(rng.uniform(0.45, 0.85)) * speed_scale
            y_c = float(rng.uniform(0.65, 1.05))
            x_amp = float(rng.uniform(0.08, 0.22)) * speed_scale
            x_freq = float(rng.uniform(0.6, 1.3))
            cx = x_amp * np.sin(2 * math.pi * x_freq * times)
            vx = x_amp * 2 * math.pi * x_freq * np.cos(2 * math.pi * x_freq * times)
            # Smooth turnaround so sphere can re-contact cloth
            cz = z_start + vz_base * times * np.exp(-0.25 * times) + 0.18 * np.sin(2 * math.pi * 0.55 * times)
            vz = np.gradient(cz, DT)
            cy = np.full_like(times, y_c) + 0.06 * np.sin(2 * math.pi * 0.7 * times)
            vy = np.gradient(cy, DT)
            centers = np.stack([cx, cy, cz], axis=-1).astype(np.float32)
            velocities = np.stack([vx, vy, vz], axis=-1).astype(np.float32)
            ground_y = 0.0
        else:
            center = (0.0, float(rng.uniform(0.86, 1.02)), 0.0)
            euler = (float(rng.uniform(-0.10, 0.10)), float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.10, 0.10)))
            if ood_kind == "ood_boundary":
                pin_pat = str(rng.choice(["diagonal_corners", "one_corner"]))
            else:
                pin_pat = str(rng.choice(["unpinned", "top_corners"]))
            collider_type = COLLIDER_SPHERE
            radius = float(rng.uniform(0.22, 0.29) if ood_kind == "ood_collider" else rng.uniform(0.15, 0.22))
            speed_scale = 1.65 if ood_kind == "ood_collider" else 1.0
            amp_x = float(rng.uniform(0.15, 0.28)) * speed_scale
            amp_y = float(rng.uniform(0.05, 0.14)) * speed_scale
            freq = float(rng.uniform(0.5, 1.1))
            phase = float(rng.uniform(0, 2 * math.pi))
            cx = amp_x * np.sin(2 * math.pi * freq * times + phase)
            cy = 0.48 + amp_y * np.sin(2 * math.pi * 0.85 * freq * times)
            cz = 0.12 * np.cos(2 * math.pi * 0.65 * freq * times + phase)
            centers = np.stack([cx, cy, cz], axis=-1).astype(np.float32)
            velocities = np.stack(
                [np.gradient(cx, DT), np.gradient(cy, DT), np.gradient(cz, DT)], axis=-1
            ).astype(np.float32)
            ground_y = 0.0
    else:
        raise ValueError(f"Unknown regime: {regime}")

    mesh = build_cloth_mesh(H=H, W=W, width=1.0, height=1.0, orientation=orientation, center=center, euler_rad=euler)
    pinned_mask = _build_pinned_mask(H, W, pin_pat)

    # Small smooth initial velocity perturbation (zero on pinned vertices)
    Vdot0 = torch.zeros_like(mesh.V0)
    if regime == "smooth_no_contact":
        v_kick = torch.tensor(
            [rng.uniform(-0.6, 0.6), rng.uniform(-0.2, 0.2), rng.uniform(-0.8, 0.8)], dtype=torch.float32
        )
        Vdot0 = v_kick.unsqueeze(0).expand_as(mesh.V0).clone()
        Vdot0[pinned_mask] = 0.0

    col_traj = ColliderTrajectory(
        collider_type=collider_type,
        centers=torch.from_numpy(centers),
        velocities=torch.from_numpy(velocities),
        radius=radius,
        axis=torch.from_numpy(axis),
        half_length=half_length,
        friction=friction,
        ground_y=ground_y,
        dt=DT,
    )

    return {
        "seed": seed,
        "regime": regime,
        "ood_kind": ood_kind or "id",
        "pin_pattern": pin_pat,
        "orientation": orientation,
        "mesh": mesh,
        "pinned_mask": pinned_mask,
        "Vdot0": Vdot0,
        "material": material,
        "wind": torch.from_numpy(wind),
        "collider_traj": col_traj,
        "T": T,
    }


def _simulate_single(args: Tuple[int, str, int, int, int, Optional[str], int, int]) -> Dict[str, object]:
    """Worker function for parallel CPU simulation of a single trajectory."""
    torch.set_num_threads(1)
    seed, regime, H, W, T, ood_kind, n_substeps, n_iters = args
    cfg = _sample_scenario(seed=seed, regime=regime, H=H, W=W, T=T, ood_kind=ood_kind)
    mesh = cfg["mesh"]
    pinned_mask = cfg["pinned_mask"]
    material: MaterialParams = cfg["material"]
    wind: torch.Tensor = cfg["wind"]
    col_traj: ColliderTrajectory = cfg["collider_traj"]

    state = ClothState(
        V=mesh.V0.clone(),
        Vdot=cfg["Vdot0"].clone(),
        pinned_mask=pinned_mask,
        pinned_pos=mesh.V0.clone(),
        mesh=mesh,
        material=material,
    )

    N = mesh.num_vertices
    V_hist = torch.empty((T, N, 3), dtype=torch.float32)
    Vd_hist = torch.empty((T, N, 3), dtype=torch.float32)
    contact_hist = torch.zeros((T, N), dtype=torch.bool)
    sdf_hist = torch.empty((T, N), dtype=torch.float32)
    res_hist = torch.empty((T,), dtype=torch.float32)
    energy_hist = torch.empty((T, 4), dtype=torch.float32)  # [kinetic, potential, elastic, total]

    # Record initial frame t=0
    V_hist[0] = state.V
    Vd_hist[0] = state.Vdot
    col0 = col_traj.at_time(0.0)
    from warpphysics.physics.colliders import evaluate_collider_sdf
    from warpphysics.physics.cloth_solver import compute_constraint_residual, compute_energies

    sdf0, _, _ = evaluate_collider_sdf(state.V, col0)
    sdf_hist[0] = sdf0
    contact_hist[0] = (sdf0 < material.contact_offset + 1e-3) & (~pinned_mask)
    res_hist[0] = compute_constraint_residual(state.V, mesh, col0, material.contact_offset)
    e0 = compute_energies(state.V, state.Vdot, mesh, material)
    energy_hist[0] = torch.tensor(
        [e0["kinetic"], e0["potential"], e0["elastic_stretch"] + e0["elastic_shear"] + e0["elastic_bend"], e0["total"]]
    )

    t0_wall = time.perf_counter()
    for t in range(1, T):
        state, info = step_authoritative(
            state=state,
            collider=col_traj,
            wind_vel=wind[t - 1],
            dt=DT,
            n_substeps=n_substeps,
            n_iters=n_iters,
            t_start=(t - 1) * DT,
        )
        V_hist[t] = state.V
        Vd_hist[t] = state.Vdot
        contact_hist[t] = info["contact_mask"]
        sdf_hist[t] = info["sdf_vals"]
        res_hist[t] = info["constraint_residual"]
        en = info["energies"]
        energy_hist[t] = torch.tensor(
            [en["kinetic"], en["potential"], en["elastic_stretch"] + en["elastic_shear"] + en["elastic_bend"], en["total"]]
        )
    wall_s = time.perf_counter() - t0_wall

    # Ground-truth accelerations via central/forward finite difference
    Acc_hist = torch.zeros_like(Vd_hist)
    Acc_hist[:-1] = (Vd_hist[1:] - Vd_hist[:-1]) / DT
    Acc_hist[-1] = Acc_hist[-2]

    return {
        "seed": seed,
        "regime": regime,
        "ood_kind": cfg["ood_kind"],
        "pin_pattern": cfg["pin_pattern"],
        "orientation": cfg["orientation"],
        "V_rest": mesh.V0.clone(),
        "V": V_hist,
        "Vdot": Vd_hist,
        "Acc": Acc_hist,
        "pinned_mask": pinned_mask,
        "material_params": material.to_vector(),
        "wind": wind,
        "collider_type": col_traj.collider_type,
        "collider": col_traj.to_array(),
        "ground_y": float("nan") if col_traj.ground_y is None else float(col_traj.ground_y),
        "contact_mask": contact_hist,
        "has_contact_frame": contact_hist.any(dim=-1),
        "sdf": sdf_hist,
        "constraint_residual": res_hist,
        "energies": energy_hist,
        "wall_s": wall_s,
    }


def _pack_split(records: List[Dict[str, object]], H: int, W: int) -> Dict[str, object]:
    return {
        "H": H,
        "W": W,
        "dt": DT,
        "V_rest": torch.stack([r["V_rest"] for r in records], dim=0),
        "V": torch.stack([r["V"] for r in records], dim=0),
        "Vdot": torch.stack([r["Vdot"] for r in records], dim=0),
        "Acc": torch.stack([r["Acc"] for r in records], dim=0),
        "pinned_mask": torch.stack([r["pinned_mask"] for r in records], dim=0),
        "material_params": torch.stack([r["material_params"] for r in records], dim=0),
        "wind": torch.stack([r["wind"] for r in records], dim=0),
        "collider_type": torch.tensor([r["collider_type"] for r in records], dtype=torch.long),
        "collider": torch.stack([r["collider"] for r in records], dim=0),
        "ground_y": torch.tensor([r["ground_y"] for r in records], dtype=torch.float32),
        "contact_mask": torch.stack([r["contact_mask"] for r in records], dim=0),
        "has_contact_frame": torch.stack([r["has_contact_frame"] for r in records], dim=0),
        "sdf": torch.stack([r["sdf"] for r in records], dim=0),
        "constraint_residual": torch.stack([r["constraint_residual"] for r in records], dim=0),
        "energies": torch.stack([r["energies"] for r in records], dim=0),
        "seeds": torch.tensor([r["seed"] for r in records], dtype=torch.long),
        "regime": [r["regime"] for r in records],
        "ood_kind": [r["ood_kind"] for r in records],
        "pin_pattern": [r["pin_pattern"] for r in records],
        "orientation": [r["orientation"] for r in records],
    }


async def run_convergence_study() -> None:
    import qualia

    print("=== E0 Numerical Convergence Study (32x32 cloth vs FP64 (16 substeps, 16 iters) reference) ===")
    T_conv = 90  # 1.5 seconds
    cases = [
        ("smooth_no_contact", 1001),
        ("static_sphere", 2001),
        ("moving_sphere", 3001),
    ]
    configs = [
        (1, 2),
        (2, 4),
        (4, 6),
        (6, 8),
        (8, 10),
    ]

    # Run FP64 ultra-converged reference for each case
    refs = {}
    cfgs = {}
    for regime, seed in cases:
        cfg = _sample_scenario(seed=seed, regime=regime, H=32, W=32, T=T_conv)
        cfgs[regime] = cfg
        mesh64 = cfg["mesh"].to("cpu", dtype=torch.float64)
        state = ClothState(
            V=mesh64.V0.clone(),
            Vdot=cfg["Vdot0"].to(torch.float64).clone(),
            pinned_mask=cfg["pinned_mask"],
            pinned_pos=mesh64.V0.clone(),
            mesh=mesh64,
            material=cfg["material"],
        )
        V_ref = torch.empty((T_conv, mesh64.num_vertices, 3), dtype=torch.float64)
        Vd_ref = torch.empty((T_conv, mesh64.num_vertices, 3), dtype=torch.float64)
        V_ref[0] = state.V
        Vd_ref[0] = state.Vdot
        for t in range(1, T_conv):
            state, _ = step_authoritative(
                state=state,
                collider=cfg["collider_traj"],
                wind_vel=cfg["wind"][t - 1].to(torch.float64),
                dt=DT,
                n_substeps=16,
                n_iters=16,
                t_start=(t - 1) * DT,
            )
            V_ref[t] = state.V
            Vd_ref[t] = state.Vdot
        refs[regime] = (V_ref.to(torch.float32), Vd_ref.to(torch.float32))
        print(f"Computed FP64 (16x16) reference for {regime} (seed={seed})")

    rows = []
    for n_sub, n_it in configs:
        for regime, seed in cases:
            cfg = cfgs[regime]
            mesh = cfg["mesh"]
            state = ClothState(
                V=mesh.V0.clone(),
                Vdot=cfg["Vdot0"].clone(),
                pinned_mask=cfg["pinned_mask"],
                pinned_pos=mesh.V0.clone(),
                mesh=mesh,
                material=cfg["material"],
            )
            V_pred = torch.empty((T_conv, mesh.num_vertices, 3), dtype=torch.float32)
            Vd_pred = torch.empty((T_conv, mesh.num_vertices, 3), dtype=torch.float32)
            V_pred[0] = state.V
            Vd_pred[0] = state.Vdot
            frame_ms = []
            max_pen_mm = 0.0
            for t in range(1, T_conv):
                state, info = step_authoritative(
                    state=state,
                    collider=cfg["collider_traj"],
                    wind_vel=cfg["wind"][t - 1],
                    dt=DT,
                    n_substeps=n_sub,
                    n_iters=n_it,
                    t_start=(t - 1) * DT,
                )
                V_pred[t] = state.V
                Vd_pred[t] = state.Vdot
                frame_ms.append(float(info["wall_time_ms"]))
                pen_mm = float(torch.relu(-info["sdf_vals"]).max().item() * 1000.0)
                max_pen_mm = max(max_pen_mm, pen_mm)

            V_ref, Vd_ref = refs[regime]
            m = compute_frame_metrics(
                V_pred[1:], V_ref[1:], mesh, Vd_pred[1:], Vd_ref[1:], pinned_mask=cfg["pinned_mask"]
            )
            ms_p50 = float(np.percentile(frame_ms, 50))
            ms_p95 = float(np.percentile(frame_ms, 95))
            row = {
                "substeps": int(n_sub),
                "iters": int(n_it),
                "regime": regime,
                "pos_rmse_mm": float(m["pos_rmse_mm"]),
                "p95_pos_err_mm": float(m["p95_pos_err_mm"]),
                "max_pos_err_mm": float(m["max_pos_err_mm"]),
                "edge_strain_err": float(m["edge_strain_err"]),
                "max_penetration_mm": float(max_pen_mm),
                "cpu_ms_p50": ms_p50,
                "cpu_ms_p95": ms_p95,
            }
            rows.append(row)
            print(
                f"  ({n_sub:2d}x{n_it:2d}) {regime:18s}: RMSE={m['pos_rmse_mm']:6.2f} mm, "
                f"p95={m['p95_pos_err_mm']:6.2f} mm, strain={m['edge_strain_err']:.5f}, "
                f"max_pen={max_pen_mm:.3f} mm, cpu_p50={ms_p50:.2f} ms/frame"
            )

    tbl = qualia.table("warpphysics-e0-convergence", title="E0 XPBD solver convergence study vs FP64 16x16 reference")
    row_ids = [f"s{r['substeps']}_i{r['iters']}_{r['regime']}" for r in rows]
    receipt = await tbl.write(rows, row_ids=row_ids)
    Path("docs").mkdir(parents=True, exist_ok=True)
    Path("docs/e0-convergence.json").write_text(
        json.dumps({"table_id": receipt.get("table_id", tbl.table_id), "rows": rows}, indent=2) + "\n"
    )
    print("Recorded E0 convergence table:", receipt)


async def generate_dataset(n_substeps: int, n_iters: int, T_32: int, T_64: int, workers: int) -> None:
    import qualia

    out_dir = Path("data/cloth_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strictly disjoint seed ranges per split (guaranteed zero leakage!)
    # Base corpus: 256 trajectories split ~70/15/15 -> 180 train / 38 val / 38 test_id
    # Balanced across A (smooth_no_contact), B (static_sphere), C (moving_sphere)
    def _make_id_specs(base_seed: int, counts: Dict[str, int]) -> List[Tuple]:
        specs = []
        s = base_seed
        for reg, cnt in counts.items():
            for _ in range(cnt):
                specs.append((s, reg, 32, 32, T_32, None, n_substeps, n_iters))
                s += 1
        return specs

    train_specs = _make_id_specs(10000, {"smooth_no_contact": 56, "static_sphere": 62, "moving_sphere": 62})
    val_specs = _make_id_specs(20000, {"smooth_no_contact": 12, "static_sphere": 13, "moving_sphere": 13})
    test_id_specs = _make_id_specs(30000, {"smooth_no_contact": 12, "static_sphere": 13, "moving_sphere": 13})

    # Subset D: 48 OOD trajectories (12 per OOD shift, covering smooth + static + moving)
    ood_specs = []
    s = 40000
    for ood_kind in ["ood_material", "ood_wind", "ood_collider", "ood_boundary"]:
        for reg in ["smooth_no_contact", "static_sphere", "moving_sphere"]:
            for _ in range(4):
                ood_specs.append((s, reg, 32, 32, T_32, ood_kind, n_substeps, n_iters))
                s += 1

    # Resolution-scaling subset: 12 trajectories at 64x64
    res64_specs = []
    s = 50000
    for reg in ["smooth_no_contact", "static_sphere", "moving_sphere"]:
        for _ in range(4):
            res64_specs.append((s, reg, 64, 64, T_64, None, n_substeps, n_iters))
            s += 1

    all_splits = [
        ("train", train_specs, 32, 32),
        ("val", val_specs, 32, 32),
        ("test_id", test_id_specs, 32, 32),
        ("test_ood", ood_specs, 32, 32),
        ("test_res64", res64_specs, 64, 64),
    ]

    summary_rows = []
    t_total_start = time.perf_counter()

    for split_name, specs, H, W in all_splits:
        t_sp = time.perf_counter()
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                records = list(
                    tqdm(
                        ex.map(_simulate_single, specs),
                        total=len(specs),
                        desc=f"Sim {split_name} ({H}x{W})",
                    )
                )
        else:
            records = [
                _simulate_single(sp) for sp in tqdm(specs, desc=f"Sim {split_name} ({H}x{W})")
            ]

        packed = _pack_split(records, H=H, W=W)
        save_path = out_dir / f"{split_name}.pt"
        torch.save(packed, save_path)
        size_mb = save_path.stat().st_size / (1024 * 1024)
        elapsed_s = time.perf_counter() - t_sp

        # Diagnostics
        has_nan = bool(torch.isnan(packed["V"]).any().item() or torch.isnan(packed["Vdot"]).any().item())
        pen_mm = torch.relu(-packed["sdf"]) * 1000.0
        max_pen_mm = float(pen_mm.max().item())
        contact_frame_pct = float(packed["has_contact_frame"].to(torch.float32).mean().item() * 100.0)
        mean_res = float(packed["constraint_residual"].mean().item())
        max_pin_drift_mm = 0.0
        for i_r in range(len(records)):
            pm = packed["pinned_mask"][i_r]
            if pm.any():
                d_pin = torch.linalg.norm(
                    packed["V"][i_r, :, pm, :] - packed["V_rest"][i_r, pm, :].unsqueeze(0), dim=-1
                )
                max_pin_drift_mm = max(max_pin_drift_mm, float(d_pin.max().item() * 1000.0))

        n_frames = int(packed["V"].shape[0] * packed["V"].shape[1])
        summary_rows.append(
            {
                "split": split_name,
                "resolution": int(H),
                "trajectories": int(len(records)),
                "frames_per_traj": int(packed["V"].shape[1]),
                "total_frames": n_frames,
                "contact_frame_pct": contact_frame_pct,
                "max_penetration_mm": max_pen_mm,
                "max_pin_drift_mm": max_pin_drift_mm,
                "mean_constraint_residual": mean_res,
                "size_mb": float(size_mb),
                "gen_seconds": float(elapsed_s),
                "has_nan": has_nan,
            }
        )
        print(
            f"[{split_name}] K={len(records)}, T={packed['V'].shape[1]}, "
            f"contact_frames={contact_frame_pct:.1f}%, max_pen={max_pen_mm:.3f} mm, "
            f"pin_drift={max_pin_drift_mm:.5f} mm, size={size_mb:.1f} MB, time={elapsed_s:.1f}s"
        )

        # Compute training-set normalization statistics strictly on train split
        if split_name == "train":
            disp = packed["V"] - packed["V_rest"].unsqueeze(1)  # (K, T, N, 3)
            vel = packed["Vdot"]
            mat = packed["material_params"]
            wind_t = packed["wind"]
            stats = NormalizationStats(
                disp_mean=disp.mean(dim=(0, 1, 2)),
                disp_std=disp.std(dim=(0, 1, 2)).clamp(min=1e-5),
                vel_mean=vel.mean(dim=(0, 1, 2)),
                vel_std=vel.std(dim=(0, 1, 2)).clamp(min=1e-5),
                mat_mean=mat.mean(dim=0),
                mat_std=mat.std(dim=0).clamp(min=1e-5),
                wind_std=float(wind_t.std().clamp(min=0.5).item()),
            )
            (out_dir / "norm_stats.json").write_text(json.dumps(stats.to_dict(), indent=2) + "\n")
            print("Saved training-set norm_stats.json")

    total_wall = time.perf_counter() - t_total_start
    manifest = {
        "dataset": "WarpPhysics Procedural Cloth Corpus v1",
        "license": "Apache-2.0 (100% procedurally generated; zero restricted external data)",
        "solver": {
            "engine": "WarpPhysics Graph-Colored Gauss-Seidel XPBD (PyTorch)",
            "newton_probe_note": "Newton 1.8.0 + Warp 1.20.0 verified Apache-2.0; default SolverVBD exhibited per-body contact buffer overflow (511>256) and 145.9 mm sphere penetration at 127.8 ms/frame CPU, motivating validated XPBD reference engine with exact pure-state resumption.",
            "dt": DT,
            "fps": 60,
            "n_substeps": n_substeps,
            "n_iters": n_iters,
            "gravity": [0.0, -9.81, 0.0],
        },
        "splits": summary_rows,
        "total_generation_seconds": total_wall,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    tbl = qualia.table("warpphysics-e0-dataset", title="E0 procedural cloth dataset split validation and profiling")
    receipt = await tbl.write(summary_rows, row_ids=[r["split"] for r in summary_rows])
    print("Recorded E0 dataset validation table:", receipt)
    print(f"Total dataset generation wall time: {total_wall:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["convergence", "generate"], required=True)
    parser.add_argument("--substeps", type=int, default=6)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--T32", type=int, default=180, help="Frames per 32x32 trajectory (180 = 3.0s at 60Hz)")
    parser.add_argument("--T64", type=int, default=120, help="Frames per 64x64 trajectory (120 = 2.0s at 60Hz)")
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    args = parser.parse_args()

    if args.mode == "convergence":
        asyncio.run(run_convergence_study())
    else:
        asyncio.run(generate_dataset(args.substeps, args.iters, args.T32, args.T64, args.workers))


if __name__ == "__main__":
    main()
