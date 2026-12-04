"""E2: Classical numerical baselines (persistence, velocity+gravity extrapolation, coarse XPBD 1x2 & 2x4).

Evaluates recursive causal rollouts at horizons H in {1, 2, 4, 8, 16, 32} on test_id and test_ood,
reporting metrics separately for all / contact / non_contact regimes and writing to the canonical
Qualia dynamics table (configs/tables.json -> dynamics).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from warpphysics.data.dataset import get_collider_frame, load_split
from warpphysics.metrics import compute_frame_metrics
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


HORIZONS = (1, 2, 4, 8, 16, 32)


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


def _mesh_for_traj(data: Dict[str, object], k: int, device: torch.device) -> object:
    H, W = int(data["H"]), int(data["W"])
    mesh = build_cloth_mesh(H=H, W=W, orientation=str(data["orientation"][k]), device=device)
    mesh.V0 = data["V_rest"][k].to(device=device, dtype=torch.float32)
    return mesh


def evaluate_baselines_on_split(
    data_dir: Path,
    split: str,
    device: torch.device,
    anchor_starts: Tuple[int, ...] = (10, 40, 75, 110, 140),
) -> List[Dict[str, object]]:
    data = load_split(data_dir, split)
    dt = float(data["dt"])
    K, T = data["V"].shape[0], data["V"].shape[1]
    max_h = max(HORIZONS)
    starts = [s for s in anchor_starts if s + max_h < T]

    methods = [
        ("persistence", None),
        ("vel_gravity_extrap", None),
        ("coarse_xpbd_1x2", (1, 2)),
        ("coarse_xpbd_2x4", (2, 4)),
    ]

    # Store per-(method, horizon, regime_subset) accumulators
    bucket_keys = ["all", "contact", "non_contact"]
    accum: Dict[tuple, Dict[str, List[float]]] = {}
    timings: Dict[str, List[float]] = {m: [] for m, _ in methods}

    for m_name, _ in methods:
        for h in HORIZONS:
            for reg in bucket_keys:
                accum[(m_name, h, reg)] = {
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

    sync = device.type == "cuda"

    for k in tqdm(range(K), desc=f"E2 {split}"):
        mesh = _mesh_for_traj(data, k, device)
        mat = _material_from_vec(data["material_params"][k])
        pinned = data["pinned_mask"][k].to(device)
        V_rest = data["V_rest"][k].to(device)
        wind_traj = data["wind"][k].to(device)
        gy_val = float(data["ground_y"][k].item())
        ground_y = None if math.isnan(gy_val) else gy_val
        col_arr = data["collider"][k]
        col_traj = ColliderTrajectory(
            collider_type=int(data["collider_type"][k].item()),
            centers=col_arr[:, 0:3].to(device),
            velocities=col_arr[:, 3:6].to(device),
            radius=float(col_arr[0, 6].item()),
            axis=col_arr[0, 7:10].to(device),
            half_length=float(col_arr[0, 10].item()),
            friction=float(col_arr[0, 11].item()),
            ground_y=ground_y,
            dt=dt,
        )

        for t0 in starts:
            V_init = data["V"][k, t0].to(device)
            Vd_init = data["Vdot"][k, t0].to(device)

            for m_name, xpbd_cfg in methods:
                V_cur = V_init.clone()
                Vd_cur = Vd_init.clone()
                st_cur = ClothState(V_cur, Vd_cur, pinned, V_rest, mesh, mat)

                for h in range(1, max_h + 1):
                    t_idx = t0 + h
                    if sync:
                        torch.cuda.synchronize(device)
                    ts = time.perf_counter()

                    if m_name == "persistence":
                        pass
                    elif m_name == "vel_gravity_extrap":
                        V_cur, Vd_cur = predict_vel_gravity(
                            V_cur, Vd_cur, pinned, dt=dt, pinned_pos=V_rest
                        )
                    else:
                        n_sub, n_it = xpbd_cfg
                        st_cur, _ = predict_coarse_xpbd(
                            st_cur,
                            collider=col_traj,
                            wind_vel=wind_traj[t_idx - 1],
                            dt=dt,
                            n_substeps=n_sub,
                            n_iters=n_it,
                            t_start=(t_idx - 1) * dt,
                            synchronize=False,
                        )
                        V_cur, Vd_cur = st_cur.V, st_cur.Vdot

                    if sync:
                        torch.cuda.synchronize(device)
                    timings[m_name].append((time.perf_counter() - ts) * 1000.0)

                    if h in HORIZONS:
                        V_gt = data["V"][k, t_idx].to(device)
                        Vd_gt = data["Vdot"][k, t_idx].to(device)
                        col_f = get_collider_frame(data, k, t_idx).to(device)
                        met = compute_frame_metrics(
                            V_cur, V_gt, mesh, Vd_cur, Vd_gt, pinned_mask=pinned, collider=col_f
                        )
                        res_val = float(compute_constraint_residual(V_cur, mesh, col_f, mat.contact_offset).item())
                        # Window has contact if ANY frame from t0+1..t_idx has GT contact
                        is_contact = bool(data["has_contact_frame"][k, t0 + 1 : t_idx + 1].any().item())
                        targets = ["all", "contact" if is_contact else "non_contact"]
                        for reg in targets:
                            b = accum[(m_name, h, reg)]
                            b["pos_rmse_sq"].append(met["pos_rmse_mm"] ** 2)
                            b["p95"].append(met["p95_pos_err_mm"])
                            b["max_err"].append(met["max_pos_err_mm"])
                            b["vel_rmse_sq"].append(met["vel_rmse_mms"] ** 2)
                            b["strain"].append(met["edge_strain_err"])
                            b["normal"].append(met["normal_err_deg"])
                            b["bc"].append(met["bc_viol_mm"])
                            b["pen_rate"].append(met["penetration_rate_pct"])
                            b["max_pen"].append(met["max_penetration_mm"])
                            b["res"].append(res_val)

    rows: List[Dict[str, object]] = []
    for m_name, _ in methods:
        lat_p50 = float(np.percentile(timings[m_name], 50))
        lat_p95 = float(np.percentile(timings[m_name], 95))
        for h in HORIZONS:
            for reg in bucket_keys:
                b = accum[(m_name, h, reg)]
                if not b["pos_rmse_sq"]:
                    continue
                rows.append(
                    {
                        "method": m_name,
                        "experiment": "E2",
                        "split": split,
                        "regime_subset": reg,
                        "horizon": int(h),
                        "params": 0,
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
                        "peak_vram_mb": 0.0,
                        "gpu_hours": 0.0,
                        "seed": 0,
                    }
                )
    return rows


async def main_async(args) -> None:
    import qualia

    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    all_rows = []
    for sp in args.splits:
        sp_rows = evaluate_baselines_on_split(data_dir, sp, device)
        all_rows.extend(sp_rows)
        print(f"\n=== E2 Summary ({sp}, h=1, 4, 16, 32) ===")
        for r in sp_rows:
            if r["horizon"] in (1, 4, 16, 32) and r["regime_subset"] in ("all", "contact", "non_contact"):
                print(
                    f"  {r['method']:18s} h={r['horizon']:2d} [{r['regime_subset']:11s}]: "
                    f"RMSE={r['pos_rmse_mm']:6.2f} mm, p95={r['p95_pos_err_mm']:6.2f} mm, "
                    f"strain={r['edge_strain_err']:.4f}, max_pen={r['max_penetration_mm']:5.2f} mm, "
                    f"lat_p50={r['latency_ms_p50']:.2f} ms"
                )

    tables_cfg = json.loads(Path("configs/tables.json").read_text())
    dyn_tbl = qualia.table(table_id=tables_cfg["dynamics"]["table_id"])
    row_ids = [
        f"E2:{r['method']}:{r['split']}:{r['regime_subset']}:h{r['horizon']}:{args.device}"
        for r in all_rows
    ]
    receipt = await dyn_tbl.write(all_rows, row_ids=row_ids)
    Path("artifacts/e2").mkdir(parents=True, exist_ok=True)
    Path("artifacts/e2/e2_results.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    print("\nWrote E2 rows to canonical dynamics table:", receipt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/cloth_v1")
    parser.add_argument("--splits", nargs="+", default=["test_id", "test_ood"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
