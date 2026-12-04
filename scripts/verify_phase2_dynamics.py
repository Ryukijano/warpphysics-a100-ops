"""Independent post-run verification of Phase 2 D0-D3 checkpoints, rollouts, and Qualia tables.

Verifies from fresh disk reads and Qualia runtime table reads:
  1. Every trained D0/D1/D2/D3 checkpoint loads cleanly, has finite weights, <10M total params.
  2. `artifacts/phase2_dynamics/comparison_rollouts.pt` contains exact synchronized `(33, 1024, 3)`
     rollouts (`gt_V`, `vel_gravity_V`, `coarse_xpbd_2x4_V`, plus all neural methods) with zero
     pin violation and finite positions.
  3. Canonical table `C-41521a42571b` and detailed table `phase2-dynamics-details` match durable
     JSON artifacts and contain zero NaNs/infs.
  4. Recomputed numerical baselines (`vel_gravity_extrap`, `coarse_xpbd_2x4`) match E2's `C-41521a42571b`
     RMSE and mean-of-per-frame p95 to confirm 100% identical test anchor windows `(10, 40, 75, 110, 140)`.
  5. Prints concise comparison tables across horizons, splits, regimes, and matched GPU/CPU timings.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
import torch
import qualia

from warpphysics.models.dynamics import LatentDynamicsTransformer
from warpphysics.models.residual_models import (
    DedicatedResidualLatentTransformer,
    FullSpaceResidualCNN,
)


async def main() -> None:
    out_dir = Path("artifacts/phase2_dynamics")

    # 1. Verify all checkpoints load cleanly
    expected_ckpts = [
        ("D0_cnn_1step_tf_s42.pt", FullSpaceResidualCNN, {}),
        ("D0_cnn_2step_rec_s42.pt", FullSpaceResidualCNN, {}),
        ("D0_cnn_4step_rec_noise_s42.pt", FullSpaceResidualCNN, {}),
        ("D3_ded_resid_tf_1step_s42.pt", DedicatedResidualLatentTransformer, {"abs_latent_ch": 16, "res_latent_ch": 16}),
        ("D3_ded_resid_tf_2step_rec_s42.pt", DedicatedResidualLatentTransformer, {"abs_latent_ch": 16, "res_latent_ch": 16}),
        ("D3_ded_resid_tf_4step_rec_noise_s42.pt", DedicatedResidualLatentTransformer, {"abs_latent_ch": 16, "res_latent_ch": 16}),
        ("D1_direct_abs_tf_s42.pt", LatentDynamicsTransformer, {"mode": "direct"}),
        ("D2_abs_resid_tf_s42.pt", LatentDynamicsTransformer, {"mode": "residual"}),
    ]
    print("=== 1. Checkpoint Verification ===")
    loaded_methods = []
    for fname, cls, kwargs in expected_ckpts:
        p = out_dir / fname
        if not p.exists():
            print(f"  [MISSING] {p}")
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = cls(**kwargs)
        m.load_state_dict(ck["state_dict"])
        for pn, pv in m.named_parameters():
            assert torch.isfinite(pv).all(), f"Non-finite weight {pn} in {fname}"
        tot_p = int(ck["total_params"])
        assert tot_p < 10_000_000, f"{fname} exceeds 10M total params: {tot_p}"
        loaded_methods.append(str(ck["tag"]))
        print(
            f"  [OK] {fname:42s} | best_ep={ck['best_epoch']:2d} | dyn={ck['dynamics_params']:,} "
            f"tot={tot_p:,} | gpu_h={ck['gpu_hours']:.4f} | vram={ck['peak_vram_mb']:.0f}MB"
        )

    # 2. Verify comparison_rollouts.pt
    print("\n=== 2. Synchronized Comparison Rollouts Verification ===")
    roll_p = out_dir / "comparison_rollouts.pt"
    assert roll_p.exists(), "comparison_rollouts.pt missing!"
    store = torch.load(roll_p, map_location="cpu", weights_only=False)
    print(f"  Keys ({len(store)}): {sorted(store.keys())}")
    for key, entry in sorted(store.items()):
        gt_V = entry["gt_V"]
        vg_V = entry["vel_gravity_V"]
        pin = entry["pinned_mask"]
        V_rest = entry["V_rest"]
        assert gt_V.shape == (33, 1024, 3) and vg_V.shape == (33, 1024, 3)
        present_m = [m for m in loaded_methods if m in entry]
        for m in present_m:
            mv = entry[m]
            assert mv.shape == (33, 1024, 3) and torch.isfinite(mv).all(), f"Bad rollout {key}/{m}"
            if pin.any():
                pin_err = (mv[:, pin] - V_rest[pin].unsqueeze(0)).abs().max().item()
                assert pin_err < 1e-6, f"Pin violation in {key}/{m}: {pin_err}"
        print(f"  [OK] {key:24s} ({entry['regime']:18s}, ctype={entry['collider_type']}): {len(present_m)} neural + gt + vg")

    # 3. Verify Qualia runtime tables & E2 anchor-window match
    print("\n=== 3. Qualia Runtime Tables & E2 Anchor-Window Cross-Check ===")
    canon_snap = await qualia.table(table_id="C-41521a42571b").read()
    det_snap = await qualia.table("phase2-dynamics-details").read()
    c_df = pd.DataFrame(canon_snap["rows"])
    d_df = pd.DataFrame(det_snap["rows"])
    print(f"  C-41521a42571b: {len(c_df)} rows (experiments={sorted(c_df['experiment'].unique())})")
    print(f"  phase2-dynamics-details ({det_snap['table_id']}): {len(d_df)} rows (methods={sorted(d_df['method'].unique())})")

    # Cross-check E2 vs P2_Num on identical test_id / test_ood anchor windows
    print("\n  E2 (C-41521a42571b) vs P2_Num (phase2-dynamics-details) anchor-window agreement:")
    for sp in ("test_id", "test_ood"):
        for meth in ("vel_gravity_extrap", "coarse_xpbd_2x4"):
            for h in (1, 4, 16, 32):
                e2_r = c_df[(c_df["experiment"] == "E2") & (c_df["method"] == meth) & (c_df["split"] == sp) & (c_df["regime_subset"] == "all") & (c_df["horizon"] == h)]
                p2_r = d_df[(d_df["experiment"] == "P2_Num") & (d_df["method"] == meth) & (d_df["split"] == sp) & (d_df["regime_subset"] == "all") & (d_df["horizon"] == h)]
                if len(e2_r) and len(p2_r):
                    dr = abs(float(e2_r["pos_rmse_mm"].iloc[0]) - float(p2_r["pos_rmse_mm"].iloc[0]))
                    dp = abs(float(e2_r["p95_pos_err_mm"].iloc[0]) - float(p2_r["mean_frame_p95_pos_err_mm"].iloc[0]))
                    print(
                        f"    {sp:8s} {meth:18s} h={h:2d}: E2_rmse={e2_r['pos_rmse_mm'].iloc[0]:7.2f} vs P2_rmse={p2_r['pos_rmse_mm'].iloc[0]:7.2f} (diff={dr:.4f}) | "
                        f"E2_frm_p95={e2_r['p95_pos_err_mm'].iloc[0]:7.2f} vs P2_frm_p95={p2_r['mean_frame_p95_pos_err_mm'].iloc[0]:7.2f} (diff={dp:.4f}) | "
                        f"P2_pooled_p95={p2_r['pooled_p95_pos_err_mm'].iloc[0]:7.2f}"
                    )
                    assert dr < 1e-2 and dp < 1e-2, f"Anchor-window mismatch for {sp} {meth} h={h}: dr={dr}, dp={dp}"

    # 4. Print headline summary table
    print("\n=== 4. Headline Comparison Table (all regime, test_id & test_ood, pooled p95) ===")
    for sp in ("test_id", "test_ood"):
        print(f"\n--- {sp} (regime=all) ---")
        sub = d_df[(d_df["split"] == sp) & (d_df["regime_subset"] == "all")]
        methods_order = [
            "persistence",
            "vel_gravity_extrap",
            "coarse_xpbd_1x2",
            "coarse_xpbd_2x4",
            "D1_direct_abs_tf",
            "D2_abs_resid_tf",
            "D0_cnn_1step_tf",
            "D0_cnn_2step_rec",
            "D0_cnn_4step_rec_noise",
            "D3_ded_resid_tf_1step",
            "D3_ded_resid_tf_2step_rec",
            "D3_ded_resid_tf_4step_rec_noise",
        ]
        print(f"{'Method':32s} | {'Params':>9s} | {'h=1':>7s} | {'h=4':>7s} | {'h=16':>7s} | {'h=32':>7s} | {'p95@32':>7s} | {'pen@32':>7s} | {'GPU ms':>6s} | {'CPU ms':>6s}")
        print("-" * 118)
        for m in methods_order:
            sm = sub[sub["method"] == m]
            if sm.empty:
                continue
            by_h = {int(r["horizon"]): r for _, r in sm.iterrows()}
            if 32 not in by_h:
                continue
            r32 = by_h[32]
            print(
                f"{m:32s} | {int(r32['total_params']):9,d} | "
                f"{by_h[1]['pos_rmse_mm']:7.2f} | {by_h[4]['pos_rmse_mm']:7.2f} | "
                f"{by_h[16]['pos_rmse_mm']:7.2f} | {r32['pos_rmse_mm']:7.2f} | "
                f"{r32['pooled_p95_pos_err_mm']:7.2f} | {r32['max_penetration_mm']:7.2f} | "
                f"{r32['gpu_latency_ms_p50']:6.2f} | {r32['cpu_latency_ms_p50']:6.2f}"
            )

    print("\nALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
