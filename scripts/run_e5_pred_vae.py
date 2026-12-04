"""E5 (H2): Prediction-Aware Spatial VAE vs Reconstruction-Only Spatial VAE.

Implements Section 5.3 of sources/warpphysics_execution_spec.md:
- Exact same [6, 32, 32] -> [16, 8, 8] SpatialClothVAE capacity + lightweight FiLM temporal head
  g(mu_t, controls) -> mu_{t+1}
- Auxiliary temporal objective: L_pred = MSE(g(mu_t, controls), stopgrad(mu_{t+1}))
- Tests temporal weights lambda_pred in {0.1, 1.0} relative to normalized reconstruction loss
- Evaluates reconstruction metrics into canonical table configs/tables.json -> representations
- Caches frozen posterior means for each lambda_pred so the exact strongest E4 dynamics model
  can be evaluated apples-to-apples on the same splits & hyperparameters!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from warpphysics.data.dataset import (
    NormalizationStats,
    load_norm_stats,
    load_split,
    states_to_grid,
)
from warpphysics.models.vae import (
    PredictionAwareSpatialVAE,
    build_control_vector,
    compute_active_units,
    count_parameters,
)
from scripts.run_e1_representations import (
    _preload_split_grids,
    cache_posterior_means,
    evaluate_reconstructions,
)


class ClothPairDataset(Dataset):
    """Consecutive (t, t+1) frame pairs + causal 1-step controls for PredictionAwareSpatialVAE."""

    def __init__(self, data: Dict[str, object], norm: NormalizationStats) -> None:
        H, W = int(data["H"]), int(data["W"])
        x_raw = states_to_grid(data["V"], data["V_rest"].unsqueeze(1), data["Vdot"], H, W)
        self.x_norm = norm.normalize_grid(x_raw)  # (K, T, 6, H, W)
        self.mat = norm.normalize_material(data["material_params"])  # (K, 6)
        self.wind = data["wind"] / norm.wind_std  # (K, T, 3)
        self.collider = data["collider"]  # (K, T, 12)
        self.ctype = data["collider_type"]  # (K,)
        K, T = self.x_norm.shape[0], self.x_norm.shape[1]
        self.index = [(k, t) for k in range(K) for t in range(T - 1)]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        k, t = self.index[idx]
        return {
            "x_t": self.x_norm[k, t],
            "x_next": self.x_norm[k, t + 1],
            "material": self.mat[k],
            "wind_t": self.wind[k, t],
            "wind_next": self.wind[k, t + 1],
            "collider_t": self.collider[k, t],
            "collider_next": self.collider[k, t + 1],
            "collider_type": self.ctype[k],
        }


def train_pred_vae(
    lambda_pred: float,
    kl_weight: float,
    train_ds: ClothPairDataset,
    val_ds: ClothPairDataset,
    eval_splits: Dict[str, Tuple[torch.Tensor, Dict[str, object]]],
    norm: NormalizationStats,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
) -> Tuple[PredictionAwareSpatialVAE, Path, List[Dict[str, object]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model_name = f"pred_vae_lam{lambda_pred:g}"
    model = PredictionAwareSpatialVAE().to(device)
    n_params = count_parameters(model)
    print(f"\n=== Training {model_name} (lambda_pred={lambda_pred}, kl_w={kl_weight}, params={n_params:,}) ===")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    warmup_epochs = max(1, min(6, epochs // 5))

    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in tqdm(range(1, epochs + 1), desc=f"Train {model_name}"):
        model.train()
        beta = kl_weight * min(1.0, float(ep) / float(warmup_epochs))
        lam_eff = lambda_pred * min(1.0, float(ep) / float(warmup_epochs))
        tr_rec, tr_pred, tr_kl, n_b = 0.0, 0.0, 0.0, 0

        for batch in train_loader:
            x_t = batch["x_t"].to(device, non_blocking=True)
            x_next = batch["x_next"].to(device, non_blocking=True)
            ctrl = build_control_vector(
                batch["material"].to(device, non_blocking=True),
                batch["wind_t"].to(device, non_blocking=True),
                batch["wind_next"].to(device, non_blocking=True),
                batch["collider_t"].to(device, non_blocking=True),
                batch["collider_next"].to(device, non_blocking=True),
                batch["collider_type"].to(device, non_blocking=True),
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_t)
                with torch.no_grad():
                    mu_next_target = model.encode_mean(x_next)
                mu_next_pred = model.predict_next_mu(out["mu"], ctrl)

            x_hat = out["x_hat"].float()
            x_t32 = x_t.float()
            rec_loss = F.mse_loss(x_hat[:, :3], x_t32[:, :3]) + 0.5 * F.mse_loss(x_hat[:, 3:], x_t32[:, 3:])
            pred_loss = F.mse_loss(mu_next_pred.float(), mu_next_target.detach().float())
            kl_mean = out["kl_mean"]
            loss = rec_loss + beta * kl_mean + lam_eff * pred_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_rec += float(rec_loss.item())
            tr_pred += float(pred_loss.item())
            tr_kl += float(kl_mean.item())
            n_b += 1

        sched.step()

        model.eval()
        va_rec, va_pred, n_vb = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                x_t = batch["x_t"].to(device)
                x_next = batch["x_next"].to(device)
                ctrl = build_control_vector(
                    batch["material"].to(device),
                    batch["wind_t"].to(device),
                    batch["wind_next"].to(device),
                    batch["collider_t"].to(device),
                    batch["collider_next"].to(device),
                    batch["collider_type"].to(device),
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(x_t, deterministic=True)
                    mu_next_t = model.encode_mean(x_next)
                    mu_next_p = model.predict_next_mu(out["mu"], ctrl)
                x_hat = out["x_hat"].float()
                x_t32 = x_t.float()
                r_l = F.mse_loss(x_hat[:, :3], x_t32[:, :3]) + 0.5 * F.mse_loss(x_hat[:, 3:], x_t32[:, 3:])
                p_l = F.mse_loss(mu_next_p.float(), mu_next_t.float())
                va_rec += float(r_l.item())
                va_pred += float(p_l.item())
                n_vb += 1

        score = (va_rec / max(1, n_vb)) + 0.1 * (va_pred / max(1, n_vb))
        if score < best_val:
            best_val = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, epochs) or ep % 10 == 0:
            print(
                f"  ep {ep:3d}/{epochs}: tr_rec={tr_rec/n_b:.5f}, tr_pred={tr_pred/n_b:.5f}, "
                f"va_rec={va_rec/n_vb:.5f}, va_pred={va_pred/n_vb:.5f}"
            )

    train_s = time.perf_counter() - t0
    gpu_hours = float(train_s / 3600.0 if device.type == "cuda" else 0.0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0)

    model.load_state_dict(best_state)
    model.eval()
    ckpt_path = out_dir / f"{model_name}.pt"
    torch.save(
        {
            "model_name": model_name,
            "family": "R4_PredVAE",
            "is_vae": True,
            "is_pred_vae": True,
            "lambda_pred": lambda_pred,
            "kl_weight": kl_weight,
            "seed": seed,
            "params": n_params,
            "state_dict": best_state,
            "train_seconds": train_s,
        },
        ckpt_path,
    )

    # Latency profiling (encode + decode)
    sample_x = next(iter(eval_splits.values()))[0][:1].to(device)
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

    rows = []
    for sp_name, (x_sp, sp_data) in eval_splits.items():
        preds, mus, kls = [], [], []
        with torch.no_grad():
            for i0 in range(0, x_sp.shape[0], 128):
                xb = x_sp[i0 : i0 + 128].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(xb, deterministic=True)
                preds.append(out["x_hat"].float().cpu())
                mus.append(out["mu"].float().cpu())
                kls.append(float(out["kl_mean"].item()))
        x_hat_all = torch.cat(preds, dim=0)
        mu_all = torch.cat(mus, dim=0)
        act_s, act_c = compute_active_units(mu_all)
        kl_val = float(np.mean(kls))

        res = evaluate_reconstructions(x_hat_all, sp_data, norm, device=device)
        for reg, m in res.items():
            rows.append(
                {
                    "model_name": model_name,
                    "family": "R4_PredVAE",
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
                    "active_units": int(act_s),
                    "encode_ms_p50": enc_p50,
                    "decode_ms_p50": dec_p50,
                    "peak_vram_mb": peak_vram_mb,
                    "gpu_hours": gpu_hours,
                    "seed": int(seed),
                    "notes": f"lambda_pred={lambda_pred}; kl_w={kl_weight}; active_ch={act_c}/16",
                }
            )
        r_a = res["all"]
        r_c = res.get("contact", r_a)
        r_nc = res.get("non_contact", r_a)
        print(
            f"  {model_name:16s} [{sp_name:8s}] all={r_a['pos_rmse_mm']:5.2f}mm (p95={r_a['p95_pos_err_mm']:5.2f}) | "
            f"contact={r_c['pos_rmse_mm']:5.2f}mm | non_c={r_nc['pos_rmse_mm']:5.2f}mm | KL={kl_val:.3f} | active={act_s}/1024"
        )
    return model, ckpt_path, rows


async def main_async(args) -> None:
    import qualia

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path("artifacts/e5")
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = load_norm_stats(data_dir)

    train_data = load_split(data_dir, "train")
    val_data = load_split(data_dir, "val")
    train_ds = ClothPairDataset(train_data, norm)
    val_ds = ClothPairDataset(val_data, norm)

    x_val, _ = _preload_split_grids(data_dir, "val", norm)
    x_tid, tid_data = _preload_split_grids(data_dir, "test_id", norm)
    x_tood, tood_data = _preload_split_grids(data_dir, "test_ood", norm)
    eval_splits = {
        "val": (x_val, val_data),
        "test_id": (x_tid, tid_data),
        "test_ood": (x_tood, tood_data),
    }

    all_rows = []
    for lam in args.lambdas:
        model, ckpt_path, rows = train_pred_vae(
            lambda_pred=lam,
            kl_weight=args.kl_weight,
            train_ds=train_ds,
            val_ds=val_ds,
            eval_splits=eval_splits,
            norm=norm,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            out_dir=out_dir,
        )
        all_rows.extend(rows)
        cache_posterior_means(model, f"pred_vae_lam{lam:g}", data_dir, norm, device, out_dir)

    tables_cfg = json.loads(Path("configs/tables.json").read_text())
    rep_tbl = qualia.table(table_id=tables_cfg["representations"]["table_id"])
    row_ids = [
        f"E5:{r['model_name']}:{r['split']}:{r['regime_subset']}:s{r['seed']}" for r in all_rows
    ]
    receipt = await rep_tbl.write(all_rows, row_ids=row_ids)
    print("Wrote E5 PredVAE rows to canonical representations table:", receipt)
    (out_dir / "e5_vae_results.json").write_text(json.dumps(all_rows, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/cloth_v1")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.1, 1.0])
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
