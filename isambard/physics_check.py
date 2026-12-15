"""HANDOFF item 4: solver-based physics check on model rollouts (evaluation only).

Design: isambard/DESIGN_2026-12-15_physics_check.md (approved as written, 2026-12-15).

For one training run (all three stages, selected and last-epoch weights) this script measures:

  M1 (primary): the one-frame defect between the model and the authoritative XPBD solver.
     The solver is restarted from the state a transition starts at and advanced one frame with the
     dataset's settings (dt 1/60, 6 substeps, 8 iterations); the defect is the RMS over unpinned
     vertices of (solver next state - model next state), in mm (positions) and mm/s (velocities).
       on-policy        the model's state at h-1 comes from its own 32-step rollout (h=1: the true state)
       teacher-forced   the model takes one step from the true history ending at t0+h-1
       floor            the solver restarted from the true state, compared with the stored next state
  M2 (secondary): the implicit-Euler residual |grad E(x_{t+1})| / m per vertex (m/s^2), mean over
     unpinned vertices that are not in contact, for the same transitions.

Gates (from the design; computed here, never tuned):
  M1 is used only if the median floor over test_id transitions is below 10% of 0.8501960039138794 mm.
  M2 is kept only if its median on true transitions is below one tenth of its median on the
  vel+gravity one-step transitions from the same true states.

Checkpoints and run folders are only read. Output goes to <out-root>/<run>/physics_check.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import multiprocessing as mp
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import run_phase2_dynamics_big2 as big2  # noqa: E402
from warpphysics.data.dataset import NormalizationStats, load_norm_stats, load_split  # noqa: E402
from warpphysics.models.residual_models import (  # noqa: E402
    DedicatedResidualLatentTransformer,
    FullSpaceResidualCNN,
)
from warpphysics.physics.cloth_solver import (  # noqa: E402
    ClothState,
    MaterialParams,
    compute_wind_forces,
    predict_vel_gravity,
    step_authoritative,
)
from warpphysics.physics.colliders import ColliderTrajectory, evaluate_collider_sdf  # noqa: E402
from warpphysics.physics.mesh import ClothMesh, build_cloth_mesh  # noqa: E402
from warpphysics.data.dataset import get_collider_frame  # noqa: E402

DT_EXPECTED = 1.0 / 60.0
N_SUBSTEPS = 6  # data/cloth_v1/manifest.json solver.n_substeps (cloth_v2 copies its test splits)
N_ITERS = 8  # data/cloth_v1/manifest.json solver.n_iters
GRAVITY = (0.0, -9.81, 0.0)
MAX_H = max(big2.EVAL_HORIZONS)  # 32
SPLITS = ("test_id", "test_ood")
FLOOR_GATE_REF_MM = 0.8501960039138794  # D0 1-step, test_id h=1 3-seed mean (RESULTS_2026-12-12_gh200_seeds.md)
FLOOR_GATE_FRAC = 0.10
M2_GATE_FRAC = 0.10
# The dataset's own contact flag (scripts/run_e0_convergence_and_dataset.py): sdf < contact_offset + 1 mm.
CONTACT_MARGIN_M = 1e-3
STAGE_TAGS = {
    "D0": ("D0_cnn_1step_tf", "D0_cnn_2step_rec", "D0_cnn_4step_rec_noise"),
    "D3": ("D3_ded_resid_tf_1step", "D3_ded_resid_tf_2step_rec", "D3_ded_resid_tf_4step_rec_noise"),
}
VG = "vel_gravity"


# --------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------


def window_buckets(hc_traj: torch.Tensor, t0: int, t_cur: int) -> List[str]:
    """Regime buckets of window (t0, horizon t_cur - t0): the exact rule of evaluate_neural_on_split."""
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
    return target_regs


def unpinned_rms(a: torch.Tensor, b: torch.Tensor, free: torch.Tensor, scale: float = 1000.0) -> torch.Tensor:
    """RMS over unpinned vertices of |a - b| (times scale). a, b: (B, N, 3); free: (N,) bool. Returns (B,)."""
    d2 = ((a - b) ** 2).sum(dim=-1)[:, free]
    return torch.sqrt(d2.mean(dim=-1)) * scale


def solver_compliances(mat: MaterialParams) -> Dict[str, float]:
    return {"struct": mat.stretch_compliance, "shear": mat.shear_compliance, "bend": mat.bend_compliance}


def ie_energy(
    x: torch.Tensor, x_tilde: torch.Tensor, masses: torch.Tensor, mesh: ClothMesh, mat: MaterialParams, h: float
) -> torch.Tensor:
    """Implicit-Euler incremental potential E(x) per batch element (used by the gradient test).

    E(x) = sum_i m_i |x_i - x~_i|^2 / (2 h^2) + sum_c s_c C_c(x)^2 / (2 alpha_c), over the solver's own
    constraint batches (struct, shear, 2-hop bend) with their stiffness_scale s_c and compliance alpha_c.
    """
    e = (masses.view(1, -1) * ((x - x_tilde) ** 2).sum(dim=-1)).sum(dim=-1) / (2.0 * h * h)
    comp = solver_compliances(mat)
    for b in mesh.color_batches:
        d = torch.linalg.norm(x[:, b.i] - x[:, b.j], dim=-1)
        c = d - b.rest_len.view(1, -1).to(x.dtype)
        e = e + (b.stiffness_scale.view(1, -1).to(x.dtype) * c * c).sum(dim=-1) / (2.0 * comp[b.kind])
    return e


def ie_x_tilde(
    x_t: torch.Tensor, v_t: torch.Tensor, wind: torch.Tensor, masses: torch.Tensor, mesh: ClothMesh,
    mat: MaterialParams, h: float,
) -> torch.Tensor:
    """x~ = x_t + h v_t + h^2 (g + f_wind(x_t, v_t) / m). wind: (B, 3)."""
    f_w = compute_wind_forces(x_t, v_t, mesh.faces, wind, mat.drag_coeff, mat.lift_coeff)
    g = torch.tensor(GRAVITY, dtype=x_t.dtype, device=x_t.device).view(1, 1, 3)
    return x_t + h * v_t + (h * h) * (g + f_w / masses.view(1, -1, 1))


def ie_grad(
    x: torch.Tensor, x_tilde: torch.Tensor, masses: torch.Tensor, mesh: ClothMesh, mat: MaterialParams, h: float
) -> torch.Tensor:
    """Analytic gradient of ie_energy with respect to x. Returns (B, N, 3)."""
    grad = masses.view(1, -1, 1) * (x - x_tilde) / (h * h)
    comp = solver_compliances(mat)
    for b in mesh.color_batches:
        diff = x[:, b.i] - x[:, b.j]
        d = torch.linalg.norm(diff, dim=-1).clamp(min=1e-12)
        c = d - b.rest_len.view(1, -1).to(x.dtype)
        k = b.stiffness_scale.view(1, -1).to(x.dtype) / comp[b.kind]
        f = (k * c / d).unsqueeze(-1) * diff
        grad.index_add_(1, b.i, f)
        grad.index_add_(1, b.j, -f)
    return grad


def m2_residual(
    x_t: torch.Tensor, v_t: torch.Tensor, x_next: torch.Tensor, wind: torch.Tensor, masses: torch.Tensor,
    mesh: ClothMesh, mat: MaterialParams, h: float, free: torch.Tensor, sdf_next: torch.Tensor,
) -> torch.Tensor:
    """Mean over unpinned, non-contact vertices of |grad E(x_next)| / m (m/s^2). Returns (B,), NaN if no vertex."""
    xt = ie_x_tilde(x_t, v_t, wind, masses, mesh, mat, h)
    g = ie_grad(x_next, xt, masses, mesh, mat, h)
    acc = torch.linalg.norm(g, dim=-1) / masses.view(1, -1)
    mask = free.view(1, -1) & (sdf_next >= mat.contact_offset + CONTACT_MARGIN_M)
    cnt = mask.sum(dim=-1)
    s = torch.where(mask, acc, torch.zeros_like(acc)).sum(dim=-1)
    return torch.where(cnt > 0, s / cnt.clamp(min=1).to(s.dtype), torch.full_like(s, float("nan")))


def build_traj_physics(data: Dict[str, Any], k: int) -> Dict[str, Any]:
    """Mesh, material, collider trajectory and masks of trajectory k, as evaluate_numerical_baselines_exact builds them."""
    dt = float(data["dt"])
    H, W = int(data["H"]), int(data["W"])
    mesh = build_cloth_mesh(H=H, W=W, orientation=str(data["orientation"][k]), device="cpu")
    mesh.V0 = data["V_rest"][k].to(dtype=torch.float32)
    mat = big2.material_from_vec(data["material_params"][k])
    gy_val = float(data["ground_y"][k].item())
    col_arr = data["collider"][k]
    col_traj = ColliderTrajectory(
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
    pinned = data["pinned_mask"][k].to(torch.bool)
    return {
        "mesh": mesh,
        "mat": mat,
        "col_traj": col_traj,
        "pinned": pinned,
        "free": ~pinned,
        "V_rest": data["V_rest"][k].to(torch.float32),
        "wind": data["wind"][k].to(torch.float32),
        "masses": mesh.masses(mat.area_density).to(torch.float32),
        "dt": dt,
    }


def solver_step_batch(tp: Dict[str, Any], V: torch.Tensor, Vd: torch.Tensor, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Advance a batch of states (B, N, 3) of one trajectory from frame t to t+1 with the dataset's solver."""
    B = V.shape[0]
    st = ClothState(
        V=V.contiguous(),
        Vdot=Vd.contiguous(),
        pinned_mask=tp["pinned"],
        pinned_pos=tp["V_rest"],
        mesh=tp["mesh"],
        material=tp["mat"],
    )
    wind = tp["wind"][t].view(1, 3).expand(B, 3).contiguous()
    nxt, _ = step_authoritative(
        st,
        collider=tp["col_traj"],
        wind_vel=wind,
        dt=tp["dt"],
        n_substeps=N_SUBSTEPS,
        n_iters=N_ITERS,
        t_start=t * tp["dt"],
    )
    return nxt.V, nxt.Vdot


def windows_of(data: Dict[str, Any]) -> List[Tuple[int, int]]:
    K, T = data["V"].shape[0], data["V"].shape[1]
    starts = [s for s in big2.ANCHOR_STARTS if s + MAX_H < T]
    return [(k, t0) for k in range(K) for t0 in starts]


def stats(vals: Sequence[float]) -> Dict[str, Any]:
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    n_nan = int(len(vals) - a.size)
    if a.size == 0:
        return {"n": 0, "n_nonfinite": n_nan}
    return {
        "n": int(a.size),
        "n_nonfinite": n_nan,
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p90": float(np.quantile(a, 0.90)),
        "max": float(a.max()),
    }


# --------------------------------------------------------------------------------------------------
# Run and checkpoint loading
# --------------------------------------------------------------------------------------------------


def parse_launch(run_dir: Path) -> Dict[str, Any]:
    """Read launch.txt and return the flags the evaluation needs, with big2's argparse defaults."""
    kv = {}
    for line in (run_dir / "launch.txt").read_text().splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            kv[key] = val
    toks = shlex.split(kv["RUN_FLAGS"])
    flags = {
        "--data-dir": "data/cloth_v1",
        "--abs-vae-ckpt": "artifacts/e1/spatial_vae_kl1e-4.pt",
        "--res-vae-ckpt": "artifacts/phase2_reps/resid_vae_8x8x16.pt",
        "--cnn-base-ch": "64",
        "--d-model": "192",
        "--n-layers": "4",
        "--n-heads": "6",
        "--seed": None,
    }
    for i, tok in enumerate(toks):
        if tok in flags and i + 1 < len(toks):
            flags[tok] = toks[i + 1]
    only = kv.get("ONLY", "")
    arch = {"d0": "D0", "d3": "D3"}.get(only)
    if arch is None:
        raise ValueError(f"{run_dir}/launch.txt: ONLY={only!r} is not d0 or d3")
    if flags["--seed"] is None:
        raise ValueError(f"{run_dir}/launch.txt: RUN_FLAGS has no --seed")
    if kv.get("INIT_1STEP"):
        raise ValueError(f"{run_dir}: INIT_1STEP runs are not in the design")
    return {
        "arch": arch,
        "seed": int(flags["--seed"]),
        "data_dir": flags["--data-dir"],
        "abs_vae_ckpt": flags["--abs-vae-ckpt"],
        "res_vae_ckpt": flags["--res-vae-ckpt"],
        "model_config": (
            {"base_ch": int(flags["--cnn-base-ch"])}
            if arch == "D0"
            else {
                "d_model": int(flags["--d-model"]),
                "n_layers": int(flags["--n-layers"]),
                "n_heads": int(flags["--n-heads"]),
                "mlp_ratio": 4,
            }
        ),
        "run_flags": kv["RUN_FLAGS"],
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_model(arch: str, ckpt: Path, cfg: Dict[str, int], res_ch: int, seed: int, tag: str,
               is_final: bool, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    # weights_only=True: a checkpoint file cannot run code on load (PR #8 review). The frozen VAEs and the dataset
    # still go through the training code's own loaders (big2.load_frozen_vae, load_split).
    meta = torch.load(ckpt, map_location="cpu", weights_only=True)
    problems = []
    # Last-epoch *_final_s* files are saved with state_dict, tag, is_final and seed only (big2 line 828):
    # arch, res_ch and model_config are checked where recorded; the strict load below checks every shape.
    if "arch" in meta and meta.get("arch") != arch:
        problems.append(f"arch {meta.get('arch')!r} != {arch!r}")
    if "arch" not in meta and not is_final:
        problems.append("selected checkpoint has no arch")
    if meta.get("tag") != tag:
        problems.append(f"tag {meta.get('tag')!r} != {tag!r}")
    if int(meta.get("seed", -1)) != seed:
        problems.append(f"seed {meta.get('seed')!r} != {seed}")
    if bool(meta.get("is_final", False)) != is_final:
        problems.append(f"is_final {meta.get('is_final')!r} != {is_final}")
    if arch == "D3" and int(meta.get("res_ch", res_ch)) != res_ch:
        problems.append(f"res_ch {meta.get('res_ch')!r} != {res_ch}")
    cfg_ckpt = meta.get("model_config")
    if cfg_ckpt is not None and dict(cfg_ckpt) != cfg:
        problems.append(f"model_config {dict(cfg_ckpt)} != launch flags {cfg}")
    if problems:
        raise ValueError(f"{ckpt}: " + "; ".join(problems))
    if arch == "D0":
        model = FullSpaceResidualCNN(**({} if cfg["base_ch"] == 64 else {"base_ch": cfg["base_ch"]}))
    else:
        t_kw = {k: cfg[k] for k in ("d_model", "n_layers", "n_heads")}
        if (t_kw["d_model"], t_kw["n_layers"], t_kw["n_heads"]) == (192, 4, 6):
            t_kw = {}
        model = DedicatedResidualLatentTransformer(abs_latent_ch=16, res_latent_ch=res_ch, **t_kw)
    model.load_state_dict(meta["state_dict"], strict=True)
    info = {
        "path": str(ckpt),
        "sha256": sha256(ckpt),
        "best_epoch": meta.get("best_epoch"),
        "is_warm_start": meta.get("is_warm_start"),
        "best_val_rollout": meta.get("best_val_rollout"),
        "is_final": bool(meta.get("is_final", False)),
        "model_config_in_ckpt": cfg_ckpt is not None,
        "metadata_keys": sorted(k for k in meta if k != "state_dict"),
    }
    return model.to(device).eval(), info


# --------------------------------------------------------------------------------------------------
# Predictions (GPU)
# --------------------------------------------------------------------------------------------------


def predict_split(
    arch: str, model: torch.nn.Module, abs_vae, res_vae, data: Dict[str, Any], abs_norm: NormalizationStats,
    res_norm: NormalizationStats, device: torch.device, wins: List[Tuple[int, int]], kts: List[Tuple[int, int]],
    chunk: int = 64,
) -> Dict[str, torch.Tensor]:
    """On-policy 32-step rollouts for every window and one-step teacher-forced predictions for every (k, t)."""
    H, W = int(data["H"]), int(data["W"])
    dt = float(data["dt"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    abs_d, res_d = abs_norm.to(device), res_norm.to(device)
    pack = big2.build_gpu_split_pack(data, abs_norm, device)

    def run(pairs: List[Tuple[int, int]], horizon: int) -> Tuple[torch.Tensor, torch.Tensor]:
        outV, outVd = [], []
        for i0 in range(0, len(pairs), chunk):
            sub = pairs[i0 : i0 + chunk]
            ks = torch.tensor([p[0] for p in sub], device=device)
            V_obs = torch.stack([pack["V"][k, t0 - 3 : t0 + 1] for k, t0 in sub], dim=0)
            Vd_obs = torch.stack([pack["Vdot"][k, t0 - 3 : t0 + 1] for k, t0 in sub], dim=0)
            wind_seq = torch.stack([pack["wind"][k, t0 : t0 + horizon + 1] for k, t0 in sub], dim=0)
            col_seq = torch.stack([pack["collider"][k, t0 : t0 + horizon + 1] for k, t0 in sub], dim=0)
            Vp, Vdp = big2.causal_rollout_batch(
                arch_kind=arch, model=model, abs_vae=abs_vae, res_vae=res_vae, V_obs=V_obs, Vd_obs=Vd_obs,
                V_rest=pack["V_rest"][ks], pinned=pack["pinned_mask"][ks], mat_norm=pack["material"][ks],
                wind_seq=wind_seq, col_seq=col_seq, ctype=pack["collider_type"][ks], gy=pack["ground_y"][ks],
                abs_d=abs_d, res_d=res_d, dt=dt, H=H, W=W, horizon=horizon, use_bf16=use_bf16,
            )
            outV.append(Vp.float().cpu())
            outVd.append(Vdp.float().cpu())
        return torch.cat(outV, dim=0), torch.cat(outVd, dim=0)

    op_V, op_Vd = run(wins, MAX_H)  # (n_win, 32, N, 3)
    tf_V, tf_Vd = run(kts, 1)  # (n_kt, 1, N, 3)
    return {"op_V": op_V, "op_Vd": op_Vd, "tf_V": tf_V[:, 0], "tf_Vd": tf_Vd[:, 0]}


def predict_split_vg(data: Dict[str, Any], wins: List[Tuple[int, int]], kts: List[Tuple[int, int]]) -> Dict[str, torch.Tensor]:
    """The vel+gravity reference (predict_vel_gravity), on-policy and one step from the true state."""
    dt = float(data["dt"])
    V, Vd = data["V"].float(), data["Vdot"].float()
    pinned, V_rest = data["pinned_mask"].bool(), data["V_rest"].float()
    opV = torch.empty((len(wins), MAX_H) + tuple(V.shape[2:]))
    opVd = torch.empty_like(opV)
    for i, (k, t0) in enumerate(wins):
        vc, vdc = V[k, t0], Vd[k, t0]
        for h in range(MAX_H):
            vc, vdc = predict_vel_gravity(vc, vdc, pinned[k], dt=dt, pinned_pos=V_rest[k])
            opV[i, h], opVd[i, h] = vc, vdc
    ks = torch.tensor([p[0] for p in kts])
    ts = torch.tensor([p[1] for p in kts])
    tfV, tfVd = predict_vel_gravity(V[ks, ts], Vd[ks, ts], pinned[ks], dt=dt, pinned_pos=V_rest[ks])
    return {"op_V": opV, "op_Vd": opVd, "tf_V": tfV, "tf_Vd": tfVd}


# --------------------------------------------------------------------------------------------------
# Solver stage (CPU, one process per trajectory)
# --------------------------------------------------------------------------------------------------

_G: Dict[str, Any] = {}  # set before the worker pool forks; read-only in workers


def _worker_traj(k: int) -> Dict[str, Any]:
    torch.set_num_threads(1)
    data, methods, preds = _G["data"], _G["methods"], _G["preds"]
    wins_k = [(wi, t0) for wi, (kk, t0) in enumerate(_G["wins"]) if kk == k]
    kt_row = _G["kt_row"]
    tp = build_traj_physics(data, k)
    free = tp["free"]
    V, Vd = data["V"][k].float(), data["Vdot"][k].float()
    ts = sorted({t for _, t0 in wins_k for t in range(t0, t0 + MAX_H)})
    out: Dict[str, Any] = {"k": k, "floor": {}, "tf": {m: {} for m in methods}, "op": {m: {} for m in methods}}
    n_states = 0
    t_solver = 0.0
    for t in ts:
        # Batch row 0: the true state at t. Then each method's on-policy state at t (h-1 = t - t0 >= 1).
        src_V, src_Vd, rows = [V[t]], [Vd[t]], []
        for m in methods:
            for wi, t0 in wins_k:
                j = t - t0  # = h - 1
                if 1 <= j <= MAX_H - 1:
                    src_V.append(preds[m]["op_V"][wi, j - 1])
                    src_Vd.append(preds[m]["op_Vd"][wi, j - 1])
                    rows.append((m, wi, j + 1))
        sV, sVd = torch.stack(src_V), torch.stack(src_Vd)
        c0 = time.perf_counter()
        nV, nVd = solver_step_batch(tp, sV, sVd, t)
        t_solver += time.perf_counter() - c0
        n_states += sV.shape[0]

        col_next = get_collider_frame(data, k, t + 1)
        wind_t = tp["wind"][t].view(1, 3)
        r = kt_row[(k, t)]

        # Floor and M2 on the true transition.
        tV1, tVd1 = V[t + 1].unsqueeze(0), Vd[t + 1].unsqueeze(0)
        sdf_true = evaluate_collider_sdf(tV1, col_next)[0]
        out["floor"][t] = (
            float(unpinned_rms(nV[:1], tV1, free)[0]),
            float(unpinned_rms(nVd[:1], tVd1, free)[0]),
            float(m2_residual(V[t].unsqueeze(0), Vd[t].unsqueeze(0), tV1, wind_t, tp["masses"], tp["mesh"],
                              tp["mat"], tp["dt"], free, sdf_true)[0]),
        )
        # Teacher-forced: one model step from the true history; the solver reference is the floor's.
        for m in methods:
            pV, pVd = preds[m]["tf_V"][r].unsqueeze(0), preds[m]["tf_Vd"][r].unsqueeze(0)
            sdf_p = evaluate_collider_sdf(pV, col_next)[0]
            out["tf"][m][t] = (
                float(unpinned_rms(nV[:1], pV, free)[0]),
                float(unpinned_rms(nVd[:1], pVd, free)[0]),
                float(m2_residual(V[t].unsqueeze(0), Vd[t].unsqueeze(0), pV, wind_t, tp["masses"], tp["mesh"],
                                  tp["mat"], tp["dt"], free, sdf_p)[0]),
            )
        # On-policy, h = 1: the transition starts at the true state (solver row 0).
        for m in methods:
            for wi, t0 in wins_k:
                if t == t0:
                    pV, pVd = preds[m]["op_V"][wi, 0].unsqueeze(0), preds[m]["op_Vd"][wi, 0].unsqueeze(0)
                    sdf_p = evaluate_collider_sdf(pV, col_next)[0]
                    out["op"][m][(wi, 1)] = (
                        float(unpinned_rms(nV[:1], pV, free)[0]),
                        float(unpinned_rms(nVd[:1], pVd, free)[0]),
                        float(m2_residual(V[t].unsqueeze(0), Vd[t].unsqueeze(0), pV, wind_t, tp["masses"],
                                          tp["mesh"], tp["mat"], tp["dt"], free, sdf_p)[0]),
                    )
        # On-policy, h >= 2: the transition starts at the model's own state (solver rows 1..).
        if rows:
            pV = torch.stack([preds[m]["op_V"][wi, h - 1] for m, wi, h in rows])
            pVd = torch.stack([preds[m]["op_Vd"][wi, h - 1] for m, wi, h in rows])
            dp = unpinned_rms(nV[1:], pV, free)
            dv = unpinned_rms(nVd[1:], pVd, free)
            sdf_p = evaluate_collider_sdf(pV, col_next)[0]
            m2 = m2_residual(sV[1:], sVd[1:], pV, wind_t.expand(len(rows), 3), tp["masses"], tp["mesh"], tp["mat"],
                             tp["dt"], free, sdf_p)
            for i, (m, wi, h) in enumerate(rows):
                out["op"][m][(wi, h)] = (float(dp[i]), float(dv[i]), float(m2[i]))
    out["n_solver_states"] = n_states
    out["solver_seconds"] = t_solver
    return out


# --------------------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------------------

SERIES = ("pos_mm", "vel_mms", "m2_ms2")


def aggregate_split(data: Dict[str, Any], wins: List[Tuple[int, int]], methods: List[str],
                    per_traj: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Per-horizon, per-bucket statistics over windows, plus whole-split medians over distinct transitions."""
    hc = data["has_contact_frame"]
    acc: Dict[Tuple[str, str, int, str, str], List[float]] = {}

    def add(kind: str, m: str, h: int, regs: List[str], vals: Tuple[float, float, float]) -> None:
        for reg in regs:
            for s, v in zip(SERIES, vals):
                acc.setdefault((kind, m, h, reg, s), []).append(v)

    for wi, (k, t0) in enumerate(wins):
        pt = per_traj[k]
        for h in range(1, MAX_H + 1):
            regs = window_buckets(hc[k], t0, t0 + h)
            t = t0 + h - 1
            add("floor", "true", h, regs, pt["floor"][t])
            for m in methods:
                add("tf", m, h, regs, pt["tf"][m][t])
                add("op", m, h, regs, pt["op"][m][(wi, h)])

    by_h: Dict[str, Any] = {}
    for (kind, m, h, reg, s), vals in acc.items():
        by_h.setdefault(kind, {}).setdefault(m, {}).setdefault(str(h), {}).setdefault(reg, {})[s] = stats(vals)

    # Distinct transitions (k, t): each counted once, for the gates.
    distinct = {s: [] for s in SERIES}
    distinct_vg_tf = {s: [] for s in SERIES}
    for k, pt in per_traj.items():
        for t, vals in pt["floor"].items():
            for s, v in zip(SERIES, vals):
                distinct[s].append(v)
            if VG in pt["tf"]:
                for s, v in zip(SERIES, pt["tf"][VG][t]):
                    distinct_vg_tf[s].append(v)
    return {
        "by_horizon": by_h,
        "distinct_transitions": {
            "true": {s: stats(v) for s, v in distinct.items()},
            "vel_gravity_one_step": {s: stats(v) for s, v in distinct_vg_tf.items()},
        },
    }


def onpolicy_pos_rmse(op_V: torch.Tensor, data: Dict[str, Any], wins: List[Tuple[int, int]]) -> Dict[str, float]:
    """Pooled position RMSE (mm, all vertices) of the on-policy rollouts at EVAL_HORIZONS, as the eval computes it."""
    out = {}
    for h in big2.EVAL_HORIZONS:
        gt = torch.stack([data["V"][k, t0 + h] for k, t0 in wins]).float()
        err = torch.linalg.norm(op_V[:, h - 1] - gt, dim=-1) * 1000.0
        out[str(h)] = float(torch.sqrt((err.double() ** 2).mean()))
    return out


def eval_json_pos_rmse(run_dir: Path, tag: str, seed: int, split: str) -> Optional[Dict[str, float]]:
    p = run_dir / f"eval_{tag}_s{seed}.json"
    if not p.is_file():
        return None
    rows = json.loads(p.read_text())
    return {
        str(r["horizon"]): float(r["pos_rmse_mm"])
        for r in rows
        if r.get("split") == split and r.get("regime_subset") == "all" and r.get("method") == tag
    }


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------


def atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=True) + "\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="runs/<run_name> (read only)")
    ap.add_argument("--out-root", required=True, help="output folder; writes <out-root>/<run_name>/physics_check.json")
    ap.add_argument("--wp-root", default=str(REPO), help="folder that holds data/ and artifacts/ (relative launch paths)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--max-traj", type=int, default=0, help="debug only: first N trajectories per split (0 = all)")
    args = ap.parse_args()

    t_start = time.time()
    run_dir = Path(args.run_dir).resolve()
    run_name = run_dir.name
    out_dir = Path(args.out_root).resolve() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / ("physics_check.json" if args.max_traj == 0 else f"physics_check_debug{args.max_traj}.json")

    L = parse_launch(run_dir)
    arch, seed = L["arch"], L["seed"]
    root = Path(args.wp_root)
    data_dir = root / L["data_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"physics_check {run_name}: arch={arch} seed={seed} data={data_dir} device={device} workers={args.workers}",
          flush=True)

    abs_norm = load_norm_stats(data_dir)
    vae_files: Dict[str, Any] = {}
    loaded = {}
    for name, key in (("abs_vae", "abs_vae_ckpt"), ("res_vae", "res_vae_ckpt")):
        # Hash before and after the load: equal hashes mean the recorded bytes are the bytes that were loaded.
        path = root / L[key]
        before = sha256(path)
        loaded[name] = big2.load_frozen_vae(path, device)
        after = sha256(path)
        if before != after:
            raise RuntimeError(f"{path} changed while it was being loaded ({before} -> {after})")
        vae_files[name] = {"path": str(path), "sha256": before}
    abs_vae, _ = loaded["abs_vae"]
    res_vae, res_ckpt = loaded["res_vae"]
    res_ch = int(res_ckpt["latent_channels"])
    res_norm = NormalizationStats.from_dict(res_ckpt["res_norm"])

    ckpts: List[Tuple[str, str, bool, Path]] = []  # (method key, tag, is_final, path)
    for tag in STAGE_TAGS[arch]:
        ckpts.append((f"{tag}|selected", tag, False, run_dir / f"{tag}_s{seed}.pt"))
        ckpts.append((f"{tag}|final", tag, True, run_dir / f"{tag}_final_s{seed}.pt"))
    missing = [str(p) for *_, p in ckpts if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing checkpoints: " + ", ".join(missing))

    result: Dict[str, Any] = {
        "design": "isambard/DESIGN_2026-12-15_physics_check.md (approved 2026-12-15)",
        "run": run_name,
        "script_sha256": sha256(Path(__file__).resolve()),
        "launch": L,
        "solver": {"dt": DT_EXPECTED, "n_substeps": N_SUBSTEPS, "n_iters": N_ITERS, "gravity": GRAVITY},
        "contact_margin_m": CONTACT_MARGIN_M,
        "m2_definition": (
            "mean over unpinned vertices with sdf(x_{t+1}) >= contact_offset + contact_margin_m of "
            "|grad E(x_{t+1})| / m_i; E uses the solver's constraint batches with stiffness_scale"
        ),
        "checkpoints": {},
        "vae_files": vae_files,
        "splits": {},
        "max_traj": args.max_traj,
    }

    for split in args.splits.split(","):
        data = load_split(data_dir, split)
        if abs(float(data["dt"]) - DT_EXPECTED) > 1e-12:
            raise ValueError(f"{split}: dt {data['dt']} != 1/60")
        if args.max_traj:
            data = big2.subset_split(data, list(range(min(args.max_traj, int(data["V"].shape[0])))))
        wins = windows_of(data)
        kts = sorted({(k, t) for k, t0 in wins for t in range(t0, t0 + MAX_H)})
        print(f"[{split}] {len(wins)} windows, {len(kts)} distinct transitions", flush=True)

        preds: Dict[str, Dict[str, torch.Tensor]] = {}
        sanity: Dict[str, Any] = {}
        t_pred = time.time()
        for key, tag, is_final, path in ckpts:
            model, info = load_model(arch, path, L["model_config"], res_ch, seed, tag, is_final, device)
            result["checkpoints"][key] = info
            preds[key] = predict_split(arch, model, abs_vae, res_vae, data, abs_norm, res_norm, device, wins, kts)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            ours = onpolicy_pos_rmse(preds[key]["op_V"], data, wins)
            ref = None if (is_final or args.max_traj) else eval_json_pos_rmse(run_dir, tag, seed, split)
            # h=1 on-policy and teacher-forced from t0 are the same transition from the same true history.
            row_of = {kt: i for i, kt in enumerate(kts)}
            idx = torch.tensor([row_of[(k, t0)] for k, t0 in wins])
            h1_diff_mm = float((preds[key]["op_V"][:, 0] - preds[key]["tf_V"][idx]).abs().max() * 1000.0)
            sanity[key] = {"onpolicy_pos_rmse_mm": ours, "eval_json_pos_rmse_mm": ref,
                           "h1_onpolicy_vs_teacher_forced_max_abs_mm": h1_diff_mm}
            print(f"[{split}] {key}: h=32 pos_rmse {ours['32']} (eval json {None if ref is None else ref.get('32')}); "
                  f"h1 op-vs-tf max {h1_diff_mm:.3g} mm", flush=True)
        preds[VG] = predict_split_vg(data, wins, kts)
        sanity[VG] = {"onpolicy_pos_rmse_mm": onpolicy_pos_rmse(preds[VG]["op_V"], data, wins)}
        t_pred = time.time() - t_pred
        methods = [c[0] for c in ckpts] + [VG]

        # Solver stage: fork workers that read the prediction tensors set here.
        _G.clear()
        _G.update(data=data, methods=methods, preds=preds, wins=wins, kt_row={kt: i for i, kt in enumerate(kts)})
        K = int(data["V"].shape[0])
        t_sol = time.time()
        per_traj: Dict[int, Dict[str, Any]] = {}
        ctx = mp.get_context("fork")
        with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for i, res in enumerate(ex.map(_worker_traj, range(K))):
                per_traj[res["k"]] = res
                if (i + 1) % 10 == 0 or i + 1 == K:
                    print(f"[{split}] solver: {i + 1}/{K} trajectories, {time.time() - t_sol:.0f} s", flush=True)
        t_sol = time.time() - t_sol

        agg = aggregate_split(data, wins, methods, per_traj)
        agg["sanity"] = sanity
        agg["n_windows"] = len(wins)
        agg["n_distinct_transitions"] = len(kts)
        agg["timing_s"] = {
            "predictions": t_pred,
            "solver_stage_wall": t_sol,
            "solver_cpu_sum": float(sum(p["solver_seconds"] for p in per_traj.values())),
            "n_solver_states": int(sum(p["n_solver_states"] for p in per_traj.values())),
        }
        result["splits"][split] = agg
        print(f"[{split}] done: predictions {t_pred:.0f} s, solver {t_sol:.0f} s", flush=True)

    # Gates (design): evaluated on test_id distinct transitions.
    gates: Dict[str, Any] = {}
    if "test_id" in result["splits"]:
        dt_ = result["splits"]["test_id"]["distinct_transitions"]
        floor_med = dt_["true"]["pos_mm"].get("median")
        thr = FLOOR_GATE_FRAC * FLOOR_GATE_REF_MM
        gates["m1_floor"] = {
            "median_floor_pos_mm_test_id": floor_med,
            "threshold_mm": thr,
            "rule": f"median floor < {FLOOR_GATE_FRAC} x {FLOOR_GATE_REF_MM} mm",
            "pass": None if floor_med is None else bool(floor_med < thr),
        }
        m2_true = dt_["true"]["m2_ms2"].get("median")
        m2_vg = dt_["vel_gravity_one_step"]["m2_ms2"].get("median")
        gates["m2"] = {
            "median_true_m2_ms2_test_id": m2_true,
            "median_vel_gravity_one_step_m2_ms2_test_id": m2_vg,
            "rule": f"median on true transitions < {M2_GATE_FRAC} x median on vel+gravity one-step transitions",
            "pass": None if (m2_true is None or m2_vg is None) else bool(m2_true < M2_GATE_FRAC * m2_vg),
        }
    result["gates"] = gates
    result["wall_seconds"] = time.time() - t_start
    atomic_write_json(out_path, result)
    print(f"wrote {out_path} ({result['wall_seconds']:.0f} s); gates: "
          + json.dumps({k: v.get("pass") for k, v in gates.items()}), flush=True)


if __name__ == "__main__":
    main()
