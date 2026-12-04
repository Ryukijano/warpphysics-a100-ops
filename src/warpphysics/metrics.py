"""Unified deterministic physical evaluation metrics for WarpPhysics.

Reports all mandatory metrics in consistent SI units (mm, mm/s, degrees, %):
- Vertex RMSE, 95th percentile, and maximum vertex error (mm)
- Velocity RMSE (mm/s)
- Edge strain error relative to reference state
- Surface normal angular deviation (degrees)
- Pinned boundary-condition violation (mm)
- Collider penetration frequency (%) and maximum/mean penetration depth (mm)
- 2D spatial frequency-band decomposition (low vs high frequency RMSE in mm)
- Proper scoring rules for generative ensembles (energy score, 90% coverage, sharpness)
- Separate aggregation over all / contact / non_contact regimes
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch

from warpphysics.physics.colliders import ColliderFrame, evaluate_collider_sdf
from warpphysics.physics.mesh import ClothMesh, compute_vertex_normals


def compute_frequency_band_rmse_mm(
    V_pred: torch.Tensor,
    V_true: torch.Tensor,
    H: int,
    W: int,
    cutoff_ratio: float = 0.25,
) -> Dict[str, float]:
    """Compute low- and high-spatial-frequency vertex RMSE (mm) via 2D FFT on the HxW grid.

    Args:
        V_pred: Predicted positions ``(..., H*W, 3)`` in meters.
        V_true: Reference positions ``(..., H*W, 3)`` in meters.
        H: Grid height.
        W: Grid width.
        cutoff_ratio: Normalized radial frequency cutoff (default 0.25 of Nyquist).
    """
    err = (V_pred - V_true).reshape(-1, H, W, 3).to(torch.float32)  # (M, H, W, 3)
    spec = torch.fft.fft2(err, dim=(1, 2), norm="ortho")
    fy = torch.fft.fftfreq(H, device=err.device).view(1, H, 1, 1)
    fx = torch.fft.fftfreq(W, device=err.device).view(1, 1, W, 1)
    freq_r = torch.sqrt(fy ** 2 + fx ** 2)
    low_mask = freq_r <= (0.5 * cutoff_ratio)
    high_mask = ~low_mask

    # Parseval's theorem: mean(|err|^2) = mean(|spec|^2) over spatial grid, summed over 3 coords -> RMSE of Euclidean distance
    # We compute sqrt(mean_samples mean_vertices sum_xyz |err_xyz|^2) in mm
    low_power = (spec.abs() ** 2 * low_mask).sum(dim=-1).mean()  # mean per vertex across M, H, W
    high_power = (spec.abs() ** 2 * high_mask).sum(dim=-1).mean()
    return {
        "low_freq_rmse_mm": float(torch.sqrt(low_power.clamp(min=0.0)).item() * 1000.0),
        "high_freq_rmse_mm": float(torch.sqrt(high_power.clamp(min=0.0)).item() * 1000.0),
    }


def compute_frame_metrics(
    V_pred: torch.Tensor,
    V_true: torch.Tensor,
    mesh: ClothMesh,
    Vdot_pred: Optional[torch.Tensor] = None,
    Vdot_true: Optional[torch.Tensor] = None,
    pinned_mask: Optional[torch.Tensor] = None,
    collider: Optional[ColliderFrame] = None,
    contact_offset: float = 0.004,
) -> Dict[str, float]:
    """Compute full physical and geometric metrics on a batch of cloth frames.

    Args:
        V_pred: Predicted positions ``(N, 3)`` or ``(M, N, 3)`` in meters.
        V_true: Authoritative reference positions ``(N, 3)`` or ``(M, N, 3)`` in meters.
        mesh: ClothMesh topology.
        Vdot_pred: Optional predicted velocities ``(..., N, 3)`` in m/s.
        Vdot_true: Optional reference velocities ``(..., N, 3)`` in m/s.
        pinned_mask: Optional bool mask ``(N,)`` or ``(M, N)``.
        collider: Optional ColliderFrame (for single-collider batches) or None.
        contact_offset: Cloth collision thickness (m).
    """
    Vp = V_pred.to(torch.float32)
    Vt = V_true.to(torch.float32)
    if Vp.ndim == 2:
        Vp = Vp.unsqueeze(0)
        Vt = Vt.unsqueeze(0)
    dev = Vp.device
    edges = mesh.edges.to(dev)
    rest_len = mesh.edge_rest_len.to(device=dev, dtype=torch.float32).unsqueeze(0)
    faces = mesh.faces.to(dev)

    # Euclidean vertex error (mm)
    err_m = torch.linalg.norm(Vp - Vt, dim=-1)  # (M, N)
    err_mm = err_m * 1000.0
    pos_rmse_mm = float(torch.sqrt((err_mm ** 2).mean()).item())
    p95_pos_err_mm = float(torch.quantile(err_mm.reshape(-1), 0.95).item())
    max_pos_err_mm = float(err_mm.max().item())

    # Velocity RMSE (mm/s)
    if Vdot_pred is not None and Vdot_true is not None:
        Vdp = Vdot_pred.to(torch.float32)
        Vdt = Vdot_true.to(torch.float32)
        if Vdp.ndim == 2:
            Vdp = Vdp.unsqueeze(0)
            Vdt = Vdt.unsqueeze(0)
        v_err = torch.linalg.norm(Vdp - Vdt, dim=-1) * 1000.0
        vel_rmse_mms = float(torch.sqrt((v_err ** 2).mean()).item())
    else:
        vel_rmse_mms = float("nan")

    # Edge strain error relative to reference state
    len_p = torch.linalg.norm(Vp[:, edges[:, 0], :] - Vp[:, edges[:, 1], :], dim=-1)
    len_t = torch.linalg.norm(Vt[:, edges[:, 0], :] - Vt[:, edges[:, 1], :], dim=-1)
    strain_p = (len_p - rest_len) / rest_len.clamp(min=1e-9)
    strain_t = (len_t - rest_len) / rest_len.clamp(min=1e-9)
    edge_strain_err = float((strain_p - strain_t).abs().mean().item())
    mean_abs_strain = float(strain_p.abs().mean().item())

    # Surface normal angular error (degrees)
    n_p = compute_vertex_normals(Vp, faces)
    n_t = compute_vertex_normals(Vt, faces)
    cos_sim = (n_p * n_t).sum(dim=-1).clamp(-1.0, 1.0)
    normal_err_deg = float((torch.acos(cos_sim) * (180.0 / math.pi)).mean().item())

    # Pinned boundary violation (mm)
    if pinned_mask is not None:
        pm = pinned_mask.to(device=dev, dtype=torch.bool)
        if pm.ndim == 1:
            pm = pm.unsqueeze(0).expand(Vp.shape[0], -1)
        if pm.any():
            bc_viol_mm = float(err_mm[pm].max().item())
        else:
            bc_viol_mm = 0.0
    else:
        bc_viol_mm = 0.0

    # Collider penetration metrics (strictly geometric SDF < 0, plus margin SDF < contact_offset)
    if collider is not None:
        sdf, _, _ = evaluate_collider_sdf(Vp, collider)
        pen_geo = torch.relu(-sdf) * 1000.0  # geometric penetration past collider surface (mm)
        pen_margin = torch.relu(contact_offset - sdf) * 1000.0
        penetration_rate_pct = float((sdf < -1e-4).to(torch.float32).mean().item() * 100.0)
        max_penetration_mm = float(pen_geo.max().item())
        mean_penetration_mm = float(pen_geo.mean().item())
        margin_pen_rate_pct = float((pen_margin > 0.1).to(torch.float32).mean().item() * 100.0)
    else:
        penetration_rate_pct = 0.0
        max_penetration_mm = 0.0
        mean_penetration_mm = 0.0
        margin_pen_rate_pct = 0.0

    freq = compute_frequency_band_rmse_mm(Vp, Vt, mesh.H, mesh.W)

    return {
        "pos_rmse_mm": pos_rmse_mm,
        "p95_pos_err_mm": p95_pos_err_mm,
        "max_pos_err_mm": max_pos_err_mm,
        "vel_rmse_mms": vel_rmse_mms,
        "edge_strain_err": edge_strain_err,
        "mean_abs_strain": mean_abs_strain,
        "normal_err_deg": normal_err_deg,
        "bc_viol_mm": bc_viol_mm,
        "penetration_rate_pct": penetration_rate_pct,
        "max_penetration_mm": max_penetration_mm,
        "mean_penetration_mm": mean_penetration_mm,
        "margin_pen_rate_pct": margin_pen_rate_pct,
        "low_freq_rmse_mm": freq["low_freq_rmse_mm"],
        "high_freq_rmse_mm": freq["high_freq_rmse_mm"],
    }


def compute_probabilistic_metrics(
    V_samples: torch.Tensor,
    V_true: torch.Tensor,
) -> Dict[str, float]:
    """Compute proper scoring rule (Energy Score), 90% empirical coverage, sharpness, and best-of-K RMSE.

    Args:
        V_samples: Ensemble predictions ``(K, M, N, 3)`` in meters (K >= 2 samples).
        V_true: Reference ground-truth positions ``(M, N, 3)`` in meters.

    Returns:
        Dictionary with:
        - ``pos_rmse_mm``: RMSE of ensemble mean (mm)
        - ``p95_pos_err_mm``: 95th percentile error of ensemble mean (mm)
        - ``best_of_k_rmse_mm``: Mean over M of best sample RMSE (mm)
        - ``energy_score_mm``: Strictly proper multivariate Energy Score averaged over vertices (mm)
        - ``cov90_pct``: Empirical 90% central interval coverage across vertex coordinates (%)
        - ``sharpness_mm``: Mean width of 90% predictive interval across vertex coordinates (mm)
    """
    S = V_samples.to(torch.float32) * 1000.0  # (K, M, N, 3) in mm
    Y = V_true.to(torch.float32) * 1000.0  # (M, N, 3) in mm
    K = S.shape[0]

    mean_pred = S.mean(dim=0)
    mean_err = torch.linalg.norm(mean_pred - Y, dim=-1)  # (M, N)
    pos_rmse_mm = float(torch.sqrt((mean_err ** 2).mean()).item())
    p95_pos_err_mm = float(torch.quantile(mean_err.reshape(-1), 0.95).item())

    # Best-of-K per trajectory/frame sample M
    per_k_rmse = torch.sqrt(((S - Y.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=-1))  # (K, M)
    best_of_k_rmse_mm = float(per_k_rmse.min(dim=0).values.mean().item())

    # Multivariate Energy Score per vertex: E||X - y|| - 0.5 * E||X - X'||
    term1 = torch.linalg.norm(S - Y.unsqueeze(0), dim=-1).mean(dim=0)  # (M, N)
    if K > 1:
        # Pairwise distances across K samples (small K <= 32)
        pair_dists = torch.linalg.norm(S.unsqueeze(1) - S.unsqueeze(0), dim=-1)  # (K, K, M, N)
        # Unbiased U-statistic over K*(K-1) distinct pairs
        term2 = pair_dists.sum(dim=(0, 1)) / float(K * (K - 1))
        es = term1 - 0.5 * term2
    else:
        es = term1
    energy_score_mm = float(es.mean().item())

    # Marginal 90% interval coverage and sharpness (5th to 95th percentile per coordinate)
    q05 = torch.quantile(S, 0.05, dim=0)
    q95 = torch.quantile(S, 0.95, dim=0)
    cov90_pct = float(((Y >= q05) & (Y <= q95)).to(torch.float32).mean().item() * 100.0)
    sharpness_mm = float((q95 - q05).mean().item())

    return {
        "pos_rmse_mm": pos_rmse_mm,
        "p95_pos_err_mm": p95_pos_err_mm,
        "best_of_k_rmse_mm": best_of_k_rmse_mm,
        "energy_score_mm": energy_score_mm,
        "cov90_pct": cov90_pct,
        "sharpness_mm": sharpness_mm,
    }
