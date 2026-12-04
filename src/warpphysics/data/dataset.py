"""Dataset loading, train-set normalization, rest-space grid tensors, and causal windowing.

All models (E1-E7) consume the exact same state schema from ``data/cloth_v1/``:
- ``V_rest``: ``(K, H*W, 3)`` rest-pose vertex positions in world meters
- ``V``: ``(K, T, H*W, 3)`` vertex positions in world meters
- ``Vdot``: ``(K, T, H*W, 3)`` vertex velocities in m/s
- ``d``: ``V - V_rest`` rest-space displacement in meters
- ``state_grid``: ``[6, H, W]`` channels = ``[dx, dy, dz, vx, vy, vz]``
- ``pinned_mask``: ``(K, H*W)`` bool
- ``material_params``: ``(K, 6)`` float32
- ``wind``: ``(K, T, 3)`` float32 m/s
- ``collider_type``: ``(K,)`` int64 (0=none, 1=sphere, 2=cylinder, 3=plane)
- ``collider``: ``(K, T, 12)`` float32 [cx,cy,cz, vx,vy,vz, r, ax,ay,az, hl, mu]
- ``ground_y``: ``(K,)`` float32 (NaN if no ground plane)
- ``contact_mask``: ``(K, T, H*W)`` bool (diagnostic only; NEVER fed to causal predictor)
- ``sdf``: ``(K, T, H*W)`` float32 (exact geometric SDF at ground truth; for conditioning at t, compute from V_t!)
- ``has_contact_frame``: ``(K, T)`` bool (True if >=1 vertex within contact margin at frame t)
- ``regime``: list[str] per trajectory
- ``seeds``: ``(K,)`` int64 per trajectory
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from warpphysics.physics.colliders import ColliderFrame, evaluate_collider_sdf


@dataclass
class NormalizationStats:
    """Channel-wise training-set normalization statistics for [6, H, W] displacement+velocity grids."""

    disp_mean: torch.Tensor  # (3,)
    disp_std: torch.Tensor  # (3,)
    vel_mean: torch.Tensor  # (3,)
    vel_std: torch.Tensor  # (3,)
    mat_mean: torch.Tensor  # (6,)
    mat_std: torch.Tensor  # (6,)
    wind_std: float = 3.0

    def to(self, device: torch.device | str) -> "NormalizationStats":
        return NormalizationStats(
            disp_mean=self.disp_mean.to(device),
            disp_std=self.disp_std.to(device),
            vel_mean=self.vel_mean.to(device),
            vel_std=self.vel_std.to(device),
            mat_mean=self.mat_mean.to(device),
            mat_std=self.mat_std.to(device),
            wind_std=self.wind_std,
        )

    def normalize_grid(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``(..., 6, H, W)`` displacement + velocity tensor."""
        mean = torch.cat([self.disp_mean, self.vel_mean]).to(device=x.device, dtype=x.dtype)
        std = torch.cat([self.disp_std, self.vel_std]).to(device=x.device, dtype=x.dtype).clamp(min=1e-6)
        shape = [1] * (x.ndim - 3) + [6, 1, 1]
        return (x - mean.view(*shape)) / std.view(*shape)

    def denormalize_grid(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Denormalize ``(..., 6, H, W)`` back to meters and m/s."""
        mean = torch.cat([self.disp_mean, self.vel_mean]).to(device=x_norm.device, dtype=x_norm.dtype)
        std = torch.cat([self.disp_std, self.vel_std]).to(device=x_norm.device, dtype=x_norm.dtype).clamp(min=1e-6)
        shape = [1] * (x_norm.ndim - 3) + [6, 1, 1]
        return x_norm * std.view(*shape) + mean.view(*shape)

    def normalize_material(self, mat: torch.Tensor) -> torch.Tensor:
        mean = self.mat_mean.to(device=mat.device, dtype=mat.dtype)
        std = self.mat_std.to(device=mat.device, dtype=mat.dtype).clamp(min=1e-6)
        return (mat - mean) / std

    def to_dict(self) -> Dict[str, object]:
        return {
            "disp_mean": self.disp_mean.tolist(),
            "disp_std": self.disp_std.tolist(),
            "vel_mean": self.vel_mean.tolist(),
            "vel_std": self.vel_std.tolist(),
            "mat_mean": self.mat_mean.tolist(),
            "mat_std": self.mat_std.tolist(),
            "wind_std": float(self.wind_std),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "NormalizationStats":
        return cls(
            disp_mean=torch.tensor(d["disp_mean"], dtype=torch.float32),
            disp_std=torch.tensor(d["disp_std"], dtype=torch.float32),
            vel_mean=torch.tensor(d["vel_mean"], dtype=torch.float32),
            vel_std=torch.tensor(d["vel_std"], dtype=torch.float32),
            mat_mean=torch.tensor(d["mat_mean"], dtype=torch.float32),
            mat_std=torch.tensor(d["mat_std"], dtype=torch.float32),
            wind_std=float(d.get("wind_std", 3.0)),
        )


def load_split(data_dir: str | Path, split: str) -> Dict[str, object]:
    """Load a dataset split (train, val, test_id, test_ood, test_res64) saved by E0."""
    p = Path(data_dir) / f"{split}.pt"
    if not p.exists():
        raise FileNotFoundError(f"Split file not found: {p}")
    return torch.load(p, map_location="cpu", weights_only=False)


def load_norm_stats(data_dir: str | Path) -> NormalizationStats:
    """Load training-set NormalizationStats from ``data_dir/norm_stats.json``."""
    p = Path(data_dir) / "norm_stats.json"
    return NormalizationStats.from_dict(json.loads(p.read_text()))


def states_to_grid(V: torch.Tensor, V_rest: torch.Tensor, Vdot: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Convert ``(..., H*W, 3)`` positions and velocities into ``(..., 6, H, W)`` rest-space tensor."""
    disp = V - V_rest
    cat = torch.cat([disp, Vdot], dim=-1)  # (..., H*W, 6)
    lead = cat.shape[:-2]
    grid = cat.reshape(*lead, H, W, 6)
    perm = list(range(len(lead))) + [len(lead) + 2, len(lead), len(lead) + 1]
    return grid.permute(*perm).contiguous()


def grid_to_states(grid: torch.Tensor, V_rest: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert ``(..., 6, H, W)`` rest-space tensor back to world positions ``V`` and velocities ``Vdot``."""
    lead = grid.shape[:-3]
    H, W = grid.shape[-2], grid.shape[-1]
    perm = list(range(len(lead))) + [len(lead) + 1, len(lead) + 2, len(lead)]
    flat = grid.permute(*perm).reshape(*lead, H * W, 6)
    disp = flat[..., :3]
    Vdot = flat[..., 3:]
    V = disp + V_rest
    return V, Vdot


def get_collider_frame(split_data: Dict[str, object], traj_idx: int, t_idx: int) -> ColliderFrame:
    """Extract a ColliderFrame for trajectory ``traj_idx`` at frame ``t_idx``."""
    ctype = int(split_data["collider_type"][traj_idx].item())
    vec = split_data["collider"][traj_idx, t_idx]
    gy_val = float(split_data["ground_y"][traj_idx].item())
    ground_y = None if np.isnan(gy_val) else gy_val
    return ColliderFrame.from_vector(vec, collider_type=ctype, ground_y=ground_y)


class ClothFrameDataset(Dataset):
    """Per-frame cloth dataset for E1 representation learning (PCA, AE, Spatial VAE) and E5.

    Each item returns:
      - ``x``: ``(6, H, W)`` normalized displacement + velocity grid
      - ``x_raw``: ``(6, H, W)`` physical displacement (m) + velocity (m/s)
      - ``V_rest``: ``(N, 3)`` rest positions
      - ``pinned_mask``: ``(N,)`` bool
      - ``material``: ``(6,)`` normalized material vector
      - ``wind``: ``(3,)`` wind vector at frame t
      - ``collider_vec``: ``(12,)`` collider vector at frame t
      - ``collider_type``: int scalar
      - ``ground_y``: float scalar (NaN if none)
      - ``has_contact``: bool scalar (True if frame has contact vertices)
      - ``traj_idx``, ``t_idx``: integer indices
    When ``include_next=True`` (for E5 prediction-aware VAE), also returns ``x_next``,
    ``wind_next``, and ``collider_next`` for ``t + 1`` within the same trajectory!
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        norm_stats: Optional[NormalizationStats] = None,
        include_next: bool = False,
        stride: int = 1,
    ) -> None:
        self.data = load_split(data_dir, split)
        self.norm = norm_stats if norm_stats is not None else load_norm_stats(data_dir)
        self.include_next = include_next
        self.H = int(self.data["H"])
        self.W = int(self.data["W"])
        K, T = self.data["V"].shape[0], self.data["V"].shape[1]
        t_max = T - 1 if include_next else T
        self.index: List[Tuple[int, int]] = [
            (k, t) for k in range(K) for t in range(0, t_max, stride)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        k, t = self.index[idx]
        V_rest = self.data["V_rest"][k]
        V_t = self.data["V"][k, t]
        Vdot_t = self.data["Vdot"][k, t]
        x_raw = states_to_grid(V_t, V_rest, Vdot_t, self.H, self.W)
        x = self.norm.normalize_grid(x_raw)
        item = {
            "x": x,
            "x_raw": x_raw,
            "V_rest": V_rest,
            "pinned_mask": self.data["pinned_mask"][k],
            "material": self.norm.normalize_material(self.data["material_params"][k]),
            "material_raw": self.data["material_params"][k],
            "wind": self.data["wind"][k, t] / self.norm.wind_std,
            "collider_vec": self.data["collider"][k, t],
            "collider_type": self.data["collider_type"][k],
            "ground_y": self.data["ground_y"][k],
            "has_contact": self.data["has_contact_frame"][k, t],
            "traj_idx": torch.tensor(k, dtype=torch.long),
            "t_idx": torch.tensor(t, dtype=torch.long),
        }
        if self.include_next:
            V_n = self.data["V"][k, t + 1]
            Vdot_n = self.data["Vdot"][k, t + 1]
            x_next_raw = states_to_grid(V_n, V_rest, Vdot_n, self.H, self.W)
            item["x_next"] = self.norm.normalize_grid(x_next_raw)
            item["x_next_raw"] = x_next_raw
            item["wind_next"] = self.data["wind"][k, t + 1] / self.norm.wind_std
            item["collider_next"] = self.data["collider"][k, t + 1]
        return item


class ClothDynamicsWindowDataset(Dataset):
    """Causal trajectory window dataset for E3, E4 (H1), E5 (H2), and E6 (H3).

    Guarantees ZERO future observation leakage:
    - Past states: ``[t - context + 1, ..., t]``
    - Known future controls/commands: ``wind[t : t + horizon + 1]``, ``collider[t : t + horizon + 1]``,
      ``material``, ``pinned_mask``, and target horizon ``delta``
    - Future reference states ``[t + 1, ..., t + horizon]`` are targets ONLY, never inputs.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        context_frames: int = 4,
        horizons: Tuple[int, ...] = (1, 2, 4),
        norm_stats: Optional[NormalizationStats] = None,
        stride: int = 1,
    ) -> None:
        self.data = load_split(data_dir, split)
        self.norm = norm_stats if norm_stats is not None else load_norm_stats(data_dir)
        self.context = context_frames
        self.horizons = tuple(sorted(horizons))
        self.max_h = max(self.horizons)
        self.H = int(self.data["H"])
        self.W = int(self.data["W"])
        K, T = self.data["V"].shape[0], self.data["V"].shape[1]
        self.index: List[Tuple[int, int]] = [
            (k, t)
            for k in range(K)
            for t in range(context_frames - 1, T - self.max_h, stride)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        k, t = self.index[idx]
        c0 = t - self.context + 1
        V_rest = self.data["V_rest"][k]
        V_ctx = self.data["V"][k, c0 : t + 1]  # (C, N, 3)
        Vd_ctx = self.data["Vdot"][k, c0 : t + 1]
        V_fut = self.data["V"][k, t + 1 : t + 1 + self.max_h]  # (Hmax, N, 3)
        Vd_fut = self.data["Vdot"][k, t + 1 : t + 1 + self.max_h]

        x_ctx_raw = states_to_grid(V_ctx, V_rest.unsqueeze(0), Vd_ctx, self.H, self.W)
        x_fut_raw = states_to_grid(V_fut, V_rest.unsqueeze(0), Vd_fut, self.H, self.W)

        return {
            "x_ctx": self.norm.normalize_grid(x_ctx_raw),
            "x_ctx_raw": x_ctx_raw,
            "x_fut": self.norm.normalize_grid(x_fut_raw),
            "x_fut_raw": x_fut_raw,
            "V_rest": V_rest,
            "pinned_mask": self.data["pinned_mask"][k],
            "material": self.norm.normalize_material(self.data["material_params"][k]),
            "material_raw": self.data["material_params"][k],
            "wind_ctx": self.data["wind"][k, c0 : t + 1] / self.norm.wind_std,
            "wind_fut": self.data["wind"][k, t + 1 : t + 1 + self.max_h] / self.norm.wind_std,
            "collider_ctx": self.data["collider"][k, c0 : t + 1],
            "collider_fut": self.data["collider"][k, t + 1 : t + 1 + self.max_h],
            "collider_type": self.data["collider_type"][k],
            "ground_y": self.data["ground_y"][k],
            "has_contact_fut": self.data["has_contact_frame"][k, t + 1 : t + 1 + self.max_h],
            "traj_idx": torch.tensor(k, dtype=torch.long),
            "t_idx": torch.tensor(t, dtype=torch.long),
        }
