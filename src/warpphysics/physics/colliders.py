"""Exact analytical Signed Distance Fields (SDFs) and Coulomb friction contact projection.

Supports static and moving spheres, cylinders (smooth-capped capsules matching an exact
circular cylinder across the cloth span), ground planes, and none. Works seamlessly on
both unbatched ``(N, 3)`` and batched ``(B, N, 3)`` PyTorch tensors on CPU and CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

COLLIDER_NONE = 0
COLLIDER_SPHERE = 1
COLLIDER_CYLINDER = 2
COLLIDER_PLANE = 3

COLLIDER_TYPE_NAMES = {
    COLLIDER_NONE: "none",
    COLLIDER_SPHERE: "sphere",
    COLLIDER_CYLINDER: "cylinder",
    COLLIDER_PLANE: "plane",
}


@dataclass
class ColliderFrame:
    """Instantaneous collider state at a single time t.

    Vector layout (``to_vector()`` -> shape ``(12,)``):
        [0:3]   center (m)
        [3:6]   velocity (m/s)
        [6]     radius (m)
        [7:10]  axis unit vector (cylinder)
        [10]    half_length (m, cylinder; 0 for sphere)
        [11]    friction coefficient mu
    """

    collider_type: int = COLLIDER_NONE
    center: torch.Tensor = None  # (3,)
    velocity: torch.Tensor = None  # (3,)
    radius: float = 0.0
    axis: torch.Tensor = None  # (3,)
    half_length: float = 0.0
    friction: float = 0.3
    ground_y: Optional[float] = None  # None disables ground plane; float sets y = ground_y

    def __post_init__(self) -> None:
        if self.center is None:
            self.center = torch.zeros(3, dtype=torch.float32)
        elif not isinstance(self.center, torch.Tensor):
            self.center = torch.as_tensor(self.center, dtype=torch.float32)
        if self.velocity is None:
            self.velocity = torch.zeros(3, dtype=self.center.dtype, device=self.center.device)
        elif not isinstance(self.velocity, torch.Tensor):
            self.velocity = torch.as_tensor(self.velocity, dtype=self.center.dtype, device=self.center.device)
        if self.axis is None:
            self.axis = torch.tensor([1.0, 0.0, 0.0], dtype=self.center.dtype, device=self.center.device)
        elif not isinstance(self.axis, torch.Tensor):
            self.axis = torch.as_tensor(self.axis, dtype=self.center.dtype, device=self.center.device)
        ax_norm = torch.linalg.norm(self.axis)
        if ax_norm > 1e-12:
            self.axis = self.axis / ax_norm

    def to(self, device: torch.device | str, dtype: Optional[torch.dtype] = None) -> "ColliderFrame":
        dt = dtype if dtype is not None else self.center.dtype
        return ColliderFrame(
            collider_type=self.collider_type,
            center=self.center.to(device=device, dtype=dt),
            velocity=self.velocity.to(device=device, dtype=dt),
            radius=float(self.radius),
            axis=self.axis.to(device=device, dtype=dt),
            half_length=float(self.half_length),
            friction=float(self.friction),
            ground_y=self.ground_y,
        )

    def to_vector(self) -> torch.Tensor:
        """Pack into standardized (12,) float tensor."""
        dt = self.center.dtype
        dev = self.center.device
        return torch.cat(
            [
                self.center.reshape(3),
                self.velocity.reshape(3),
                torch.tensor([self.radius], device=dev, dtype=dt),
                self.axis.reshape(3),
                torch.tensor([self.half_length, self.friction], device=dev, dtype=dt),
            ],
            dim=0,
        )

    @classmethod
    def from_vector(
        cls,
        vec: torch.Tensor,
        collider_type: int,
        ground_y: Optional[float] = None,
    ) -> "ColliderFrame":
        """Reconstruct a ColliderFrame from a (12,) float tensor."""
        vec = torch.as_tensor(vec)
        return cls(
            collider_type=int(collider_type),
            center=vec[0:3],
            velocity=vec[3:6],
            radius=float(vec[6].item()),
            axis=vec[7:10],
            half_length=float(vec[10].item()),
            friction=float(vec[11].item()),
            ground_y=ground_y,
        )


@dataclass
class ColliderTrajectory:
    """Analytical or sampled collider trajectory over continuous time t >= 0."""

    collider_type: int
    centers: torch.Tensor  # (T, 3) sampled at frame times
    velocities: torch.Tensor  # (T, 3)
    radius: float = 0.0
    axis: torch.Tensor = None  # (3,)
    half_length: float = 0.0
    friction: float = 0.3
    ground_y: Optional[float] = None
    dt: float = 1.0 / 60.0

    def __post_init__(self) -> None:
        if self.axis is None:
            self.axis = torch.tensor([1.0, 0.0, 0.0], dtype=self.centers.dtype, device=self.centers.device)

    def at_time(self, t: float) -> ColliderFrame:
        """Linearly interpolate collider center and velocity at continuous time t."""
        T = self.centers.shape[0]
        if T == 1 or self.dt <= 0.0:
            return ColliderFrame(
                collider_type=self.collider_type,
                center=self.centers[0],
                velocity=self.velocities[0],
                radius=self.radius,
                axis=self.axis,
                half_length=self.half_length,
                friction=self.friction,
                ground_y=self.ground_y,
            )
        f_idx = max(0.0, min(float(T - 1), t / self.dt))
        i0 = int(f_idx)
        i1 = min(i0 + 1, T - 1)
        alpha = f_idx - i0
        c = (1.0 - alpha) * self.centers[i0] + alpha * self.centers[i1]
        v = (1.0 - alpha) * self.velocities[i0] + alpha * self.velocities[i1]
        return ColliderFrame(
            collider_type=self.collider_type,
            center=c,
            velocity=v,
            radius=self.radius,
            axis=self.axis,
            half_length=self.half_length,
            friction=self.friction,
            ground_y=self.ground_y,
        )

    def to_array(self) -> torch.Tensor:
        """Return (T, 12) tensor of collider parameters per frame."""
        T = self.centers.shape[0]
        dt = self.centers.dtype
        dev = self.centers.device
        rad = torch.full((T, 1), self.radius, device=dev, dtype=dt)
        ax = self.axis.reshape(1, 3).expand(T, 3)
        hl = torch.full((T, 1), self.half_length, device=dev, dtype=dt)
        mu = torch.full((T, 1), self.friction, device=dev, dtype=dt)
        return torch.cat([self.centers, self.velocities, rad, ax, hl, mu], dim=-1)


def _primary_sdf_and_normal(
    V: torch.Tensor,
    collider: ColliderFrame,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute primary collider SDF, outward unit normal, and surface velocity.

    Supports ``V`` of shape ``(..., N, 3)``.
    Returns ``(None, None, None)`` when primary collider is NONE or PLANE.
    """
    ctype = collider.collider_type
    if ctype == COLLIDER_NONE or ctype == COLLIDER_PLANE or collider.radius <= 0.0:
        return None, None, None

    c = collider.center.to(device=V.device, dtype=V.dtype)
    v_col = collider.velocity.to(device=V.device, dtype=V.dtype)
    radius = float(collider.radius)

    if ctype == COLLIDER_SPHERE:
        diff = V - c
        dist = torch.linalg.norm(diff, dim=-1)
        safe_dist = dist.clamp(min=1e-12)
        normal = diff / safe_dist.unsqueeze(-1)
        # Degenerate exact center fallback -> +Y normal
        deg = dist < 1e-12
        if deg.any():
            up = torch.zeros_like(normal)
            up[..., 1] = 1.0
            normal = torch.where(deg.unsqueeze(-1), up, normal)
        sdf = dist - radius
        surf_vel = v_col.expand_as(V)
        return sdf, normal, surf_vel

    if ctype == COLLIDER_CYLINDER:
        # Smooth-capped cylinder (capsule) centered at c along unit axis with half_length.
        # For half_length >= cloth width, every vertex projects strictly onto the cylindrical barrel.
        axis = collider.axis.to(device=V.device, dtype=V.dtype)
        axis = axis / torch.linalg.norm(axis).clamp(min=1e-12)
        hl = float(collider.half_length)
        rel = V - c
        proj_s = (rel * axis).sum(dim=-1).clamp(min=-hl, max=hl)  # (..., N)
        closest_axis_pt = c + proj_s.unsqueeze(-1) * axis
        diff = V - closest_axis_pt
        dist = torch.linalg.norm(diff, dim=-1)
        safe_dist = dist.clamp(min=1e-12)
        normal = diff / safe_dist.unsqueeze(-1)
        deg = dist < 1e-12
        if deg.any():
            up = torch.zeros_like(normal)
            up[..., 1] = 1.0
            normal = torch.where(deg.unsqueeze(-1), up, normal)
        sdf = dist - radius
        surf_vel = v_col.expand_as(V)
        return sdf, normal, surf_vel

    raise ValueError(f"Unknown collider_type: {ctype}")


def evaluate_collider_sdf(
    V: torch.Tensor,
    collider: Optional[ColliderFrame],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate exact combined analytical SDF, outward normal, and surface velocity.

    Args:
        V: Vertex positions ``(..., N, 3)``.
        collider: Instantaneous ColliderFrame (or None).

    Returns:
        sdf: Signed distance (m) of shape ``(..., N)``; negative means penetration.
        normal: Outward surface unit normal ``(..., N, 3)``.
        surf_vel: Collider velocity at closest surface point ``(..., N, 3)``.
    """
    if collider is None:
        sdf = torch.full(V.shape[:-1], 1e3, device=V.device, dtype=V.dtype)
        normal = torch.zeros_like(V)
        normal[..., 1] = 1.0
        surf_vel = torch.zeros_like(V)
        return sdf, normal, surf_vel

    sdf_p, n_p, v_p = _primary_sdf_and_normal(V, collider)

    if collider.ground_y is not None:
        sdf_g = V[..., 1] - float(collider.ground_y)
        n_g = torch.zeros_like(V)
        n_g[..., 1] = 1.0
        v_g = torch.zeros_like(V)
    else:
        sdf_g, n_g, v_g = None, None, None

    if sdf_p is not None and sdf_g is not None:
        use_g = sdf_g < sdf_p
        sdf = torch.where(use_g, sdf_g, sdf_p)
        normal = torch.where(use_g.unsqueeze(-1), n_g, n_p)
        surf_vel = torch.where(use_g.unsqueeze(-1), v_g, v_p)
        return sdf, normal, surf_vel
    if sdf_p is not None:
        return sdf_p, n_p, v_p
    if sdf_g is not None:
        return sdf_g, n_g, v_g

    sdf = torch.full(V.shape[:-1], 1e3, device=V.device, dtype=V.dtype)
    normal = torch.zeros_like(V)
    normal[..., 1] = 1.0
    surf_vel = torch.zeros_like(V)
    return sdf, normal, surf_vel


def project_collider_contacts(
    V: torch.Tensor,
    V_prev: torch.Tensor,
    inv_mass: torch.Tensor,
    collider: Optional[ColliderFrame],
    dt: float,
    contact_offset: float = 0.002,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project penetrating vertices out of analytical colliders and apply Coulomb friction.

    Handles both primary collider (sphere/cylinder) and ground plane sequentially so corner
    contacts between a collider and the ground plane are both respected cleanly.

    Args:
        V: Predicted positions ``(..., N, 3)``.
        V_prev: Previous substep positions ``(..., N, 3)``.
        inv_mass: Inverse vertex masses ``(..., N)`` (0 for pinned vertices).
        collider: Instantaneous ColliderFrame.
        dt: Substep duration (s).
        contact_offset: Cloth half-thickness contact margin (m).

    Returns:
        V_out: Corrected positions ``(..., N, 3)``.
        contact_mask: Boolean mask ``(..., N)`` of vertices in contact.
        sdf_final: Combined geometric SDF ``(..., N)`` after projection.
    """
    if collider is None:
        sdf, _, _ = evaluate_collider_sdf(V, None)
        return V, torch.zeros_like(sdf, dtype=torch.bool), sdf

    free = inv_mass > 0.0
    mu = float(collider.friction)
    V_out = V
    contact_any = torch.zeros(V.shape[:-1], device=V.device, dtype=torch.bool)

    def _resolve_surface(
        pos: torch.Tensor,
        sdf: torch.Tensor,
        normal: torch.Tensor,
        surf_vel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pen = contact_offset - sdf  # > 0 means penetrating contact margin
        in_contact = (pen > 0.0) & free
        if not in_contact.any():
            return pos, in_contact

        pen_clamped = torch.where(in_contact, pen, torch.zeros_like(pen))
        pos_pushed = pos + pen_clamped.unsqueeze(-1) * normal

        # Coulomb friction on tangential displacement relative to collider surface displacement
        if mu > 0.0:
            disp_rel = (pos_pushed - V_prev) - surf_vel * dt
            disp_n = (disp_rel * normal).sum(dim=-1, keepdim=True) * normal
            disp_t = disp_rel - disp_n
            dist_t = torch.linalg.norm(disp_t, dim=-1)  # (..., N)
            # Static friction threshold proportional to normal penetration impulse (mu * pen)
            max_fric = mu * pen_clamped
            scale = torch.where(
                dist_t > 1e-12,
                (1.0 - max_fric / dist_t.clamp(min=1e-12)).clamp(min=0.0),
                torch.zeros_like(dist_t),
            )
            # Tangential correction pulls sliding vertex back toward stick point
            fric_corr = (scale - 1.0).unsqueeze(-1) * disp_t
            pos_pushed = torch.where(in_contact.unsqueeze(-1), pos_pushed + fric_corr, pos_pushed)

        return pos_pushed, in_contact

    # 1. Primary collider (sphere / cylinder)
    sdf_p, n_p, v_p = _primary_sdf_and_normal(V_out, collider)
    if sdf_p is not None:
        V_out, c_p = _resolve_surface(V_out, sdf_p, n_p, v_p)
        contact_any = contact_any | c_p

    # 2. Ground plane
    if collider.ground_y is not None:
        sdf_g = V_out[..., 1] - float(collider.ground_y)
        n_g = torch.zeros_like(V_out)
        n_g[..., 1] = 1.0
        v_g = torch.zeros_like(V_out)
        V_out, c_g = _resolve_surface(V_out, sdf_g, n_g, v_g)
        contact_any = contact_any | c_g

    sdf_final, _, _ = evaluate_collider_sdf(V_out, collider)
    return V_out, contact_any, sdf_final
