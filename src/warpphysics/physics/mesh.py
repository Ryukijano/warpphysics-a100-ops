"""Regular HxW cloth mesh topology, rest geometry, lumped masses, and graph-colored XPBD constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch


@dataclass
class ConstraintBatch:
    """A vertex-disjoint batch of distance constraints for parallel Gauss-Seidel XPBD.

    All indices within ``i`` and ``j`` are guaranteed mutually disjoint so a single
    vectorized gather/scatter updates every constraint in this color without write hazards.
    """

    kind: str  # "struct", "shear", or "bend"
    color_id: int
    i: torch.Tensor  # (M,) int64
    j: torch.Tensor  # (M,) int64
    rest_len: torch.Tensor  # (M,) float
    stiffness_scale: torch.Tensor  # (M,) float (area/resolution weight)

    def to(self, device: torch.device | str, dtype: Optional[torch.dtype] = None) -> "ConstraintBatch":
        return ConstraintBatch(
            kind=self.kind,
            color_id=self.color_id,
            i=self.i.to(device=device),
            j=self.j.to(device=device),
            rest_len=self.rest_len.to(device=device, dtype=dtype if dtype is not None else self.rest_len.dtype),
            stiffness_scale=self.stiffness_scale.to(
                device=device, dtype=dtype if dtype is not None else self.stiffness_scale.dtype
            ),
        )


@dataclass
class ClothMesh:
    """Topology and rest geometry for a regular HxW triangulated cloth mesh."""

    H: int
    W: int
    width: float
    height: float
    dx: float
    dy: float
    V0: torch.Tensor  # (N, 3) rest-pose vertex positions in world coordinates (meters)
    faces: torch.Tensor  # (F, 3) int64 triangle indices
    struct_edges: torch.Tensor  # (E_struct, 2) int64 structural edges
    struct_rest_len: torch.Tensor  # (E_struct,) float
    shear_edges: torch.Tensor  # (E_shear, 2) int64 shear diagonal edges
    shear_rest_len: torch.Tensor  # (E_shear,) float
    bend_edges: torch.Tensor  # (E_bend, 2) int64 2-hop bending edges
    bend_rest_len: torch.Tensor  # (E_bend,) float
    edges: torch.Tensor  # (E_all, 2) int64 unique structural + shear mesh edges
    edge_rest_len: torch.Tensor  # (E_all,) float
    dual_areas: torch.Tensor  # (N,) float Voronoi/barycentric dual area per vertex (m^2)
    color_batches: List[ConstraintBatch]
    ref_h: float = 1.0 / 31.0  # Reference grid spacing (32x32 on 1m x 1m)

    @property
    def num_vertices(self) -> int:
        return self.H * self.W

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    def masses(self, area_density: float) -> torch.Tensor:
        """Lumped vertex masses (kg) for given areal density (kg/m^2), resolution-invariant in total mass."""
        return self.dual_areas * float(area_density)

    def to(self, device: torch.device | str, dtype: Optional[torch.dtype] = None) -> "ClothMesh":
        dt = dtype if dtype is not None else self.V0.dtype
        return ClothMesh(
            H=self.H,
            W=self.W,
            width=self.width,
            height=self.height,
            dx=self.dx,
            dy=self.dy,
            V0=self.V0.to(device=device, dtype=dt),
            faces=self.faces.to(device=device),
            struct_edges=self.struct_edges.to(device=device),
            struct_rest_len=self.struct_rest_len.to(device=device, dtype=dt),
            shear_edges=self.shear_edges.to(device=device),
            shear_rest_len=self.shear_rest_len.to(device=device, dtype=dt),
            bend_edges=self.bend_edges.to(device=device),
            bend_rest_len=self.bend_rest_len.to(device=device, dtype=dt),
            edges=self.edges.to(device=device),
            edge_rest_len=self.edge_rest_len.to(device=device, dtype=dt),
            dual_areas=self.dual_areas.to(device=device, dtype=dt),
            color_batches=[b.to(device=device, dtype=dt) for b in self.color_batches],
            ref_h=self.ref_h,
        )


def _rotation_matrix_xyz(euler_rad: Tuple[float, float, float], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    rx, ry, rz = euler_rad
    cx, sx = torch.cos(torch.tensor(rx, dtype=dtype, device=device)), torch.sin(torch.tensor(rx, dtype=dtype, device=device))
    cy, sy = torch.cos(torch.tensor(ry, dtype=dtype, device=device)), torch.sin(torch.tensor(ry, dtype=dtype, device=device))
    cz, sz = torch.cos(torch.tensor(rz, dtype=dtype, device=device)), torch.sin(torch.tensor(rz, dtype=dtype, device=device))
    zero = torch.zeros((), dtype=dtype, device=device)
    one = torch.ones((), dtype=dtype, device=device)
    Rx = torch.stack([torch.stack([one, zero, zero]), torch.stack([zero, cx, -sx]), torch.stack([zero, sx, cx])])
    Ry = torch.stack([torch.stack([cy, zero, sy]), torch.stack([zero, one, zero]), torch.stack([-sy, zero, cy])])
    Rz = torch.stack([torch.stack([cz, -sz, zero]), torch.stack([sz, cz, zero]), torch.stack([zero, zero, one])])
    return Rz @ Ry @ Rx


def build_cloth_mesh(
    H: int = 32,
    W: int = 32,
    width: float = 1.0,
    height: float = 1.0,
    orientation: str = "horizontal",
    center: Tuple[float, float, float] = (0.0, 1.0, 0.0),
    euler_rad: Optional[Tuple[float, float, float]] = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ClothMesh:
    """Build a regular HxW cloth mesh with isotropic checkerboard triangulation and 12-color XPBD batches.

    Coordinate convention: right-handed Y-up (gravity along -Y).
    - orientation="horizontal": flat cloth in XZ plane centered at ``center``, outward normal +Y.
    - orientation="vertical": flat hanging cloth in XY plane with top edge (row 0) at ``y = center[1]``,
      hanging downward to ``y = center[1] - height``, centered in X at ``center[0]`` and at ``z = center[2]``,
      outward normal +Z.
    - euler_rad: optional small/arbitrary XYZ Euler rotation applied around the cloth center.
    """
    dev = torch.device(device)
    dx = float(width) / float(W - 1)
    dy = float(height) / float(H - 1)

    xs = torch.linspace(-0.5 * width, 0.5 * width, W, device=dev, dtype=dtype)
    ys_lin = torch.linspace(-0.5 * height, 0.5 * height, H, device=dev, dtype=dtype)
    grid_r, grid_c = torch.meshgrid(ys_lin, xs, indexing="ij")  # (H, W)

    if orientation == "horizontal":
        # (x, 0, z) with outward normal +Y
        V_local = torch.stack([grid_c, torch.zeros_like(grid_c), grid_r], dim=-1)
        shift = torch.tensor(center, device=dev, dtype=dtype)
    elif orientation == "vertical":
        # Top edge row 0 at y = 0, bottom edge row H-1 at y = -height (shifted by center)
        y_vert = -torch.linspace(0.0, height, H, device=dev, dtype=dtype)[:, None].expand(H, W)
        V_local = torch.stack([grid_c, y_vert, torch.zeros_like(grid_c)], dim=-1)
        shift = torch.tensor(center, device=dev, dtype=dtype)
    else:
        raise ValueError(f"Unsupported orientation '{orientation}'; expected 'horizontal' or 'vertical'.")

    if euler_rad is not None:
        pivot = V_local.reshape(-1, 3).mean(dim=0, keepdim=True)
        R = _rotation_matrix_xyz(euler_rad, dtype=dtype, device=dev)
        V_local = ((V_local.reshape(-1, 3) - pivot) @ R.T + pivot).reshape(H, W, 3)

    V0 = (V_local + shift).reshape(H * W, 3)

    # Dual area per vertex: interior=dx*dy, boundary edge=0.5*dx*dy, corner=0.25*dx*dy
    wx = torch.ones(W, device=dev, dtype=dtype)
    wx[0] = 0.5
    wx[-1] = 0.5
    wy = torch.ones(H, device=dev, dtype=dtype)
    wy[0] = 0.5
    wy[-1] = 0.5
    dual_areas = (wy[:, None] * wx[None, :] * (dx * dy)).reshape(H * W)

    # Isotropic checkerboard triangulation with consistent outward normals
    idx_grid = torch.arange(H * W, device=dev, dtype=torch.int64).reshape(H, W)
    v00 = idx_grid[:-1, :-1]
    v10 = idx_grid[1:, :-1]
    v01 = idx_grid[:-1, 1:]
    v11 = idx_grid[1:, 1:]
    r_idx = torch.arange(H - 1, device=dev)[:, None]
    c_idx = torch.arange(W - 1, device=dev)[None, :]
    even = ((r_idx + c_idx) % 2) == 0

    if orientation == "horizontal":
        t1 = torch.where(
            even[..., None],
            torch.stack([v00, v10, v01], dim=-1),
            torch.stack([v00, v10, v11], dim=-1),
        )
        t2 = torch.where(
            even[..., None],
            torch.stack([v10, v11, v01], dim=-1),
            torch.stack([v00, v11, v01], dim=-1),
        )
    else:
        # In vertical orientation v10 is -Y and v01 is +X, so (v10-v00) x (v01-v00) = (0,-dy,0)x(dx,0,0) = (0,0,+dx*dy) -> +Z!
        t1 = torch.where(
            even[..., None],
            torch.stack([v00, v10, v01], dim=-1),
            torch.stack([v00, v10, v11], dim=-1),
        )
        t2 = torch.where(
            even[..., None],
            torch.stack([v10, v11, v01], dim=-1),
            torch.stack([v00, v11, v01], dim=-1),
        )
    faces = torch.cat([t1.reshape(-1, 3), t2.reshape(-1, 3)], dim=0)

    # Build 12 vertex-disjoint graph-colored constraint batches
    # Reference spacing is 32x32 on 1m x 1m (h_ref = 1/31)
    ref_h = 1.0 / 31.0
    h_cur = 0.5 * (dx + dy)
    # Continuum membrane scaling:
    # - Structural/shear spring stiffness k_s = E_s (dimensionless w.r.t. h for uniform square grid),
    #   with 0.5 area weight on boundary structural edges.
    # - 2-hop bending spring stiffness scales as (h_ref / h_cur)^2 to preserve macroscopic bending rigidity
    #   when refining 32x32 -> 64x64.
    bend_res_scale = (ref_h / h_cur) ** 2

    color_batches: List[ConstraintBatch] = []
    cid = 0

    def _add_batch(kind: str, a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor) -> None:
        nonlocal cid
        a_flat = a.reshape(-1)
        b_flat = b.reshape(-1)
        s_flat = scale.reshape(-1)
        if a_flat.numel() == 0:
            return
        rest_l = torch.linalg.norm(V0[a_flat] - V0[b_flat], dim=-1)
        color_batches.append(
            ConstraintBatch(
                kind=kind,
                color_id=cid,
                i=a_flat,
                j=b_flat,
                rest_len=rest_l,
                stiffness_scale=s_flat,
            )
        )
        cid += 1

    # 1. Structural horizontal edges: 2 colors (j % 2 == 0, 1)
    row_w = torch.ones((H, W - 1), device=dev, dtype=dtype)
    row_w[0, :] = 0.5
    row_w[-1, :] = 0.5
    for parity in (0, 1):
        _add_batch("struct", idx_grid[:, parity : W - 1 : 2], idx_grid[:, parity + 1 : W : 2], row_w[:, parity::2])

    # 2. Structural vertical edges: 2 colors (i % 2 == 0, 1)
    col_w = torch.ones((H - 1, W), device=dev, dtype=dtype)
    col_w[:, 0] = 0.5
    col_w[:, -1] = 0.5
    for parity in (0, 1):
        _add_batch("struct", idx_grid[parity : H - 1 : 2, :], idx_grid[parity + 1 : H : 2, :], col_w[parity::2, :])

    # 3. Shear diagonal edges: 4 colors
    ones_q = torch.ones((H - 1, W - 1), device=dev, dtype=dtype)
    for parity in (0, 1):
        _add_batch("shear", idx_grid[parity : H - 1 : 2, :-1], idx_grid[parity + 1 : H : 2, 1:], ones_q[parity::2, :])
    for parity in (0, 1):
        _add_batch("shear", idx_grid[parity : H - 1 : 2, 1:], idx_grid[parity + 1 : H : 2, :-1], ones_q[parity::2, :])

    # 4. Bending 2-hop edges: 4 colors
    if W >= 3:
        js = torch.arange(W - 2, device=dev)
        for parity in (0, 1):
            sel = ((js // 2) % 2) == parity
            j_idx = js[sel]
            scale = torch.full((H, j_idx.numel()), bend_res_scale, device=dev, dtype=dtype)
            _add_batch("bend", idx_grid[:, j_idx], idx_grid[:, j_idx + 2], scale)
    if H >= 3:
        is_ = torch.arange(H - 2, device=dev)
        for parity in (0, 1):
            sel = ((is_ // 2) % 2) == parity
            i_idx = is_[sel]
            scale = torch.full((i_idx.numel(), W), bend_res_scale, device=dev, dtype=dtype)
            _add_batch("bend", idx_grid[i_idx, :], idx_grid[i_idx + 2, :], scale)

    struct_edges = torch.cat(
        [torch.stack([b.i, b.j], dim=-1) for b in color_batches if b.kind == "struct"], dim=0
    )
    struct_rest_len = torch.cat([b.rest_len for b in color_batches if b.kind == "struct"], dim=0)
    shear_edges = torch.cat(
        [torch.stack([b.i, b.j], dim=-1) for b in color_batches if b.kind == "shear"], dim=0
    )
    shear_rest_len = torch.cat([b.rest_len for b in color_batches if b.kind == "shear"], dim=0)
    bend_edges = torch.cat(
        [torch.stack([b.i, b.j], dim=-1) for b in color_batches if b.kind == "bend"], dim=0
    )
    bend_rest_len = torch.cat([b.rest_len for b in color_batches if b.kind == "bend"], dim=0)

    edges = torch.cat([struct_edges, shear_edges], dim=0)
    edge_rest_len = torch.cat([struct_rest_len, shear_rest_len], dim=0)

    return ClothMesh(
        H=H,
        W=W,
        width=width,
        height=height,
        dx=dx,
        dy=dy,
        V0=V0,
        faces=faces,
        struct_edges=struct_edges,
        struct_rest_len=struct_rest_len,
        shear_edges=shear_edges,
        shear_rest_len=shear_rest_len,
        bend_edges=bend_edges,
        bend_rest_len=bend_rest_len,
        edges=edges,
        edge_rest_len=edge_rest_len,
        dual_areas=dual_areas,
        color_batches=color_batches,
        ref_h=ref_h,
    )


def compute_face_normals_and_areas(V: torch.Tensor, faces: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute unit triangle normals and triangle areas.

    Args:
        V: Vertex positions of shape ``(..., N, 3)``.
        faces: Triangle vertex indices of shape ``(F, 3)``.

    Returns:
        normals: Unit face normals of shape ``(..., F, 3)``.
        areas: Face areas (m^2) of shape ``(..., F)``.
    """
    v0 = V[..., faces[:, 0], :]
    v1 = V[..., faces[:, 1], :]
    v2 = V[..., faces[:, 2], :]
    cross = torch.linalg.cross(v1 - v0, v2 - v0, dim=-1)
    norm = torch.linalg.norm(cross, dim=-1)
    areas = 0.5 * norm
    normals = cross / norm.clamp(min=1e-12).unsqueeze(-1)
    return normals, areas


def compute_vertex_normals(V: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Compute area-weighted unit vertex normals for shape ``(N, 3)`` or ``(B, N, 3)``."""
    unbatched = V.ndim == 2
    V_b = V.unsqueeze(0) if unbatched else V  # (B, N, 3)
    B, N, _ = V_b.shape
    v0 = V_b[:, faces[:, 0], :]
    v1 = V_b[:, faces[:, 1], :]
    v2 = V_b[:, faces[:, 2], :]
    # Unnormalized cross product has magnitude 2 * area, giving exact area weighting
    weighted_n = torch.linalg.cross(v1 - v0, v2 - v0, dim=-1)  # (B, F, 3)

    v_normals = torch.zeros_like(V_b)
    for k in range(3):
        idx = faces[:, k].view(1, -1, 1).expand(B, -1, 3)
        v_normals.scatter_add_(1, idx, weighted_n)

    v_normals = v_normals / torch.linalg.norm(v_normals, dim=-1, keepdim=True).clamp(min=1e-12)
    return v_normals[0] if unbatched else v_normals
