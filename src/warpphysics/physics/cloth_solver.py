"""Graph-colored Gauss-Seidel XPBD cloth solver, low-cost predictors, and constraint projection.

Implements compliant Extended Position-Based Dynamics (Macklin et al., 2016) with:
- Timestep-independent compliance (alpha_tilde = compliance / sub_dt^2)
- 12 vertex-disjoint graph-colored Gauss-Seidel constraint sweeps (struct, shear, 2-hop bend)
- Triangle-normal-projected aerodynamic wind drag and lift
- Exact analytical SDF contact projection with Coulomb friction (spheres, cylinders, ground)
- Exact pinned Dirichlet boundary conditions
- Batched ``(B, N, 3)`` and unbatched ``(N, 3)`` PyTorch execution on both CPU and CUDA
- Clean pure-state resumption ``(V, Vdot)`` for deployable Mode C warm-starting & H4 fallback
"""

from __future__ import annotations

import ctypes
import os
import platform
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

_XPBD_CLIB = None


def _xpbd_clib_candidates():
    """Shared-library paths to try, most specific first.

    ``_libxpbd.<machine>.so`` is what ``scripts/build_xpbd.sh`` writes on the current host
    (for example ``_libxpbd.aarch64.so`` on GH200); ``_libxpbd.so`` is the committed
    x86-64 Linux build used for the original A100 runs.
    """
    here = Path(__file__)
    machine = platform.machine().lower() or "unknown"
    return [here.with_name(f"_libxpbd.{machine}.so"), here.with_name("_libxpbd.so")]


def _load_xpbd_clib():
    """Load the C99 sweep kernel, or return False to use the PyTorch sweep.

    A library built for another architecture or OS raises OSError in ctypes; that is
    treated as unavailable, with one warning. Set WARPPHYSICS_REQUIRE_XPBD_C=1 to make a
    missing kernel an error instead (useful when regenerating datasets, so the solver
    path cannot change silently).
    """
    global _XPBD_CLIB
    if _XPBD_CLIB is not None:
        return _XPBD_CLIB
    lib = None
    errors = []
    for so_path in _xpbd_clib_candidates():
        if not so_path.exists():
            continue
        try:
            lib = ctypes.CDLL(str(so_path))
            break
        except OSError as exc:
            errors.append(f"{so_path.name}: {exc}")
    if lib is None:
        msg = (
            "XPBD C kernel unavailable on this host "
            f"({platform.system()} {platform.machine()}); "
            + ("; ".join(errors) if errors else "no library file found")
            + ". Build it with scripts/build_xpbd.sh."
        )
        if os.environ.get("WARPPHYSICS_REQUIRE_XPBD_C", "") == "1":
            raise RuntimeError(msg)
        warnings.warn(msg + " Falling back to the PyTorch sweep.", RuntimeWarning, stacklevel=2)
    if lib is not None:
        lib.xpbd_sweep_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.xpbd_sweep_f32.restype = None
        _XPBD_CLIB = lib
    else:
        _XPBD_CLIB = False
    return _XPBD_CLIB


def _prepare_flat_constraints(mesh: ClothMesh, alpha_map: Dict[str, float]):
    """Flatten color-ordered constraint batches for contiguous C99 sweeps (cached on mesh)."""
    cache = getattr(mesh, "_c_flat_cache", None)
    if cache is None:
        edge_i = torch.cat([b.i for b in mesh.color_batches], dim=0).contiguous().to(torch.int64)
        edge_j = torch.cat([b.j for b in mesh.color_batches], dim=0).contiguous().to(torch.int64)
        rest_len = torch.cat([b.rest_len for b in mesh.color_batches], dim=0).contiguous().to(torch.float32)
        inv_scale = torch.cat([1.0 / b.stiffness_scale for b in mesh.color_batches], dim=0).contiguous().to(torch.float32)
        kind_slices = []
        offset = 0
        for b in mesh.color_batches:
            m = b.i.numel()
            kind_slices.append((b.kind, offset, offset + m))
            offset += m
        cache = (edge_i, edge_j, rest_len, inv_scale, kind_slices, offset)
        setattr(mesh, "_c_flat_cache", cache)
    edge_i, edge_j, rest_len, inv_scale, kind_slices, m_total = cache
    alpha_eff = torch.empty(m_total, dtype=torch.float32)
    for kind, s0, s1 in kind_slices:
        alpha_eff[s0:s1] = inv_scale[s0:s1] * float(alpha_map[kind])
    return edge_i, edge_j, rest_len, alpha_eff.contiguous(), m_total

from warpphysics.physics.colliders import (
    ColliderFrame,
    ColliderTrajectory,
    evaluate_collider_sdf,
    project_collider_contacts,
)
from warpphysics.physics.mesh import (
    ClothMesh,
    compute_face_normals_and_areas,
)


@dataclass
class MaterialParams:
    """Physical cloth material parameters in SI units."""

    stretch_compliance: float = 1e-4  # m / N (smaller = stiffer membrane)
    shear_compliance: float = 3e-4  # m / N
    bend_compliance: float = 5e-2  # m / N (2-hop bending compliance)
    damping: float = 0.8  # exponential velocity damping rate (1/s)
    area_density: float = 0.25  # kg / m^2 (typical cotton/linen ~0.15-0.40)
    drag_coeff: float = 0.08  # aerodynamic normal drag coefficient
    lift_coeff: float = 0.02  # aerodynamic tangential lift coefficient
    contact_offset: float = 0.004  # cloth half-thickness / collision margin (m)

    def to_vector(self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Pack into standardized (6,) material parameter tensor (log-compliances + linear params)."""
        import math

        return torch.tensor(
            [
                math.log10(max(self.stretch_compliance, 1e-9)),
                math.log10(max(self.shear_compliance, 1e-9)),
                math.log10(max(self.bend_compliance, 1e-9)),
                float(self.damping),
                float(self.area_density),
                float(self.drag_coeff),
            ],
            device=device,
            dtype=dtype,
        )


@dataclass
class ClothState:
    """Authoritative dynamic cloth state.

    All integrator state lives strictly in ``(V, Vdot)`` with no hidden internal buffers,
    enabling exact, deployable numerical fallback from any valid state.
    """

    V: torch.Tensor  # (N, 3) or (B, N, 3) positions in meters
    Vdot: torch.Tensor  # (N, 3) or (B, N, 3) velocities in m/s
    pinned_mask: torch.Tensor  # (N,) or (B, N) bool
    pinned_pos: torch.Tensor  # (N, 3) or (B, N, 3) anchor positions for pinned vertices
    mesh: ClothMesh
    material: MaterialParams = field(default_factory=MaterialParams)
    gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0)


def compute_wind_forces(
    V: torch.Tensor,
    Vdot: torch.Tensor,
    faces: torch.Tensor,
    wind_vel: torch.Tensor,
    drag_coeff: float,
    lift_coeff: float,
) -> torch.Tensor:
    """Compute aerodynamic wind drag and lift forces per vertex from triangle normals.

    Args:
        V: Vertex positions ``(B, N, 3)``.
        Vdot: Vertex velocities ``(B, N, 3)``.
        faces: Triangle indices ``(F, 3)``.
        wind_vel: Wind velocity ``(B, 3)`` or ``(3,)`` in m/s.
        drag_coeff: Normal aerodynamic drag coefficient.
        lift_coeff: Tangential aerodynamic lift coefficient.

    Returns:
        F_wind: Per-vertex force ``(B, N, 3)`` in Newtons.
    """
    B, N, _ = V.shape
    if wind_vel.ndim == 1:
        w = wind_vel.view(1, 1, 3)
    else:
        w = wind_vel.view(B, 1, 3)

    if (drag_coeff == 0.0 and lift_coeff == 0.0) or (w.abs().max() < 1e-12 and Vdot.abs().max() < 1e-12):
        return torch.zeros_like(V)

    normals, areas = compute_face_normals_and_areas(V, faces)  # (B, F, 3), (B, F)
    v_tri = (Vdot[:, faces[:, 0], :] + Vdot[:, faces[:, 1], :] + Vdot[:, faces[:, 2], :]) / 3.0
    v_rel = w - v_tri  # (B, F, 3)
    speed = torch.linalg.norm(v_rel, dim=-1, keepdim=True)  # (B, F, 1)
    v_dot_n = (v_rel * normals).sum(dim=-1, keepdim=True)  # (B, F, 1)
    # Normal drag proportional to area * |v_rel| * (v_rel . n) * n (sign-consistent for both sides)
    # Plus mild tangential drag along v_rel
    f_tri = areas.unsqueeze(-1) * speed * (drag_coeff * v_dot_n * normals + lift_coeff * v_rel)
    f_vert_share = f_tri / 3.0

    F_wind = torch.zeros_like(V)
    for k in range(3):
        idx = faces[:, k].view(1, -1, 1).expand(B, -1, 3)
        F_wind.scatter_add_(1, idx, f_vert_share)
    return F_wind


def compute_constraint_residual(
    V: torch.Tensor,
    mesh: ClothMesh,
    collider: Optional[ColliderFrame] = None,
    contact_offset: float = 0.004,
) -> torch.Tensor:
    """Compute RMS physical constraint residual across structural, shear, and SDF constraints.

    Args:
        V: Positions ``(N, 3)`` or ``(B, N, 3)``.
        mesh: ClothMesh topology.
        collider: Optional ColliderFrame.
        contact_offset: Cloth collision thickness (m).

    Returns:
        Scalar or ``(B,)`` RMS constraint residual (dimensionless edge strain + meter penetration).
    """
    unbatched = V.ndim == 2
    V_b = V.unsqueeze(0) if unbatched else V

    # Relative strain on structural + shear edges
    diff = V_b[:, mesh.edges[:, 0], :] - V_b[:, mesh.edges[:, 1], :]
    lengths = torch.linalg.norm(diff, dim=-1)
    rest = mesh.edge_rest_len.to(device=V_b.device, dtype=V_b.dtype).unsqueeze(0)
    strain = (lengths - rest) / rest.clamp(min=1e-9)
    edge_rms_sq = (strain ** 2).mean(dim=-1)

    if collider is not None:
        sdf, _, _ = evaluate_collider_sdf(V_b, collider)
        pen = torch.relu(contact_offset - sdf)
        pen_rms_sq = (pen ** 2).mean(dim=-1)
    else:
        pen_rms_sq = torch.zeros_like(edge_rms_sq)

    res = torch.sqrt(edge_rms_sq + pen_rms_sq + 1e-16)
    return res[0] if unbatched else res


def compute_energies(
    V: torch.Tensor,
    Vdot: torch.Tensor,
    mesh: ClothMesh,
    material: MaterialParams,
    gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0),
) -> Dict[str, torch.Tensor]:
    """Compute physical kinetic, gravitational potential, and elastic strain energies (Joules)."""
    unbatched = V.ndim == 2
    V_b = V.unsqueeze(0) if unbatched else V
    Vd_b = Vdot.unsqueeze(0) if unbatched else Vdot
    dev, dt = V_b.device, V_b.dtype

    masses = mesh.masses(material.area_density).to(device=dev, dtype=dt).unsqueeze(0)  # (1, N)
    g_vec = torch.tensor(gravity, device=dev, dtype=dt).view(1, 1, 3)

    ke = 0.5 * (masses * (Vd_b ** 2).sum(dim=-1)).sum(dim=-1)
    pe = -(masses * (V_b * g_vec).sum(dim=-1)).sum(dim=-1)

    def _edge_energy(edges: torch.Tensor, rest_len: torch.Tensor, compliance: float) -> torch.Tensor:
        if edges.numel() == 0 or compliance <= 0.0:
            return torch.zeros(V_b.shape[0], device=dev, dtype=dt)
        d = torch.linalg.norm(V_b[:, edges[:, 0], :] - V_b[:, edges[:, 1], :], dim=-1)
        c = d - rest_len.to(device=dev, dtype=dt).unsqueeze(0)
        return 0.5 * (c ** 2).sum(dim=-1) / float(compliance)

    e_stretch = _edge_energy(mesh.struct_edges, mesh.struct_rest_len, material.stretch_compliance)
    e_shear = _edge_energy(mesh.shear_edges, mesh.shear_rest_len, material.shear_compliance)
    e_bend = _edge_energy(mesh.bend_edges, mesh.bend_rest_len, material.bend_compliance)
    total = ke + pe + e_stretch + e_shear + e_bend

    out = {
        "kinetic": ke,
        "potential": pe,
        "elastic_stretch": e_stretch,
        "elastic_shear": e_shear,
        "elastic_bend": e_bend,
        "total": total,
    }
    return {k: (v[0] if unbatched else v) for k, v in out.items()}


def _xpbd_distance_sweep(
    V: torch.Tensor,
    inv_mass: torch.Tensor,
    mesh: ClothMesh,
    lambdas: list[torch.Tensor],
    alpha_map: Dict[str, float],
) -> torch.Tensor:
    """Execute one full 12-color vertex-disjoint Gauss-Seidel XPBD distance sweep.

    Mutates ``V`` and ``lambdas`` in place for maximum efficiency (no write hazards because
    each color batch has strictly vertex-disjoint constraint pairs).
    """
    for idx_b, batch in enumerate(mesh.color_batches):
        alpha_base = alpha_map[batch.kind]
        i = batch.i
        j = batch.j
        pi = V[:, i, :]  # (B, M, 3)
        pj = V[:, j, :]
        wi = inv_mass[:, i]  # (B, M)
        wj = inv_mass[:, j]
        w_sum = wi + wj

        diff = pi - pj
        dist = torch.linalg.norm(diff, dim=-1)  # (B, M)
        rest = batch.rest_len.unsqueeze(0)  # (1, M)
        c = dist - rest

        # Effective compliance scaled inversely by stiffness_scale
        alpha_tilde = alpha_base / batch.stiffness_scale.unsqueeze(0)
        denom = w_sum + alpha_tilde
        lam = lambdas[idx_b]
        d_lam = torch.where(
            (w_sum > 0.0) & (dist > 1e-12),
            (-c - alpha_tilde * lam) / denom.clamp(min=1e-12),
            torch.zeros_like(c),
        )
        lambdas[idx_b] = lam + d_lam

        n_dir = diff / dist.clamp(min=1e-12).unsqueeze(-1)
        corr = d_lam.unsqueeze(-1) * n_dir
        V[:, i, :] = pi + wi.unsqueeze(-1) * corr
        V[:, j, :] = pj - wj.unsqueeze(-1) * corr
    return V


def step_authoritative(
    state: ClothState,
    collider: Optional[ColliderFrame | ColliderTrajectory] = None,
    wind_vel: Optional[torch.Tensor] = None,
    dt: float = 1.0 / 60.0,
    n_substeps: int = 8,
    n_iters: int = 10,
    t_start: float = 0.0,
    init_pos: Optional[torch.Tensor] = None,
    tol: Optional[float] = None,
    synchronize: bool = False,
    use_c_kernel: bool = True,
) -> Tuple[ClothState, Dict[str, object]]:
    """Advance cloth state by one frame ``dt`` using authoritative substepped XPBD.

    Args:
        state: Current ClothState (unbatched ``(N, 3)`` or batched ``(B, N, 3)``).
        collider: Static ColliderFrame, ColliderTrajectory (evaluated per substep), or None.
        wind_vel: Wind velocity ``(3,)`` or ``(B, 3)`` in m/s (or None).
        dt: Frame duration (s).
        n_substeps: Substeps per frame.
        n_iters: XPBD Gauss-Seidel sweeps per substep.
        t_start: Frame start time (s) for ColliderTrajectory interpolation.
        init_pos: Optional warm-start predicted position ``(N, 3)`` or ``(B, N, 3)`` for Mode C
            (used on single-substep or final-substep warm-start when ``n_substeps == 1`` or
            as linear blend target across substeps).
        tol: Optional early-stopping constraint residual tolerance per substep.
        synchronize: If True and on CUDA, synchronizes CUDA before/after timing.

    Returns:
        next_state: Updated ClothState.
        info: Diagnostics dict containing ``iters_used``, ``constraint_residual``,
            ``contact_mask``, ``sdf_vals``, ``energies``, ``wall_time_ms``.
    """
    unbatched = state.V.ndim == 2
    V = state.V.unsqueeze(0).clone() if unbatched else state.V.clone()
    Vdot = state.Vdot.unsqueeze(0).clone() if unbatched else state.Vdot.clone()
    pinned = state.pinned_mask.unsqueeze(0) if state.pinned_mask.ndim == 1 else state.pinned_mask
    pin_pos = state.pinned_pos.unsqueeze(0) if state.pinned_pos.ndim == 2 else state.pinned_pos

    B, N, _ = V.shape
    dev, dtype = V.device, V.dtype
    mesh = state.mesh
    if mesh.V0.device != dev or mesh.V0.dtype != dtype:
        mesh = mesh.to(device=dev, dtype=dtype)

    if synchronize and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    masses = mesh.masses(state.material.area_density).unsqueeze(0).expand(B, N)  # (B, N)
    inv_mass = torch.where(pinned, torch.zeros_like(masses), 1.0 / masses.clamp(min=1e-12))
    g_vec = torch.tensor(state.gravity, device=dev, dtype=dtype).view(1, 1, 3)

    if wind_vel is None:
        w_vec = torch.zeros((B, 3), device=dev, dtype=dtype)
    else:
        w_vec = torch.as_tensor(wind_vel, device=dev, dtype=dtype)
        if w_vec.ndim == 1:
            w_vec = w_vec.unsqueeze(0).expand(B, 3)

    sub_dt = float(dt) / float(n_substeps)
    inv_sub_dt2 = 1.0 / (sub_dt * sub_dt)
    alpha_map = {
        "struct": state.material.stretch_compliance * inv_sub_dt2,
        "shear": state.material.shear_compliance * inv_sub_dt2,
        "bend": state.material.bend_compliance * inv_sub_dt2,
    }
    damp_factor = float(torch.exp(torch.tensor(-state.material.damping * sub_dt)).item())

    # Optional Mode C warm-start trajectory interpolation across substeps
    V_start = V.clone()
    warm_target = None
    if init_pos is not None:
        warm_target = init_pos.unsqueeze(0).to(device=dev, dtype=dtype) if unbatched else init_pos.to(device=dev, dtype=dtype)

    total_iters_used = 0
    last_contact_mask = torch.zeros((B, N), device=dev, dtype=torch.bool)
    last_sdf = torch.full((B, N), 1e3, device=dev, dtype=dtype)
    col_sub: Optional[ColliderFrame] = None

    clib = _load_xpbd_clib() if (use_c_kernel and dev.type == "cpu" and dtype == torch.float32) else None
    if clib:
        edge_i, edge_j, rest_len_c, alpha_eff_c, m_total = _prepare_flat_constraints(mesh, alpha_map)
        inv_mass_c = inv_mass.contiguous()

    for s in range(n_substeps):
        t_sub = t_start + (s + 1) * sub_dt
        if isinstance(collider, ColliderTrajectory):
            col_sub = collider.at_time(t_sub).to(device=dev, dtype=dtype)
        elif collider is not None:
            col_sub = collider.to(device=dev, dtype=dtype)
        else:
            col_sub = None

        V_prev = V.clone()
        # External forces: gravity + aerodynamic wind drag/lift
        F_wind = compute_wind_forces(
            V, Vdot, mesh.faces, w_vec, state.material.drag_coeff, state.material.lift_coeff
        )
        accel = g_vec + F_wind * inv_mass.unsqueeze(-1)
        Vdot = (Vdot + sub_dt * accel) * damp_factor
        Vdot = torch.where(pinned.unsqueeze(-1), torch.zeros_like(Vdot), Vdot)

        if warm_target is not None:
            # Interpolate warm-start guess to substep (s+1)/n_substeps
            frac = float(s + 1) / float(n_substeps)
            V = (1.0 - frac) * V_start + frac * warm_target
            V = torch.where(pinned.unsqueeze(-1), pin_pos, V)
        else:
            V = V_prev + sub_dt * Vdot
            V = torch.where(pinned.unsqueeze(-1), pin_pos, V)

        # Reset XPBD Lagrange multipliers at start of each substep
        if clib:
            V = V.contiguous()
            lambdas_c = torch.zeros((B, m_total), dtype=torch.float32)
        else:
            lambdas = [
                torch.zeros((B, batch.i.numel()), device=dev, dtype=dtype)
                for batch in mesh.color_batches
            ]

        sub_iters = 0
        for it in range(n_iters):
            if clib:
                clib.xpbd_sweep_f32(
                    V.data_ptr(),
                    inv_mass_c.data_ptr(),
                    lambdas_c.data_ptr(),
                    edge_i.data_ptr(),
                    edge_j.data_ptr(),
                    rest_len_c.data_ptr(),
                    alpha_eff_c.data_ptr(),
                    B,
                    N,
                    m_total,
                )
            else:
                _xpbd_distance_sweep(V, inv_mass, mesh, lambdas, alpha_map)
            if col_sub is not None:
                V, last_contact_mask, last_sdf = project_collider_contacts(
                    V, V_prev, inv_mass, col_sub, sub_dt, contact_offset=state.material.contact_offset
                )
                if clib:
                    V = V.contiguous()
            V = torch.where(pinned.unsqueeze(-1), pin_pos, V)
            if clib:
                V = V.contiguous()
            sub_iters += 1
            if tol is not None and it + 1 < n_iters:
                res = compute_constraint_residual(V, mesh, col_sub, state.material.contact_offset)
                if float(res.max().item()) <= tol:
                    break

        total_iters_used += sub_iters
        # Exact XPBD velocity update
        Vdot = (V - V_prev) / sub_dt
        Vdot = torch.where(pinned.unsqueeze(-1), torch.zeros_like(Vdot), Vdot)

    if col_sub is None:
        last_sdf, _, _ = evaluate_collider_sdf(V, None)
        last_contact_mask = torch.zeros((B, N), device=dev, dtype=torch.bool)

    if synchronize and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    residual = compute_constraint_residual(V, mesh, col_sub, state.material.contact_offset)
    energies = compute_energies(V, Vdot, mesh, state.material, state.gravity)

    next_state = ClothState(
        V=V[0] if unbatched else V,
        Vdot=Vdot[0] if unbatched else Vdot,
        pinned_mask=state.pinned_mask,
        pinned_pos=state.pinned_pos,
        mesh=state.mesh,
        material=state.material,
        gravity=state.gravity,
    )
    info: Dict[str, object] = {
        "iters_used": total_iters_used,
        "constraint_residual": residual[0] if unbatched else residual,
        "contact_mask": last_contact_mask[0] if unbatched else last_contact_mask,
        "sdf_vals": last_sdf[0] if unbatched else last_sdf,
        "energies": {k: (v[0] if unbatched else v) for k, v in energies.items()},
        "wall_time_ms": wall_ms,
    }
    return next_state, info


def predict_vel_gravity(
    V: torch.Tensor,
    Vdot: torch.Tensor,
    pinned_mask: torch.Tensor,
    dt: float,
    gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0),
    pinned_pos: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Explicit constant-velocity + known-gravity numerical predictor respecting pinned boundaries.

    Implements Section 5.4:
        V_base = V_t + dt * Vdot_t + 0.5 * dt^2 * a_known
        Vdot_base = Vdot_t + dt * a_known
    Pinned vertices remain strictly fixed at ``pinned_pos`` (or ``V``) with zero velocity.
    """
    g = torch.tensor(gravity, device=V.device, dtype=V.dtype)
    while g.ndim < V.ndim:
        g = g.unsqueeze(0)
    pin = pinned_mask.unsqueeze(-1).to(device=V.device, dtype=torch.bool)
    anchor = V if pinned_pos is None else pinned_pos.to(device=V.device, dtype=V.dtype)

    V_next = V + dt * Vdot + 0.5 * (dt * dt) * g
    Vdot_next = Vdot + dt * g
    V_next = torch.where(pin, anchor, V_next)
    Vdot_next = torch.where(pin, torch.zeros_like(Vdot_next), Vdot_next)
    return V_next, Vdot_next


def predict_coarse_xpbd(
    state: ClothState,
    collider: Optional[ColliderFrame | ColliderTrajectory] = None,
    wind_vel: Optional[torch.Tensor] = None,
    dt: float = 1.0 / 60.0,
    n_substeps: int = 1,
    n_iters: int = 2,
    t_start: float = 0.0,
    synchronize: bool = False,
) -> Tuple[ClothState, Dict[str, object]]:
    """Low-cost coarse numerical XPBD predictor (reduced substeps & iterations) for E2/E4/H1."""
    return step_authoritative(
        state=state,
        collider=collider,
        wind_vel=wind_vel,
        dt=dt,
        n_substeps=n_substeps,
        n_iters=n_iters,
        t_start=t_start,
        synchronize=synchronize,
    )


def project_constraints(
    V_pred: torch.Tensor,
    V_prev: torch.Tensor,
    mesh: ClothMesh,
    pinned_mask: torch.Tensor,
    pinned_pos: torch.Tensor,
    material: MaterialParams,
    collider: Optional[ColliderFrame],
    dt: float,
    n_iters: int = 2,
    project_strain: bool = True,
    project_contact: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Lightweight inference-time physical constraint projection for E7 / H4.

    Applies pointwise analytical SDF contact push-out, optional lightweight XPBD strain sweeps,
    exact pinned Dirichlet boundary restoration, and consistent velocity update.

    Limitation: pointwise sphere/cylinder SDF projection resolves instantaneous static penetration
    and is NOT general continuous collision detection (CCD) or self-collision handling.
    """
    unbatched = V_pred.ndim == 2
    V = V_pred.unsqueeze(0).clone() if unbatched else V_pred.clone()
    Vp = V_prev.unsqueeze(0) if unbatched else V_prev
    pinned = pinned_mask.unsqueeze(0) if pinned_mask.ndim == 1 else pinned_mask
    pin_pos = pinned_pos.unsqueeze(0) if pinned_pos.ndim == 2 else pinned_pos
    B, N, _ = V.shape
    dev, dtype = V.device, V.dtype
    if mesh.V0.device != dev or mesh.V0.dtype != dtype:
        mesh = mesh.to(device=dev, dtype=dtype)

    masses = mesh.masses(material.area_density).unsqueeze(0).expand(B, N)
    inv_mass = torch.where(pinned, torch.zeros_like(masses), 1.0 / masses.clamp(min=1e-12))
    col_d = collider.to(device=dev, dtype=dtype) if collider is not None else None

    inv_dt2 = 1.0 / (dt * dt)
    alpha_map = {
        "struct": material.stretch_compliance * inv_dt2,
        "shear": material.shear_compliance * inv_dt2,
        "bend": material.bend_compliance * inv_dt2,
    }
    lambdas = [torch.zeros((B, batch.i.numel()), device=dev, dtype=dtype) for batch in mesh.color_batches]

    contact_mask = torch.zeros((B, N), device=dev, dtype=torch.bool)
    sdf_vals = torch.full((B, N), 1e3, device=dev, dtype=dtype)

    for _ in range(max(1, n_iters)):
        if project_strain and n_iters > 0:
            _xpbd_distance_sweep(V, inv_mass, mesh, lambdas, alpha_map)
        if project_contact and col_d is not None:
            V, contact_mask, sdf_vals = project_collider_contacts(
                V, Vp, inv_mass, col_d, dt, contact_offset=material.contact_offset
            )
        V = torch.where(pinned.unsqueeze(-1), pin_pos, V)

    if not (project_contact and col_d is not None):
        sdf_vals, _, _ = evaluate_collider_sdf(V, col_d)

    Vdot = (V - Vp) / dt
    Vdot = torch.where(pinned.unsqueeze(-1), torch.zeros_like(Vdot), Vdot)
    residual = compute_constraint_residual(V, mesh, col_d, material.contact_offset)

    info = {
        "contact_mask": contact_mask[0] if unbatched else contact_mask,
        "sdf_vals": sdf_vals[0] if unbatched else sdf_vals,
        "constraint_residual": residual[0] if unbatched else residual,
    }
    return (V[0] if unbatched else V), (Vdot[0] if unbatched else Vdot), info
