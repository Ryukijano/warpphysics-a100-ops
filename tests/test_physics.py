"""Automated verification suite for WarpPhysics physics engine, metrics, and dataset integrity."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch

from warpphysics.physics.mesh import build_cloth_mesh, compute_vertex_normals
from warpphysics.physics.colliders import (
    COLLIDER_CYLINDER,
    COLLIDER_PLANE,
    COLLIDER_SPHERE,
    ColliderFrame,
    evaluate_collider_sdf,
    project_collider_contacts,
)
from warpphysics.physics.cloth_solver import (
    ClothState,
    MaterialParams,
    compute_energies,
    predict_coarse_xpbd,
    predict_vel_gravity,
    project_constraints,
    step_authoritative,
)
from warpphysics.metrics import (
    compute_frame_metrics,
    compute_frequency_band_rmse_mm,
    compute_probabilistic_metrics,
)
from warpphysics.data.dataset import grid_to_states, load_split, states_to_grid


def test_mesh_topology_and_graph_coloring_disjointness():
    mesh = build_cloth_mesh(H=32, W=32, width=1.0, height=1.0)
    assert mesh.num_vertices == 1024
    assert mesh.num_faces == 31 * 31 * 2
    assert abs(float(mesh.dual_areas.sum().item()) - 1.0) < 1e-5
    # Verify every color batch is strictly vertex-disjoint (no write hazards)
    for batch in mesh.color_batches:
        verts = torch.cat([batch.i, batch.j])
        assert verts.numel() == torch.unique(verts).numel(), f"Overlap in color batch {batch.color_id}"
    # Verify resolution-invariant total mass
    mesh64 = build_cloth_mesh(H=64, W=64, width=1.0, height=1.0)
    assert abs(float(mesh64.masses(0.25).sum().item()) - 0.25) < 1e-5


def test_rest_equilibrium_zero_gravity():
    mesh = build_cloth_mesh(H=16, W=16)
    pinned = torch.zeros(mesh.num_vertices, dtype=torch.bool)
    pinned[0] = True
    pinned[15] = True
    state = ClothState(
        V=mesh.V0.clone(),
        Vdot=torch.zeros_like(mesh.V0),
        pinned_mask=pinned,
        pinned_pos=mesh.V0.clone(),
        mesh=mesh,
        material=MaterialParams(),
        gravity=(0.0, 0.0, 0.0),
    )
    for _ in range(10):
        state, _ = step_authoritative(state, dt=1.0 / 60.0, n_substeps=4, n_iters=6)
    drift = float(torch.linalg.norm(state.V - mesh.V0, dim=-1).max().item())
    assert drift < 1e-6


def test_free_fall_kinematics():
    mesh = build_cloth_mesh(H=16, W=16, center=(0.0, 2.0, 0.0), dtype=torch.float64)
    pinned = torch.zeros(mesh.num_vertices, dtype=torch.bool)
    mat = MaterialParams(damping=0.0, drag_coeff=0.0, lift_coeff=0.0)
    state = ClothState(
        V=mesh.V0.clone(),
        Vdot=torch.zeros_like(mesh.V0),
        pinned_mask=pinned,
        pinned_pos=mesh.V0.clone(),
        mesh=mesh,
        material=mat,
        gravity=(0.0, -9.81, 0.0),
    )
    dt = 1.0 / 60.0
    steps = 30  # 0.5 s
    for _ in range(steps):
        state, _ = step_authoritative(state, dt=dt, n_substeps=8, n_iters=6)
    t = steps * dt
    sub_dt = dt / 8.0
    # Exact Macklin et al. (2016) semi-implicit Euler free-fall displacement: -0.5 * g * t * (t + sub_dt)
    expected_semi_implicit = -0.5 * 9.81 * t * (t + sub_dt)
    actual_dy = float((state.V[:, 1] - mesh.V0[:, 1]).mean().item())
    assert abs(actual_dy - expected_semi_implicit) < 1e-9
    # Continuous-time limit error is bounded by O(sub_dt) = 0.5 * g * t * sub_dt (~5.1 mm at sub_dt=1/480)
    expected_cont = -0.5 * 9.81 * t * t
    assert abs(actual_dy - expected_cont) < 6e-3
    # Internal flat shape preserved in free fall
    y_spread = float((state.V[:, 1] - state.V[:, 1].mean()).abs().max().item())
    assert y_spread < 1e-6


def test_pinned_boundary_zero_drift():
    mesh = build_cloth_mesh(H=16, W=16, orientation="vertical", center=(0.0, 1.2, 0.0))
    pinned = torch.zeros(mesh.num_vertices, dtype=torch.bool)
    pinned[0] = True
    pinned[15] = True
    state = ClothState(
        V=mesh.V0.clone(),
        Vdot=torch.zeros_like(mesh.V0),
        pinned_mask=pinned,
        pinned_pos=mesh.V0.clone(),
        mesh=mesh,
        material=MaterialParams(),
    )
    wind = torch.tensor([3.0, 0.0, 2.0])
    for _ in range(25):
        state, _ = step_authoritative(state, wind_vel=wind, dt=1.0 / 60.0, n_substeps=6, n_iters=8)
    pin_drift = float(torch.linalg.norm(state.V[pinned] - mesh.V0[pinned], dim=-1).max().item())
    pin_vel = float(torch.linalg.norm(state.Vdot[pinned], dim=-1).max().item())
    assert pin_drift == 0.0
    assert pin_vel == 0.0


def test_sphere_cylinder_and_plane_sdf_penetration():
    mesh = build_cloth_mesh(H=16, W=16, orientation="horizontal", center=(0.0, 0.85, 0.0))
    pinned = torch.zeros(mesh.num_vertices, dtype=torch.bool)
    mat = MaterialParams(stretch_compliance=1e-4, bend_compliance=5e-2, damping=1.0, contact_offset=0.004)

    for ctype, kwargs in [
        (COLLIDER_SPHERE, dict(center=[0.0, 0.45, 0.0], radius=0.22, ground_y=0.0)),
        (COLLIDER_CYLINDER, dict(center=[0.0, 0.45, 0.0], radius=0.18, axis=[1.0, 0.0, 0.0], half_length=0.8, ground_y=0.0)),
        (COLLIDER_PLANE, dict(ground_y=0.3)),
    ]:
        col = ColliderFrame(collider_type=ctype, friction=0.35, **kwargs)
        state = ClothState(
            V=mesh.V0.clone(),
            Vdot=torch.zeros_like(mesh.V0),
            pinned_mask=pinned,
            pinned_pos=mesh.V0.clone(),
            mesh=mesh,
            material=mat,
        )
        max_pen_mm = 0.0
        for _ in range(45):
            state, info = step_authoritative(state, collider=col, dt=1.0 / 60.0, n_substeps=6, n_iters=8)
            sdf, _, _ = evaluate_collider_sdf(state.V, col)
            max_pen_mm = max(max_pen_mm, float(torch.relu(-sdf).max().item() * 1000.0))
        assert max_pen_mm < 1.0, f"Collider {ctype} exceeded 1mm penetration: {max_pen_mm:.3f} mm"


def test_energy_dissipation_under_damping():
    mesh = build_cloth_mesh(H=16, W=16, orientation="vertical", center=(0.0, 1.5, 0.0))
    pinned = torch.zeros(mesh.num_vertices, dtype=torch.bool)
    pinned[:16] = True  # pin top edge
    V0 = mesh.V0.clone()
    # Give initial horizontal kick velocity
    Vdot0 = torch.zeros_like(V0)
    Vdot0[~pinned, 2] = 2.0
    mat = MaterialParams(damping=2.0, drag_coeff=0.0, lift_coeff=0.0)
    state = ClothState(V=V0, Vdot=Vdot0, pinned_mask=pinned, pinned_pos=V0.clone(), mesh=mesh, material=mat)
    e0 = float(compute_energies(state.V, state.Vdot, mesh, mat)["total"].item())
    for _ in range(40):
        state, _ = step_authoritative(state, dt=1.0 / 60.0, n_substeps=6, n_iters=8)
    e1 = float(compute_energies(state.V, state.Vdot, mesh, mat)["total"].item())
    assert e1 < e0, f"Expected damped total energy to decrease: e0={e0:.4f}, e1={e1:.4f}"


def test_numerical_extrapolation_and_constraint_projection():
    mesh = build_cloth_mesh(H=16, W=16, center=(0.0, 0.65, 0.0))
    pinned = torch.zeros(mesh.num_vertices, dtype=torch.bool)
    pinned[0] = True
    V0 = mesh.V0.clone()
    Vd0 = torch.zeros_like(V0)
    V_ext, Vd_ext = predict_vel_gravity(V0, Vd0, pinned, dt=1.0 / 60.0)
    assert torch.allclose(V_ext[pinned], V0[pinned])
    assert torch.allclose(Vd_ext[pinned], torch.zeros_like(Vd_ext[pinned]))
    # Push cloth artificially inside sphere and confirm project_constraints resolves penetration
    col = ColliderFrame(collider_type=COLLIDER_SPHERE, center=[0.0, 0.55, 0.0], radius=0.25)
    V_bad = V0.clone()
    V_bad[:, 1] -= 0.15
    V_corr, Vd_corr, _ = project_constraints(
        V_bad, V0, mesh, pinned, V0, MaterialParams(), col, dt=1.0 / 60.0, n_iters=3
    )
    sdf, _, _ = evaluate_collider_sdf(V_corr, col)
    assert float(torch.relu(-sdf[~pinned]).max().item() * 1000.0) < 0.5
    assert torch.allclose(V_corr[pinned], V0[pinned])


def test_grid_roundtrip_and_metrics():
    mesh = build_cloth_mesh(H=32, W=32)
    V = mesh.V0 + 0.02 * torch.randn_like(mesh.V0)
    Vd = 0.5 * torch.randn_like(mesh.V0)
    grid = states_to_grid(V, mesh.V0, Vd, 32, 32)
    assert grid.shape == (6, 32, 32)
    V_rec, Vd_rec = grid_to_states(grid, mesh.V0)
    assert torch.allclose(V_rec, V, atol=1e-6)
    assert torch.allclose(Vd_rec, Vd, atol=1e-6)

    m = compute_frame_metrics(V + 0.005, V, mesh, Vd, Vd)
    assert abs(m["pos_rmse_mm"] - (0.005 * (3 ** 0.5) * 1000.0)) < 1e-2
    assert m["p95_pos_err_mm"] > 0.0

    samples = V.unsqueeze(0) + 0.01 * torch.randn(8, 1, 1024, 3)
    pm = compute_probabilistic_metrics(samples, V.unsqueeze(0))
    assert pm["energy_score_mm"] >= 0.0
    assert 0.0 <= pm["cov90_pct"] <= 100.0


def test_deterministic_seed_and_batched_parity():
    mesh = build_cloth_mesh(H=16, W=16, center=(0.0, 0.85, 0.0))
    pinned = torch.zeros(mesh.num_vertices, dtype=torch.bool)
    pinned[0] = True
    col = ColliderFrame(collider_type=COLLIDER_SPHERE, center=[0.0, 0.5, 0.0], radius=0.2)
    s1 = ClothState(mesh.V0.clone(), torch.zeros_like(mesh.V0), pinned, mesh.V0.clone(), mesh, MaterialParams())
    sb = ClothState(
        mesh.V0.unsqueeze(0).repeat(2, 1, 1),
        torch.zeros(2, mesh.num_vertices, 3),
        pinned.unsqueeze(0).repeat(2, 1),
        mesh.V0.unsqueeze(0).repeat(2, 1, 1),
        mesh,
        MaterialParams(),
    )
    for _ in range(10):
        s1, _ = step_authoritative(s1, collider=col, dt=1.0 / 60.0, n_substeps=4, n_iters=6)
        sb, _ = step_authoritative(sb, collider=col, dt=1.0 / 60.0, n_substeps=4, n_iters=6)
    assert torch.allclose(s1.V, sb.V[0], atol=1e-6)
    assert torch.allclose(sb.V[0], sb.V[1], atol=1e-7)


def test_c_kernel_matches_pytorch_reference():
    # Without a loadable kernel both paths run the PyTorch sweep and the test would pass trivially.
    import warnings

    from warpphysics.physics.cloth_solver import _load_xpbd_clib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if not _load_xpbd_clib():
            pytest.skip("XPBD C kernel not built for this host (scripts/build_xpbd.sh)")
    mesh = build_cloth_mesh(H=16, W=16, center=(0.0, 0.85, 0.0))
    pinned = torch.zeros(mesh.num_vertices, dtype=torch.bool)
    pinned[0] = True
    col = ColliderFrame(collider_type=COLLIDER_SPHERE, center=[0.0, 0.5, 0.0], radius=0.2)
    sc = ClothState(mesh.V0.clone(), torch.zeros_like(mesh.V0), pinned, mesh.V0.clone(), mesh, MaterialParams())
    sp = ClothState(mesh.V0.clone(), torch.zeros_like(mesh.V0), pinned, mesh.V0.clone(), mesh, MaterialParams())
    for step_idx in range(15):
        sc, _ = step_authoritative(sc, collider=col, dt=1.0 / 60.0, n_substeps=4, n_iters=6, use_c_kernel=True)
        sp, _ = step_authoritative(sp, collider=col, dt=1.0 / 60.0, n_substeps=4, n_iters=6, use_c_kernel=False)
        if step_idx == 0:
            diff1 = float(torch.linalg.norm(sc.V - sp.V, dim=-1).max().item())
            assert diff1 < 1e-5, f"Single-frame C-vs-PyTorch diff too large: {diff1}"
    diff = float(torch.linalg.norm(sc.V - sp.V, dim=-1).max().item())
    assert diff < 2e-4, f"15-frame C kernel diverged from PyTorch reference: max diff = {diff}"


def test_dataset_split_leakage_when_generated():
    data_dir = Path("data/cloth_v1")
    if not (data_dir / "train.pt").exists():
        pytest.skip("data/cloth_v1 not yet generated")
    splits = {}
    for name in ["train", "val", "test_id", "test_ood"]:
        d = load_split(data_dir, name)
        splits[name] = set(int(x) for x in d["seeds"].tolist())
        assert not torch.isnan(d["V"]).any(), f"NaN in {name} V"
        assert not torch.isnan(d["Vdot"]).any(), f"NaN in {name} Vdot"
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = splits[names[i]].intersection(splits[names[j]])
            assert len(overlap) == 0, f"Seed leakage between {names[i]} and {names[j]}: {overlap}"
