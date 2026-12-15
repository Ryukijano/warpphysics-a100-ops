"""Tests (a)-(d) of isambard/DESIGN_2026-12-15_physics_check.md for isambard/physics_check.py."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "isambard"))
sys.path.insert(0, str(REPO / "scripts"))
pc = pytest.importorskip("physics_check")
gen = pytest.importorskip("run_e0_convergence_and_dataset")

from warpphysics.physics.cloth_solver import ClothState, MaterialParams, step_authoritative  # noqa: E402
from warpphysics.physics.mesh import build_cloth_mesh  # noqa: E402


# (a) Floor -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("regime", ["smooth_no_contact", "moving_sphere"])
def test_a_floor_is_zero_with_the_generator_material(regime):
    """Restarting the solver from a stored state with the generator's own objects reproduces the next frame."""
    T = 8
    seed = 31337
    rec = gen._simulate_single((seed, regime, 32, 32, T, None, pc.N_SUBSTEPS, pc.N_ITERS))
    cfg = gen._sample_scenario(seed=seed, regime=regime, H=32, W=32, T=T, ood_kind=None)
    mesh, mat = cfg["mesh"], cfg["material"]
    for t in range(2, T - 1):
        st = ClothState(V=rec["V"][t].clone(), Vdot=rec["Vdot"][t].clone(), pinned_mask=cfg["pinned_mask"],
                        pinned_pos=mesh.V0.clone(), mesh=mesh, material=mat)
        nxt, _ = step_authoritative(st, collider=cfg["collider_traj"], wind_vel=cfg["wind"][t], dt=gen.DT,
                                    n_substeps=pc.N_SUBSTEPS, n_iters=pc.N_ITERS, t_start=t * gen.DT)
        err_mm = float((nxt.V - rec["V"][t + 1]).abs().max()) * 1000.0
        assert err_mm < 1e-6, f"t={t}: unrounded restart differs by {err_mm} mm"


def test_a_reconstructed_floor_is_finite_and_reported():
    """The eval's reconstruction (material_from_vec, rebuilt mesh, contact_offset 0.004) through solver_step_batch."""
    T = 8
    rec = gen._simulate_single((4242, "moving_sphere", 32, 32, T, None, pc.N_SUBSTEPS, pc.N_ITERS))
    data = gen._pack_split([rec], 32, 32)
    tp = pc.build_traj_physics(data, 0)
    V, Vd = data["V"][0], data["Vdot"][0]
    for t in range(2, T - 1):
        nV, _ = pc.solver_step_batch(tp, V[t].unsqueeze(0), Vd[t].unsqueeze(0), t)
        floor = float(pc.unpinned_rms(nV, V[t + 1].unsqueeze(0), tp["free"])[0])
        assert floor == floor and floor < 1.0, f"t={t}: reconstructed floor {floor} mm"
        print(f"reconstructed floor t={t}: {floor} mm")


def test_a_batched_step_equals_unbatched():
    """solver_step_batch on a batch gives each element's unbatched result (the batch rows are independent)."""
    T = 6
    rec = gen._simulate_single((777, "static_sphere", 32, 32, T, None, pc.N_SUBSTEPS, pc.N_ITERS))
    data = gen._pack_split([rec], 32, 32)
    tp = pc.build_traj_physics(data, 0)
    t = 3
    V0, Vd0 = data["V"][0, t], data["Vdot"][0, t]
    g = torch.Generator().manual_seed(0)
    V1 = V0 + 1e-3 * torch.randn(V0.shape, generator=g) * tp["free"].unsqueeze(-1)
    bV, bVd = pc.solver_step_batch(tp, torch.stack([V0, V1]), torch.stack([Vd0, Vd0]), t)
    for i, v in enumerate((V0, V1)):
        uV, uVd = pc.solver_step_batch(tp, v.unsqueeze(0), Vd0.unsqueeze(0), t)
        assert torch.allclose(bV[i], uV[0], atol=1e-7, rtol=0), i
        assert torch.allclose(bVd[i], uVd[0], atol=1e-5, rtol=0), i


# (b) Implicit-Euler gradient ---------------------------------------------------------------------------


def _small_problem(dtype=torch.float64):
    mesh = build_cloth_mesh(H=5, W=6, orientation="vertical", dtype=dtype)
    mat = MaterialParams(stretch_compliance=2e-4, shear_compliance=5e-4, bend_compliance=3e-2, area_density=0.3,
                         drag_coeff=0.1, lift_coeff=0.025)
    g = torch.Generator().manual_seed(1)
    N = mesh.num_vertices
    x_t = mesh.V0.unsqueeze(0) + 0.01 * torch.randn((1, N, 3), generator=g, dtype=dtype)
    v_t = 0.3 * torch.randn((1, N, 3), generator=g, dtype=dtype)
    x = x_t + 0.005 * torch.randn((1, N, 3), generator=g, dtype=dtype)
    wind = torch.tensor([[0.5, 0.0, -1.0]], dtype=dtype)
    masses = mesh.masses(mat.area_density).to(dtype)
    return mesh, mat, x_t, v_t, x, wind, masses


def test_b_gradient_matches_autograd():
    mesh, mat, x_t, v_t, x, wind, masses = _small_problem()
    h = 1.0 / 60.0
    xt = pc.ie_x_tilde(x_t, v_t, wind, masses, mesh, mat, h)
    xr = x.clone().requires_grad_(True)
    pc.ie_energy(xr, xt, masses, mesh, mat, h).sum().backward()
    g = pc.ie_grad(x, xt, masses, mesh, mat, h)
    assert torch.allclose(g, xr.grad, rtol=1e-9, atol=1e-9 * float(xr.grad.abs().max()))


def test_b_gradient_matches_central_difference():
    mesh, mat, x_t, v_t, x, wind, masses = _small_problem()
    h = 1.0 / 60.0
    xt = pc.ie_x_tilde(x_t, v_t, wind, masses, mesh, mat, h)
    g = pc.ie_grad(x, xt, masses, mesh, mat, h)
    eps = 1e-7
    for (i, c) in [(0, 0), (7, 1), (13, 2), (22, 0), (29, 1)]:
        xp, xm = x.clone(), x.clone()
        xp[0, i, c] += eps
        xm[0, i, c] -= eps
        fd = float(pc.ie_energy(xp, xt, masses, mesh, mat, h) - pc.ie_energy(xm, xt, masses, mesh, mat, h)) / (2 * eps)
        assert abs(fd - float(g[0, i, c])) <= 1e-5 * max(1.0, abs(fd)), (i, c, fd, float(g[0, i, c]))


# (c) Pinned vertices -----------------------------------------------------------------------------------


def test_c_pinned_vertices_are_excluded():
    mesh, mat, x_t, v_t, x, wind, masses = _small_problem(torch.float32)
    N = mesh.num_vertices
    pinned = torch.zeros(N, dtype=torch.bool)
    pinned[:3] = True
    free = ~pinned
    a = x.clone()
    b = x.clone()
    b[0, :3] += 0.5  # change pinned vertices only
    assert float(pc.unpinned_rms(a, b, free)[0]) == 0.0
    sdf = torch.full((1, N), 1.0)
    r_a = pc.m2_residual(x_t, v_t, a, wind, masses, mesh, mat, 1 / 60, free, sdf)
    # Moving a pinned vertex changes the elastic forces on its free neighbours, so compare the pinned rows
    # directly: the mask must drop them from the mean.
    xt = pc.ie_x_tilde(x_t, v_t, wind, masses, mesh, mat, 1 / 60)
    acc = torch.linalg.norm(pc.ie_grad(a, xt, masses, mesh, mat, 1 / 60), dim=-1) / masses.view(1, -1)
    assert torch.isclose(r_a[0], acc[0, free].mean(), rtol=1e-6)
    all_pinned = torch.zeros(N, dtype=torch.bool)
    assert torch.isnan(pc.m2_residual(x_t, v_t, a, wind, masses, mesh, mat, 1 / 60, all_pinned, sdf)[0])


def test_c_contact_vertices_are_excluded_from_m2():
    mesh, mat, x_t, v_t, x, wind, masses = _small_problem(torch.float32)
    N = mesh.num_vertices
    free = torch.ones(N, dtype=torch.bool)
    sdf = torch.full((1, N), 1.0)
    sdf[0, :5] = mat.contact_offset  # inside the contact band
    xt = pc.ie_x_tilde(x_t, v_t, wind, masses, mesh, mat, 1 / 60)
    acc = torch.linalg.norm(pc.ie_grad(x, xt, masses, mesh, mat, 1 / 60), dim=-1) / masses.view(1, -1)
    r = pc.m2_residual(x_t, v_t, x, wind, masses, mesh, mat, 1 / 60, free, sdf)
    assert torch.isclose(r[0], acc[0, 5:].mean(), rtol=1e-6)


# (d) Buckets -------------------------------------------------------------------------------------------


def _eval_rule(hc, t0, t_cur):
    """The rule as written in evaluate_neural_on_split (copied; the source check below keeps it in sync)."""
    win_c = hc[t0 : t_cur + 1]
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


def test_d_bucket_rule_is_the_evals():
    import run_phase2_dynamics_big2 as big2

    body = inspect.getsource(pc.window_buckets).split('"""')[-1]
    lines = [ln.strip() for ln in body.strip().splitlines() if ln.strip() and not ln.strip().startswith("return")]
    for fn in (big2.evaluate_neural_on_split, big2.evaluate_numerical_baselines_exact):
        src = [ln.strip() for ln in inspect.getsource(fn).splitlines()]
        for ln in lines:
            assert ln in src, f"{fn.__name__} has no line {ln!r}"


def test_d_bucket_examples():
    def hc(s):
        return torch.tensor([c == "1" for c in s])

    assert pc.window_buckets(hc("0000"), 0, 3) == ["all", "non_contact"]
    assert pc.window_buckets(hc("1000"), 0, 3) == ["all", "non_contact", "contact_separation", "contact_transition"]
    assert pc.window_buckets(hc("0011"), 0, 3) == ["all", "contact", "contact_onset", "contact_transition"]
    assert pc.window_buckets(hc("1111"), 0, 3) == ["all", "contact"]
    assert pc.window_buckets(hc("01100"), 0, 4) == [
        "all", "contact", "contact_onset", "contact_separation", "contact_transition"]
    g = torch.Generator().manual_seed(3)
    for _ in range(200):
        s = torch.rand(40, generator=g) < 0.3
        t0 = int(torch.randint(0, 6, (1,), generator=g))
        t_cur = t0 + int(torch.randint(1, 33, (1,), generator=g))
        assert pc.window_buckets(s, t0, t_cur) == _eval_rule(s, t0, t_cur)
