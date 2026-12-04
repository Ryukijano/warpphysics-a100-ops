"""Unit tests for WarpPhysics neural architectures: shapes, parameter budgets, FP32 KL, checkpoints."""

from __future__ import annotations

import torch

from warpphysics.models import (
    ConditionalFlowMatchingTransformer,
    DedicatedResidualLatentTransformer,
    FullSpaceResidualCNN,
    LatentDynamicsTransformer,
    PredictionAwareSpatialVAE,
    SpatialClothAE,
    SpatialClothVAE,
    build_control_vector,
    build_dynamics_conditioning,
    build_spatial_conditioning,
    build_spatial_conditioning_fullres,
    compute_active_units,
    count_parameters,
)


def test_ae_and_vae_shapes_and_param_budget():
    x = torch.randn(4, 6, 32, 32)
    ae = SpatialClothAE()
    vae = SpatialClothVAE()
    pvae = PredictionAwareSpatialVAE()

    out_ae = ae(x)
    assert out_ae["x_hat"].shape == (4, 6, 32, 32)
    assert out_ae["mu"].shape == (4, 16, 8, 8)

    out_vae = vae(x)
    assert out_vae["x_hat"].shape == (4, 6, 32, 32)
    assert out_vae["mu"].shape == (4, 16, 8, 8)
    assert out_vae["logvar"].shape == (4, 16, 8, 8)
    assert out_vae["kl_mean"].dtype == torch.float32
    assert torch.isfinite(out_vae["kl_mean"])

    ctrl = build_control_vector(
        torch.randn(4, 6),
        torch.randn(4, 3),
        torch.randn(4, 3),
        torch.randn(4, 12),
        torch.randn(4, 12),
        torch.tensor([0, 1, 2, 1]),
    )
    mu_next = pvae.predict_next_mu(out_vae["mu"], ctrl)
    assert mu_next.shape == (4, 16, 8, 8)
    # Zero-initialized residual head means initial prediction equals mu_t
    assert torch.allclose(mu_next, out_vae["mu"], atol=1e-6)

    for name, m in [("AE", ae), ("VAE", vae), ("PredVAE", pvae)]:
        n_p = count_parameters(m)
        assert n_p < 5_000_000, f"{name} unexpectedly large: {n_p}"

    act_s, act_c = compute_active_units(torch.randn(32, 16, 8, 8))
    assert act_s == 1024 and act_c == 16


def test_dynamics_transformer_direct_and_residual_modes():
    B = 3
    z_ctx = torch.randn(B, 4, 16, 8, 8)
    z_base = torch.randn(B, 16, 8, 8)
    cond = build_dynamics_conditioning(
        torch.randn(B, 6),
        torch.randn(B, 3),
        torch.randn(B, 3),
        torch.randn(B, 12),
        torch.randn(B, 12),
        torch.tensor([0, 1, 1]),
        torch.tensor([1, 2, 4]),
    )
    scond = build_spatial_conditioning(
        torch.randn(B, 1024, 3),
        torch.zeros(B, 1024, dtype=torch.bool),
        torch.randn(B, 12),
        torch.tensor([0, 1, 1]),
        torch.tensor([float("nan"), 0.0, 0.0]),
    )
    assert cond.shape == (B, 41)
    assert scond.shape == (B, 5, 8, 8)

    m_dir = LatentDynamicsTransformer(mode="direct")
    m_res = LatentDynamicsTransformer(mode="residual")
    assert count_parameters(m_dir) < 5_000_000
    assert count_parameters(m_res) < 5_000_000

    zd, rd = m_dir(z_ctx, cond, scond)
    zr, rr = m_res(z_ctx, cond, scond, z_base=z_base)
    assert zd.shape == (B, 16, 8, 8) and rd.shape == (B, 16, 8, 8)
    assert zr.shape == (B, 16, 8, 8) and rr.shape == (B, 16, 8, 8)
    # Zero-initialized residual head starts exactly at z_base
    assert torch.allclose(zr, z_base, atol=1e-6)


def test_flow_matching_transformer_and_checkpoint_roundtrip(tmp_path):
    B = 2
    z_ctx = torch.randn(B, 4, 16, 8, 8)
    z_base = torch.randn(B, 16, 8, 8)
    r_tau = torch.randn(B, 16, 8, 8)
    tau = torch.rand(B)
    cond = torch.randn(B, 41)
    scond = torch.randn(B, 5, 8, 8)

    fm = ConditionalFlowMatchingTransformer()
    assert count_parameters(fm) < 6_000_000
    v_pred = fm(r_tau, tau, z_ctx, z_base, cond, scond)
    assert v_pred.shape == (B, 16, 8, 8)

    samples = fm.sample_residuals(z_ctx, z_base, cond, scond, nfe_steps=4, num_samples=5)
    assert samples.shape == (5, B, 16, 8, 8)
    assert torch.isfinite(samples).all()

    ckpt = tmp_path / "fm.pt"
    torch.save(fm.state_dict(), ckpt)
    fm2 = ConditionalFlowMatchingTransformer()
    fm2.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    fm.eval()
    fm2.eval()
    with torch.no_grad():
        assert torch.allclose(
            fm(r_tau, tau, z_ctx, z_base, cond, scond),
            fm2(r_tau, tau, z_ctx, z_base, cond, scond),
            atol=1e-6,
        )


def test_phase2_d0_cnn_and_d3_dedicated_residual_transformer():
    B = 2
    x_ctx = torch.randn(B, 4, 6, 32, 32)
    x_base = torch.randn(B, 6, 32, 32)
    cond = torch.randn(B, 41)
    scond32 = build_spatial_conditioning_fullres(
        torch.randn(B, 1024, 3),
        torch.zeros(B, 1024, dtype=torch.bool),
        torch.randn(B, 12),
        torch.tensor([0, 1]),
        torch.tensor([float("nan"), 0.0]),
    )
    assert scond32.shape == (B, 5, 32, 32)

    d0 = FullSpaceResidualCNN()
    assert count_parameters(d0) < 6_000_000
    r_d0 = d0(x_ctx, x_base, scond32, cond)
    assert r_d0.shape == (B, 6, 32, 32)
    assert torch.allclose(r_d0, torch.zeros_like(r_d0), atol=1e-6)

    for res_ch in (8, 16):
        d3 = DedicatedResidualLatentTransformer(abs_latent_ch=16, res_latent_ch=res_ch)
        assert count_parameters(d3) < 6_000_000
        z_abs_ctx = torch.randn(B, 4, 16, 8, 8)
        z_res_ctx = torch.randn(B, 3, res_ch, 8, 8)
        z_abs_base = torch.randn(B, 16, 8, 8)
        scond8 = torch.randn(B, 5, 8, 8)
        z_res_out = d3(z_abs_ctx, z_res_ctx, z_abs_base, cond, scond8)
        assert z_res_out.shape == (B, res_ch, 8, 8)
        assert torch.allclose(z_res_out, torch.zeros_like(z_res_out), atol=1e-6)
