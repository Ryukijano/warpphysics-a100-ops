"""Phase 2 Residual Architectures: D0 Full-Space Residual CNN & D3 Dedicated Residual Latent Transformer.

Implements WarpPhysics Phase 2 Section 2:
- D0 (FullSpaceResidualCNN): Operates directly on [32, 32] grid with zero latent bottleneck,
  predicting normalized physical correction over velocity+gravity extrapolation.
- D3 (DedicatedResidualLatentTransformer): Predicts latent code z_res ([C_res, 8, 8]) of the
  missing numerical residual, decoded exclusively by a dedicated Residual VAE (R4) and added
  to velocity+gravity prediction. Conditioned strictly causally on observed absolute history,
  previous predicted residual latents, material params, wind, and known future collider commands.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from warpphysics.models.dynamics import CausalControlEncoder, ContextEncoderBlock, TransformerBlock
from warpphysics.models.vae import ResBlock2D


class FiLMResBlock2D(nn.Module):
    """2D Residual block with FiLM global conditioning from causal physical controls."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.film = nn.Linear(cond_dim, out_ch * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class FullSpaceResidualCNN(nn.Module):
    """D0: Full-resolution 32x32 U-Net Residual CNN (no latent bottleneck).

    Inputs:
      - ``x_ctx``: ``(B, C, 6, 32, 32)`` normalized absolute physical history (C=4)
      - ``x_base``: ``(B, 6, 32, 32)`` normalized velocity+gravity prediction
      - ``spatial_cond_32``: ``(B, 5, 32, 32)`` causal [pinned, SDF(V_base), rel_collider_vec]
      - ``cond_vec``: ``(B, 41)`` global causal controls
    Output:
      - ``r_norm_pred``: ``(B, 6, 32, 32)`` predicted residual in residual-normalized units
        (zero-initialized head so training starts cleanly at exact velocity+gravity prediction).
    """

    def __init__(
        self,
        context_frames: int = 4,
        spatial_cond_ch: int = 5,
        cond_dim: int = 41,
        base_ch: int = 64,
        d_cond: int = 128,
    ) -> None:
        super().__init__()
        in_ch = context_frames * 6 + 6 + spatial_cond_ch
        self.cond_enc = nn.Sequential(
            nn.Linear(cond_dim, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
            nn.SiLU(),
        )
        self.stem = nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1)
        # 32x32
        self.enc0 = FiLMResBlock2D(base_ch, base_ch, d_cond)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1)  # 16x16
        self.enc1 = FiLMResBlock2D(base_ch * 2, base_ch * 2, d_cond)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=3, stride=2, padding=1)  # 8x8
        self.mid = FiLMResBlock2D(base_ch * 2, base_ch * 2, d_cond)
        # Upsample with skip connections
        self.up1 = nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=3, padding=1)
        self.dec1 = FiLMResBlock2D(base_ch * 2, base_ch * 2, d_cond)
        self.up0 = nn.Conv2d(base_ch * 3, base_ch, kernel_size=3, padding=1)
        self.dec0 = FiLMResBlock2D(base_ch, base_ch, d_cond)
        self.out_norm = nn.GroupNorm(8, base_ch)
        self.out_head = nn.Conv2d(base_ch, 6, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        x_ctx: torch.Tensor,
        x_base: torch.Tensor,
        spatial_cond_32: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> torch.Tensor:
        B, C, Ch, H, W = x_ctx.shape
        inp = torch.cat([x_ctx.reshape(B, C * Ch, H, W), x_base, spatial_cond_32], dim=1)
        c = self.cond_enc(cond_vec)

        h0 = self.enc0(self.stem(inp), c)
        h1 = self.enc1(self.down1(h0), c)
        h2 = self.mid(self.down2(h1), c)

        u1 = F.interpolate(h2, scale_factor=2.0, mode="bilinear", align_corners=False)
        u1 = self.dec1(self.up1(torch.cat([u1, h1], dim=1)), c)
        u0 = F.interpolate(u1, scale_factor=2.0, mode="bilinear", align_corners=False)
        u0 = self.dec0(self.up0(torch.cat([u0, h0], dim=1)), c)
        return self.out_head(F.silu(self.out_norm(u0)))


class DedicatedResidualLatentTransformer(nn.Module):
    """D3: Dedicated Residual VAE Transformer.

    Predicts latent residual code ``z_res_pred`` of shape ``(B, res_latent_ch, 8, 8)`` to be decoded
    by the dedicated Residual VAE (R4) and added to the velocity+gravity base prediction.

    Strictly causal inputs:
      - ``z_abs_ctx``: ``(B, 4, abs_ch, 8, 8)`` encoded observed absolute physical history [t-3..t]
      - ``z_res_ctx``: ``(B, 3, res_ch, 8, 8)`` previous causal residual latents [t-2..t] (zero if unavailable)
      - ``z_abs_base``: ``(B, abs_ch, 8, 8)`` encoded velocity+gravity base state
      - ``spatial_cond``: ``(B, 5, 8, 8)`` causal SDF/pin/collider spatial map at V_base
      - ``cond_vec``: ``(B, 41)`` global causal controls

    ``grad_checkpoint`` (class attribute, default False): when True and gradients are being computed,
    the context layer and each block are recomputed in the backward pass instead of storing their
    activations. Same arithmetic (dropout is 0.0 in every reported config), less memory.
    """

    grad_checkpoint: bool = False

    def __init__(
        self,
        abs_latent_ch: int = 16,
        res_latent_ch: int = 16,
        grid_size: int = 8,
        context_frames: int = 4,
        res_history_frames: int = 3,
        cond_dim: int = 41,
        spatial_cond_ch: int = 5,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.abs_latent_ch = abs_latent_ch
        self.res_latent_ch = res_latent_ch
        self.grid_size = grid_size
        self.num_tokens = grid_size * grid_size
        self.context_frames = context_frames
        self.res_history_frames = res_history_frames
        self.d_model = d_model

        self.abs_proj = nn.Linear(abs_latent_ch, d_model)
        self.res_proj = nn.Linear(res_latent_ch, d_model)
        self.spatial_pos = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
        self.abs_temp_pos = nn.Parameter(torch.randn(1, context_frames, 1, d_model) * 0.02)
        self.res_temp_pos = nn.Parameter(torch.randn(1, res_history_frames, 1, d_model) * 0.02)

        self.query_proj = nn.Linear(abs_latent_ch + res_latent_ch + spatial_cond_ch, d_model)
        self.cond_enc = CausalControlEncoder(cond_dim, d_model)

        self.ctx_layer = ContextEncoderBlock(d_model, n_heads, mlp_ratio, dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, res_latent_ch)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        z_abs_ctx: torch.Tensor,
        z_res_ctx: torch.Tensor,
        z_abs_base: torch.Tensor,
        cond_vec: torch.Tensor,
        spatial_cond: torch.Tensor,
    ) -> torch.Tensor:
        B, C, Ca, H, W = z_abs_ctx.shape
        Cr = z_res_ctx.shape[2]

        abs_tok = z_abs_ctx.permute(0, 1, 3, 4, 2).reshape(B, C, self.num_tokens, Ca)
        abs_tok = self.abs_proj(abs_tok) + self.spatial_pos.unsqueeze(1) + self.abs_temp_pos
        abs_tok = abs_tok.reshape(B, C * self.num_tokens, self.d_model)

        res_tok = z_res_ctx.permute(0, 1, 3, 4, 2).reshape(B, self.res_history_frames, self.num_tokens, Cr)
        res_tok = self.res_proj(res_tok) + self.spatial_pos.unsqueeze(1) + self.res_temp_pos
        res_tok = res_tok.reshape(B, self.res_history_frames * self.num_tokens, self.d_model)

        cond_tok = self.cond_enc(cond_vec).unsqueeze(1)
        ckpt = self.grad_checkpoint and torch.is_grad_enabled()
        ctx_in = torch.cat([cond_tok, abs_tok, res_tok], dim=1)
        if ckpt:
            memory = torch.utils.checkpoint.checkpoint(self.ctx_layer, ctx_in, use_reentrant=False)
        else:
            memory = self.ctx_layer(ctx_in)

        # Target query tokens fuse z_abs_base + latest past residual latent + spatial SDF/pin map
        q_in = torch.cat([z_abs_base, z_res_ctx[:, -1], spatial_cond], dim=1)
        q_tok = q_in.permute(0, 2, 3, 1).reshape(B, self.num_tokens, -1)
        x = self.query_proj(q_tok) + self.spatial_pos + cond_tok

        for blk in self.blocks:
            if ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, memory, use_reentrant=False)
            else:
                x = blk(x, memory)

        out = self.out_head(self.out_norm(x))
        return out.reshape(B, H, W, Cr).permute(0, 3, 1, 2).contiguous()


def build_spatial_conditioning_fullres(
    V_ref_state: torch.Tensor,
    pinned_mask: torch.Tensor,
    collider_target: torch.Tensor,
    collider_type: torch.Tensor,
    ground_y: torch.Tensor,
    H: int = 32,
    W: int = 32,
) -> torch.Tensor:
    """Full-resolution (B, 5, 32, 32) causal spatial conditioning for D0 FullSpaceResidualCNN."""
    B, N, _ = V_ref_state.shape
    dt = V_ref_state.dtype
    pin_grid = pinned_mask.to(dt).reshape(B, 1, H, W)
    c_pos = collider_target[:, 0:3].unsqueeze(1)
    radius = collider_target[:, 6:7]
    has_primary = ((collider_type == 1) | (collider_type == 2)).to(dt).view(B, 1, 1)

    rel = V_ref_state - c_pos
    is_cyl = (collider_type == 2).view(B, 1, 1)
    axis = collider_target[:, 7:10].unsqueeze(1)
    hl = collider_target[:, 10:11]
    proj = (rel * axis).sum(dim=-1, keepdim=True).clamp(min=-hl.unsqueeze(-1), max=hl.unsqueeze(-1))
    rel_eff = torch.where(is_cyl, rel - proj * axis, rel)

    dist = torch.linalg.norm(rel_eff, dim=-1)
    sdf_prim = dist - radius
    sdf_prim = torch.where(has_primary.squeeze(-1) > 0.5, sdf_prim, torch.full_like(sdf_prim, 0.5))

    has_g = ~torch.isnan(ground_y)
    gy = torch.where(has_g, ground_y, torch.full_like(ground_y, -10.0)).view(B, 1)
    sdf_g = V_ref_state[:, :, 1] - gy
    sdf_g = torch.where(has_g.view(B, 1), sdf_g, torch.full_like(sdf_g, 0.5))

    sdf = torch.minimum(sdf_prim, sdf_g).clamp(-0.2, 0.5).reshape(B, 1, H, W)
    rel_masked = (rel_eff * has_primary).clamp(-1.0, 1.0).reshape(B, H, W, 3).permute(0, 3, 1, 2)
    return torch.cat([pin_grid, sdf, rel_masked], dim=1)
