"""Conditional Flow-Matching Residual Transformer (E6 / H3).

Implements Section 5.6:
    epsilon ~ N(0, I)
    tau ~ Uniform(0, 1)
    r_tau = (1 - tau) * epsilon + tau * r_target
    v_target = r_target - epsilon
    L_FM = MSE(v_theta(r_tau, tau, conditioning), v_target)

Inference integrates dr/dtau = v_theta(r_tau, tau, conditioning) from tau=0 to tau=1
using Euler integration with 1, 2, 4, or 8 network evaluations (NFE).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from warpphysics.models.dynamics import CausalControlEncoder, ContextEncoderBlock


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow time tau in [0, 1]."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = tau.float().view(-1, 1) * freqs.view(1, -1) * 2.0 * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(tau.dtype))


class AdaLNFlowBlock(nn.Module):
    """Pre-LN Transformer block with AdaLN-Zero modulation from flow-time + control embedding."""

    def __init__(self, d_model: int = 192, n_heads: int = 6, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj1 = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.q_cross = nn.Linear(d_model, d_model)
        self.kv_cross = nn.Linear(d_model, 2 * d_model)
        self.proj2 = nn.Linear(d_model, d_model)

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model * mlp_ratio, d_model),
        )
        # 6 modulation vectors (shift1, scale1, gate1, shift3, scale3, gate3)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def _sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, Lq, _ = q.shape
        Lk = k.shape[1]
        q = q.view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, t_cond: torch.Tensor) -> torch.Tensor:
        sh1, sc1, g1, sh3, sc3, g3 = self.ada(t_cond).unsqueeze(1).chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + sc1) + sh1
        q, k, v = self.qkv(h1).chunk(3, dim=-1)
        x = x + g1 * self.proj1(self._sdpa(q, k, v))

        h2 = self.norm2(x)
        q_c = self.q_cross(h2)
        k_c, v_c = self.kv_cross(memory).chunk(2, dim=-1)
        x = x + self.proj2(self._sdpa(q_c, k_c, v_c))

        h3 = self.norm3(x) * (1.0 + sc3) + sh3
        x = x + g3 * self.mlp(h3)
        return x


class ConditionalFlowMatchingTransformer(nn.Module):
    """Rectified-flow velocity network v_theta(r_tau, tau, conditioning) over [16, 8, 8] residual latents."""

    def __init__(
        self,
        latent_channels: int = 16,
        grid_size: int = 8,
        context_frames: int = 4,
        cond_dim: int = 41,
        spatial_cond_ch: int = 5,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.grid_size = grid_size
        self.num_tokens = grid_size * grid_size
        self.context_frames = context_frames
        self.d_model = d_model

        self.ctx_proj = nn.Linear(latent_channels, d_model)
        self.spatial_pos = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
        self.temporal_pos = nn.Parameter(torch.randn(1, context_frames, 1, d_model) * 0.02)
        self.cond_enc = CausalControlEncoder(cond_dim, d_model)
        self.time_enc = SinusoidalTimeEmbedding(d_model)

        # Query concatenates [r_tau (16), z_base (16), spatial_cond (5)]
        self.query_proj = nn.Linear(2 * latent_channels + spatial_cond_ch, d_model)
        self.ctx_layer = ContextEncoderBlock(d_model, n_heads, mlp_ratio)
        self.blocks = nn.ModuleList(
            [AdaLNFlowBlock(d_model, n_heads, mlp_ratio) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, latent_channels)

    def encode_memory(self, z_ctx: torch.Tensor, cond_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cacheable context encoding so multi-NFE Euler steps reuse memory without recomputing."""
        B, C, Ch, H, W = z_ctx.shape
        ctx_tok = z_ctx.permute(0, 1, 3, 4, 2).reshape(B, C, self.num_tokens, Ch)
        ctx_tok = self.ctx_proj(ctx_tok) + self.spatial_pos.unsqueeze(1) + self.temporal_pos
        ctx_tok = ctx_tok.reshape(B, C * self.num_tokens, self.d_model)
        cond_tok = self.cond_enc(cond_vec)  # (B, D)
        memory = self.ctx_layer(torch.cat([cond_tok.unsqueeze(1), ctx_tok], dim=1))
        return memory, cond_tok

    def forward_velocity(
        self,
        r_tau: torch.Tensor,
        tau: torch.Tensor,
        z_base: torch.Tensor,
        spatial_cond: torch.Tensor,
        memory: torch.Tensor,
        cond_tok: torch.Tensor,
    ) -> torch.Tensor:
        B, Ch, H, W = r_tau.shape
        t_cond = cond_tok + self.time_enc(tau)  # (B, D)
        q_in = torch.cat([r_tau, z_base, spatial_cond], dim=1)
        q_tok = q_in.permute(0, 2, 3, 1).reshape(B, self.num_tokens, -1)
        x = self.query_proj(q_tok) + self.spatial_pos

        for blk in self.blocks:
            x = blk(x, memory, t_cond)

        v = self.out_head(self.out_norm(x))
        return v.reshape(B, H, W, Ch).permute(0, 3, 1, 2).contiguous()

    def forward(
        self,
        r_tau: torch.Tensor,
        tau: torch.Tensor,
        z_ctx: torch.Tensor,
        z_base: torch.Tensor,
        cond_vec: torch.Tensor,
        spatial_cond: torch.Tensor,
    ) -> torch.Tensor:
        memory, cond_tok = self.encode_memory(z_ctx, cond_vec)
        return self.forward_velocity(r_tau, tau, z_base, spatial_cond, memory, cond_tok)

    @torch.no_grad()
    def sample_residuals(
        self,
        z_ctx: torch.Tensor,
        z_base: torch.Tensor,
        cond_vec: torch.Tensor,
        spatial_cond: torch.Tensor,
        nfe_steps: int = 4,
        num_samples: int = 1,
        residual_std: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample ``num_samples`` latent residuals via Euler ODE integration over tau in [0, 1].

        Returns tensor of shape ``(num_samples, B, 16, 8, 8)``.
        """
        B, Ch, H, W = z_base.shape
        memory, cond_tok = self.encode_memory(z_ctx, cond_vec)

        if num_samples > 1:
            memory_rep = memory.unsqueeze(0).expand(num_samples, -1, -1, -1).reshape(num_samples * B, *memory.shape[1:])
            cond_rep = cond_tok.unsqueeze(0).expand(num_samples, -1, -1).reshape(num_samples * B, -1)
            z_base_rep = z_base.unsqueeze(0).expand(num_samples, -1, -1, -1, -1).reshape(num_samples * B, Ch, H, W)
            s_cond_rep = spatial_cond.unsqueeze(0).expand(num_samples, -1, -1, -1, -1).reshape(
                num_samples * B, *spatial_cond.shape[1:]
            )
        else:
            memory_rep, cond_rep, z_base_rep, s_cond_rep = memory, cond_tok, z_base, spatial_cond

        r = torch.randn(
            (num_samples * B, Ch, H, W), device=z_base.device, dtype=z_base.dtype, generator=generator
        ) * residual_std
        dtau = 1.0 / float(nfe_steps)
        for step in range(nfe_steps):
            tau_val = torch.full((num_samples * B,), step * dtau, device=z_base.device, dtype=z_base.dtype)
            v = self.forward_velocity(r, tau_val, z_base_rep, s_cond_rep, memory_rep, cond_rep)
            r = r + dtau * v

        return r.reshape(num_samples, B, Ch, H, W)
