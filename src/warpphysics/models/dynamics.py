"""Compact Spatio-Temporal Residual Latent Dynamics Transformer (E3 direct & E4 H1 residual).

Exact execution-first specification (Section 5.5):
- Context: 4 observed physical states -> 4 * 64 = 256 spatiotemporal latent tokens ([8x8] grid, 16 ch)
- Hidden dimension: 192
- Transformer layers: 4
- Attention heads: 6 (head_dim = 32)
- MLP expansion: 4 (768 hidden)
- PyTorch scaled dot-product attention (SDPA)
- Learned spatial (8x8) and temporal (4) positional embeddings
- Causal conditioning on material params, external wind, target horizon delta, pinned mask,
  and known future collider commands (ZERO future observation leakage!)
- Modes:
    * mode="direct"   (E3): predicts z_{t+delta} directly from context tokens + causal controls.
    * mode="residual" (E4 / H1): explicitly conditions target queries on z_base = E(state_base)
      and predicts r_pred so z_pred = z_base + r_pred.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalControlEncoder(nn.Module):
    """Encodes per-trajectory/step causal controls into a conditioning embedding of size ``d_model``."""

    def __init__(self, cond_raw_dim: int, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_raw_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, cond_raw: torch.Tensor) -> torch.Tensor:
        return self.net(cond_raw)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block using PyTorch native SDPA and optional cross-attention."""

    def __init__(self, d_model: int = 192, n_heads: int = 6, mlp_ratio: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj1 = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.q_cross = nn.Linear(d_model, d_model)
        self.kv_cross = nn.Linear(d_model, 2 * d_model)
        self.proj2 = nn.Linear(d_model, d_model)

        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model * mlp_ratio, d_model),
        )

    def _sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, Lq, _ = q.shape
        Lk = k.shape[1]
        q = q.view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        # 1. Self-attention over target spatial tokens (64 tokens)
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        x = x + self.proj1(self._sdpa(q, k, v))

        # 2. Cross-attention into spatiotemporal context + control tokens
        hq = self.norm2(x)
        q_c = self.q_cross(hq)
        k_c, v_c = self.kv_cross(memory).chunk(2, dim=-1)
        x = x + self.proj2(self._sdpa(q_c, k_c, v_c))

        # 3. Feed-forward MLP
        x = x + self.mlp(self.norm3(x))
        return x


class ContextEncoderBlock(nn.Module):
    """Self-attention block for encoding spatiotemporal context tokens (256 tokens)."""

    def __init__(self, d_model: int = 192, n_heads: int = 6, mlp_ratio: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model * mlp_ratio, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, L, self.d_model))
        x = x + self.mlp(self.norm2(x))
        return x


class LatentDynamicsTransformer(nn.Module):
    """Compact Latent Dynamics Transformer supporting both E3 (direct) and E4/H1 (residual).

    Inputs:
      - ``z_ctx``: ``(B, C, 16, 8, 8)`` posterior means of C=4 observed past frames
      - ``cond_vec``: ``(B, cond_dim)`` global causal controls (material, wind_t, wind_target,
        collider_t, collider_target, collider_type one-hot, horizon delta)
      - ``spatial_cond``: ``(B, spatial_cond_ch, 8, 8)`` causal spatial map at time t + known target collider
        (pinned mask downsampled, signed distance & relative collider velocity at V_base/V_t)
      - ``z_base``: ``(B, 16, 8, 8)`` encoded numerical baseline (required when ``mode="residual"``,
        ignored/zeroed when ``mode="direct"``)
    """

    def __init__(
        self,
        mode: str = "residual",
        latent_channels: int = 16,
        grid_size: int = 8,
        context_frames: int = 4,
        cond_dim: int = 41,
        spatial_cond_ch: int = 5,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert mode in ("direct", "residual")
        self.mode = mode
        self.latent_channels = latent_channels
        self.grid_size = grid_size
        self.num_tokens = grid_size * grid_size
        self.context_frames = context_frames
        self.d_model = d_model

        self.ctx_proj = nn.Linear(latent_channels, d_model)
        self.spatial_pos = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
        self.temporal_pos = nn.Parameter(torch.randn(1, context_frames, 1, d_model) * 0.02)

        # Target query projection: takes [z_query_input, spatial_cond]
        # For residual mode: z_query_input = z_base; for direct mode: z_query_input = z_ctx[:, -1]
        self.query_proj = nn.Linear(latent_channels + spatial_cond_ch, d_model)
        self.cond_enc = CausalControlEncoder(cond_dim, d_model)

        # Split 4 layers cleanly: 2 context self-attention layers + 4 target cross-attention layers
        # OR exact 4-layer Transformer (1 context encoder + 3 decoder blocks, or 4 joint/cross blocks).
        # Using 1 lightweight context encoder + 4 decoder blocks keeps total params ~2.8M (<10M target!).
        self.ctx_layer = ContextEncoderBlock(d_model, n_heads, mlp_ratio, dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, latent_channels)
        if mode == "residual":
            # Zero-init residual head so initial prediction starts cleanly at z_base!
            nn.init.zeros_(self.out_head.weight)
            nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        z_ctx: torch.Tensor,
        cond_vec: torch.Tensor,
        spatial_cond: torch.Tensor,
        z_base: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(z_pred, r_pred)`` each of shape ``(B, 16, 8, 8)``."""
        B, C, Ch, H, W = z_ctx.shape
        assert C == self.context_frames and H == self.grid_size and W == self.grid_size

        # Encode C * 64 context tokens
        ctx_tok = z_ctx.permute(0, 1, 3, 4, 2).reshape(B, C, self.num_tokens, Ch)
        ctx_tok = self.ctx_proj(ctx_tok) + self.spatial_pos.unsqueeze(1) + self.temporal_pos
        ctx_tok = ctx_tok.reshape(B, C * self.num_tokens, self.d_model)

        # Prepend global causal control token to memory
        cond_tok = self.cond_enc(cond_vec).unsqueeze(1)  # (B, 1, D)
        memory = self.ctx_layer(torch.cat([cond_tok, ctx_tok], dim=1))  # (B, 1 + 256, D)

        # Build 64 target spatial query tokens
        if self.mode == "residual":
            if z_base is None:
                raise ValueError("z_base is required for mode='residual'")
            anchor = z_base
        else:
            anchor = z_ctx[:, -1]

        q_in = torch.cat([anchor, spatial_cond], dim=1)  # (B, 16 + S, 8, 8)
        q_tok = q_in.permute(0, 2, 3, 1).reshape(B, self.num_tokens, -1)
        x = self.query_proj(q_tok) + self.spatial_pos + cond_tok

        for blk in self.blocks:
            x = blk(x, memory)

        out = self.out_head(self.out_norm(x))  # (B, 64, 16)
        out_grid = out.reshape(B, H, W, Ch).permute(0, 3, 1, 2).contiguous()

        if self.mode == "residual":
            r_pred = out_grid
            z_pred = z_base + r_pred
        else:
            z_pred = out_grid
            r_pred = z_pred - z_ctx[:, -1]
        return z_pred, r_pred


def build_dynamics_conditioning(
    material: torch.Tensor,
    wind_t: torch.Tensor,
    wind_target: torch.Tensor,
    collider_t: torch.Tensor,
    collider_target: torch.Tensor,
    collider_type: torch.Tensor,
    delta_frames: torch.Tensor,
) -> torch.Tensor:
    """Pack causal global conditioning vector of shape ``(B, 41)``.

    Contains ONLY information legitimately available at inference time:
    - material (6) [zeroed/masked during E6 partial observability experiments!]
    - wind_t (3), wind_target (3) [wind_target masked during partial-wind experiments!]
    - collider_t (12), collider_target (12) (known collider commands)
    - collider_type one-hot (4)
    - normalized horizon delta_frames / 4.0 (1)
    """
    ctype_oh = F.one_hot(collider_type.long().clamp(0, 3), num_classes=4).to(material.dtype)
    delta_norm = (delta_frames.to(material.dtype) / 4.0).view(-1, 1)
    return torch.cat(
        [material, wind_t, wind_target, collider_t, collider_target, ctype_oh, delta_norm],
        dim=-1,
    )


def build_spatial_conditioning(
    V_ref_state: torch.Tensor,
    pinned_mask: torch.Tensor,
    collider_target: torch.Tensor,
    collider_type: torch.Tensor,
    ground_y: torch.Tensor,
    H: int = 32,
    W: int = 32,
    grid_size: int = 8,
) -> torch.Tensor:
    """Build causal spatial conditioning map ``(B, 5, 8, 8)`` from current/extrapolated positions.

    Channels:
      0: pooled pinned mask fraction in [0, 1]
      1: clamped local SDF at V_ref_state to target collider (meters, clamped to [-0.2, 0.5])
      2..4: relative vector from target collider center to V_ref_state (meters, zero if no sphere/cyl)

    NOTE: V_ref_state MUST be causal (either V_t or V_base from numerical extrapolation — NEVER V_{t+delta}!).
    """
    B, N, _ = V_ref_state.shape
    dev, dt = V_ref_state.device, V_ref_state.dtype

    pin_grid = pinned_mask.to(dt).reshape(B, 1, H, W)
    c_pos = collider_target[:, 0:3].unsqueeze(1)  # (B, 1, 3)
    radius = collider_target[:, 6:7]  # (B, 1)
    has_primary = ((collider_type == 1) | (collider_type == 2)).to(dt).view(B, 1, 1)

    # Approximate fast batched SDF (exact for sphere & ground; radial for cylinder)
    rel = V_ref_state - c_pos  # (B, N, 3)
    # For cylinder (type 2), subtract axial component clamped to half_length
    is_cyl = (collider_type == 2).view(B, 1, 1)
    axis = collider_target[:, 7:10].unsqueeze(1)
    hl = collider_target[:, 10:11]
    proj = (rel * axis).sum(dim=-1, keepdim=True).clamp(min=-hl.unsqueeze(-1), max=hl.unsqueeze(-1))
    rel_eff = torch.where(is_cyl, rel - proj * axis, rel)

    dist = torch.linalg.norm(rel_eff, dim=-1)  # (B, N)
    sdf_prim = dist - radius
    sdf_prim = torch.where(has_primary.squeeze(-1) > 0.5, sdf_prim, torch.full_like(sdf_prim, 0.5))

    has_g = ~torch.isnan(ground_y)
    gy = torch.where(has_g, ground_y, torch.full_like(ground_y, -10.0)).view(B, 1)
    sdf_g = V_ref_state[:, :, 1] - gy
    sdf_g = torch.where(has_g.view(B, 1), sdf_g, torch.full_like(sdf_g, 0.5))

    sdf = torch.minimum(sdf_prim, sdf_g).clamp(-0.2, 0.5).reshape(B, 1, H, W)
    rel_masked = (rel_eff * has_primary).clamp(-1.0, 1.0).reshape(B, H, W, 3).permute(0, 3, 1, 2)

    full = torch.cat([pin_grid, sdf, rel_masked], dim=1)  # (B, 5, 32, 32)
    return F.adaptive_avg_pool2d(full, (grid_size, grid_size))
