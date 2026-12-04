"""Spatial convolutional AE, Gaussian VAE, and Prediction-Aware Spatial VAE for 32x32 cloth grids.

Exact execution-first specification (Section 5.2 & 5.3):
- Input: [B, 6, 32, 32] rest-space displacement (3) + velocity (3), normalized
- Two spatial downsampling stages (32 -> 16 -> 8) with residual conv blocks
- Channels: 64 -> 128 -> 128, GroupNorm, SiLU activations
- Latent grid: [B, 16, 8, 8] (1,024 scalars vs 6,144 input scalars = 6x nominal compression)
- Separate mu and logvar heads for Gaussian VAE; KL computed strictly in FP32
- Symmetric upsampling decoder (8 -> 16 -> 32)
- Prediction-aware extension (E5 / H2): lightweight temporal prediction head
  g(mu_t, controls) -> mu_{t+1} trained with MSE(g(mu_t, c), stopgrad(mu_{t+1})).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock2D(nn.Module):
    """GroupNorm + SiLU 2D residual convolution block."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g1 = min(groups, in_ch)
        g2 = min(groups, out_ch)
        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SpatialEncoder(nn.Module):
    """[B, 6, 32, 32] -> [B, 128, 8, 8] residual convolutional encoder."""

    def __init__(self, in_channels: int = 6, channels: Tuple[int, int, int] = (64, 128, 128)) -> None:
        super().__init__()
        c0, c1, c2 = channels
        self.stem = nn.Conv2d(in_channels, c0, kernel_size=3, padding=1)
        self.stage0 = nn.Sequential(ResBlock2D(c0, c0), ResBlock2D(c0, c0))
        self.down1 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)  # 32 -> 16
        self.stage1 = nn.Sequential(ResBlock2D(c1, c1), ResBlock2D(c1, c1))
        self.down2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)  # 16 -> 8
        self.stage2 = nn.Sequential(ResBlock2D(c2, c2), ResBlock2D(c2, c2))
        self.out_norm = nn.GroupNorm(8, c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stage0(self.stem(x))
        h = self.stage1(self.down1(h))
        h = self.stage2(self.down2(h))
        return F.silu(self.out_norm(h))


class SpatialDecoder(nn.Module):
    """[B, 16, 8, 8] -> [B, 6, 32, 32] symmetric upsampling residual decoder."""

    def __init__(
        self,
        latent_channels: int = 16,
        out_channels: int = 6,
        channels: Tuple[int, int, int] = (64, 128, 128),
    ) -> None:
        super().__init__()
        c0, c1, c2 = channels
        self.in_conv = nn.Conv2d(latent_channels, c2, kernel_size=3, padding=1)
        self.stage2 = nn.Sequential(ResBlock2D(c2, c2), ResBlock2D(c2, c2))
        self.up1 = nn.Conv2d(c2, c1, kernel_size=3, padding=1)  # after 2x bilinear upsample: 8 -> 16
        self.stage1 = nn.Sequential(ResBlock2D(c1, c1), ResBlock2D(c1, c1))
        self.up2 = nn.Conv2d(c1, c0, kernel_size=3, padding=1)  # after 2x bilinear upsample: 16 -> 32
        self.stage0 = nn.Sequential(ResBlock2D(c0, c0), ResBlock2D(c0, c0))
        self.out_norm = nn.GroupNorm(8, c0)
        self.head = nn.Conv2d(c0, out_channels, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.stage2(self.in_conv(z))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.stage1(self.up1(h))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.stage0(self.up2(h))
        return self.head(F.silu(self.out_norm(h)))


class SpatialClothAE(nn.Module):
    """Deterministic spatial autoencoder matched to SpatialClothVAE capacity."""

    def __init__(
        self,
        in_channels: int = 6,
        latent_channels: int = 16,
        channels: Tuple[int, int, int] = (64, 128, 128),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.channels = channels
        self.encoder = SpatialEncoder(in_channels, channels)
        self.to_latent = nn.Conv2d(channels[2], latent_channels, kernel_size=1)
        self.decoder = SpatialDecoder(latent_channels, in_channels, channels)

    def encode_mean(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encode_mean(x)
        x_hat = self.decode(z)
        return {"x_hat": x_hat, "mu": z, "z": z}


class SpatialClothVAE(nn.Module):
    """Spatial convolutional Gaussian VAE ([B, 6, 32, 32] -> [B, 16, 8, 8])."""

    def __init__(
        self,
        in_channels: int = 6,
        latent_channels: int = 16,
        channels: Tuple[int, int, int] = (64, 128, 128),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.channels = channels
        self.encoder = SpatialEncoder(in_channels, channels)
        self.to_mu = nn.Conv2d(channels[2], latent_channels, kernel_size=1)
        self.to_logvar = nn.Conv2d(channels[2], latent_channels, kernel_size=1)
        self.decoder = SpatialDecoder(latent_channels, in_channels, channels)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.to_mu(h)
        logvar = self.to_logvar(h).clamp(min=-10.0, max=4.0)
        return mu, logvar

    def encode_mean(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(x)
        return mu

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return mu
        # Compute sampling in FP32 for numerical stability under BF16 autocast
        mu32 = mu.float()
        std32 = torch.exp(0.5 * logvar.float())
        z32 = mu32 + std32 * torch.randn_like(std32)
        return z32.to(mu.dtype)

    @staticmethod
    def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (mean_kl_per_scalar, total_kl_per_sample) computed strictly in FP32."""
        mu32 = mu.float()
        lv32 = logvar.float()
        kl_elem = -0.5 * (1.0 + lv32 - mu32.pow(2) - lv32.exp())
        kl_mean = kl_elem.mean()
        kl_total = kl_elem.sum(dim=(1, 2, 3)).mean()
        return kl_mean, kl_total

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor, deterministic: bool = False) -> Dict[str, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar, deterministic=deterministic or (not self.training))
        x_hat = self.decode(z)
        kl_mean, kl_total = self.kl_loss(mu, logvar)
        return {
            "x_hat": x_hat,
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "kl_mean": kl_mean,
            "kl_total": kl_total,
        }


class PredictionAwareSpatialVAE(SpatialClothVAE):
    """E5 / H2: Spatial Gaussian VAE with auxiliary 1-step temporal latent prediction head.

    Auxiliary objective (Section 5.3):
        L_pred = MSE(g(mu_t, controls), stopgrad(mu_{t+1}))
    where controls = [material (6), wind_t (3), wind_next (3), collider_t (12), collider_next (12),
    collider_type one-hot (4)] -> 40 scalars injected via FiLM modulation into a lightweight residual
    2D conv head predicting delta_mu so g(mu_t, c) = mu_t + head(mu_t, c).
    """

    def __init__(
        self,
        in_channels: int = 6,
        latent_channels: int = 16,
        channels: Tuple[int, int, int] = (64, 128, 128),
        cond_dim: int = 40,
        pred_hidden: int = 64,
    ) -> None:
        super().__init__(in_channels=in_channels, latent_channels=latent_channels, channels=channels)
        self.cond_dim = cond_dim
        self.pred_in = nn.Conv2d(latent_channels, pred_hidden, kernel_size=3, padding=1)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, pred_hidden * 2),
            nn.SiLU(),
            nn.Linear(pred_hidden * 2, pred_hidden * 2),
        )
        self.pred_block = ResBlock2D(pred_hidden, pred_hidden)
        self.pred_out = nn.Conv2d(pred_hidden, latent_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.pred_out.weight)
        nn.init.zeros_(self.pred_out.bias)

    def predict_next_mu(self, mu_t: torch.Tensor, controls: torch.Tensor) -> torch.Tensor:
        """Predict next-frame posterior mean ``mu_{t+1}`` from ``mu_t`` and causal controls."""
        h = self.pred_in(mu_t)
        gamma, beta = self.cond_mlp(controls).chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.pred_block(F.silu(h))
        return mu_t + self.pred_out(h)


def build_control_vector(
    material: torch.Tensor,
    wind_t: torch.Tensor,
    wind_next: torch.Tensor,
    collider_t: torch.Tensor,
    collider_next: torch.Tensor,
    collider_type: torch.Tensor,
) -> torch.Tensor:
    """Pack causal 1-step control vector of shape ``(B, 40)`` for PredictionAwareSpatialVAE."""
    ctype_oh = F.one_hot(collider_type.long().clamp(0, 3), num_classes=4).to(material.dtype)
    return torch.cat([material, wind_t, wind_next, collider_t, collider_next, ctype_oh], dim=-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_active_units(mu_all: torch.Tensor, threshold: float = 1e-2) -> Tuple[int, int]:
    """Count active latent scalars (out of C*H*W) and active channels (out of C) with variance > threshold."""
    # mu_all: (M, C, H, W)
    var_scalar = mu_all.float().var(dim=0)  # (C, H, W)
    active_scalars = int((var_scalar > threshold).sum().item())
    active_channels = int((var_scalar.mean(dim=(1, 2)) > threshold).sum().item())
    return active_scalars, active_channels
