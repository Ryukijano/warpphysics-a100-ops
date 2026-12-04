"""Smoke-test residual training and checkpoint/cache consumption on real frames."""
import asyncio
import tempfile
from pathlib import Path

import torch

from run_phase2_residual_reps import (compute_one_step_residuals, fit_residual_norm,
                                       train_residual_vae, cache_residual_latents)
from warpphysics.data.dataset import load_split
from warpphysics.models.vae import SpatialClothVAE


class MemoryHistory:
    def __init__(self):
        self.rows = []

    async def write(self, records, row_ids):
        self.rows.extend(records)


async def main():
    original = load_split('data/cloth_v1', 'val')
    n_traj, n_frames = original['V'].shape[:2]
    small = {}
    for name, value in original.items():
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == n_traj:
            value = value[:1, :4] if value.ndim >= 2 and value.shape[1] == n_frames else value[:1]
        elif isinstance(value, list) and len(value) == n_traj:
            value = value[:1]
        small[name] = value
    residual, base, vel = compute_one_step_residuals(small)
    norm = fit_residual_norm(residual)
    normalized = norm.normalize_grid(residual).reshape(-1, 6, 32, 32)
    history = MemoryHistory()
    with tempfile.TemporaryDirectory(prefix='phase2-smoke-', dir='artifacts') as temp:
        out = Path(temp)
        pack = {'val': (normalized, base, vel, small)}
        model, rows = await train_residual_vae(8, 1e-4, normalized, normalized, pack, norm,
                                               torch.device('cuda'), 1, 1, 3e-4, 42, out, history)
        cache_residual_latents(model, 'smoke', {'val': (normalized, 1, 3)}, torch.device('cuda'), out)
        checkpoint = torch.load(out / 'resid_vae_8x8x8.pt', map_location='cpu', weights_only=True)
        restored = SpatialClothVAE(latent_channels=8)
        restored.load_state_dict(checkpoint['state_dict'])
        latents = torch.load(out / 'res_latents_smoke_val.pt', map_location='cpu', weights_only=True)
        assert latents.shape == (1, 3, 8, 8, 8) and torch.isfinite(latents).all()
        assert len(history.rows) == 1 and len(rows) >= 1
        print('Smoke passed: train, evaluate, checkpoint load, and latent cache')


if __name__ == '__main__':
    asyncio.run(main())
