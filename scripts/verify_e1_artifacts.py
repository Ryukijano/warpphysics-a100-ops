"""Verify E1 checkpoints, cached latents, and saved evaluation rows."""
import json
from pathlib import Path

import torch

from warpphysics.data.dataset import load_norm_stats, load_split, states_to_grid
from warpphysics.models.vae import SpatialClothAE, SpatialClothVAE


def main():
    out = Path('artifacts/e1')
    results = json.loads((out / 'e1_results.json').read_text())
    assert len(results) == 63
    data = load_split('data/cloth_v1', 'test_id')
    norm = load_norm_stats('data/cloth_v1')
    raw = states_to_grid(data['V'][0, :2], data['V_rest'][0], data['Vdot'][0, :2], 32, 32)
    sample = norm.normalize_grid(raw).cuda()
    for name, cls in [('spatial_ae', SpatialClothAE), ('spatial_vae_kl1e-4', SpatialClothVAE)]:
        checkpoint = torch.load(out / f'{name}.pt', map_location='cpu', weights_only=True)
        model = cls().cuda().eval()
        model.load_state_dict(checkpoint['state_dict'])
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            actual = model.encode_mean(sample).float().cpu()
        cached = torch.load(out / f'latents_{name}_test_id.pt', map_location='cpu', weights_only=True)
        assert cached.shape == (38, 180, 16, 8, 8)
        delta = (actual - cached[0, :2]).abs().max().item()
        assert delta < 0.03, f'{name}: cache mismatch {delta}'
        print(f'{name}: checkpoint loads; cached latent shape={tuple(cached.shape)}; max abs difference={delta:.6f}')
        for split, n in [('train', 180), ('val', 38), ('test_id', 38), ('test_ood', 48)]:
            assert (out / f'latents_{name}_{split}.pt').is_file()
    print('E1 results rows:', len(results))


if __name__ == '__main__':
    main()
