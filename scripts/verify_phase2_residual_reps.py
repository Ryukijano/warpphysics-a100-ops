"""Read canonical result tables and verify saved residual representations."""
import asyncio
from pathlib import Path

import torch
import qualia
from warpphysics.models.vae import SpatialClothVAE
from warpphysics.data.dataset import load_split, NormalizationStats
from run_phase2_residual_reps import compute_one_step_residuals


async def main():
    representations = (await qualia.table(table_id='C-05439bbd0b23').read())['rows']
    baseline = (await qualia.table(table_id='C-e5dd313295bd').read())['rows']
    print('Matched one-step baseline and oracle reconstruction (mm):')
    for split in ('val', 'test_id', 'test_ood'):
        b = next(r for r in baseline if r['split'] == split and r['regime_subset'] == 'all')
        print(split, 'baseline', b['pos_rmse_mm'])
        for name in ('pca_resid_d512', 'pca_resid_d1024', 'resid_vae_8x8x8', 'resid_vae_8x8x16'):
            row = next(r for r in representations if r['split'] == split and r['regime_subset'] == 'all' and r['model_name'] == name)
            print(name, 'rmse', row['pos_rmse_mm'], 'peak_pen_mm', row['max_penetration_mm'], 'active', row['active_units'])
    out = Path('artifacts/phase2_reps')
    data = load_split('data/cloth_v1', 'test_id')
    small = {'V': data['V'][:1, :3], 'Vdot': data['Vdot'][:1, :3],
             'V_rest': data['V_rest'][:1], 'pinned_mask': data['pinned_mask'][:1],
             'dt': data['dt'], 'H': data['H'], 'W': data['W']}
    residual, _, _ = compute_one_step_residuals(small)
    for channels in (8, 16):
        name = f'resid_vae_8x8x{channels}'
        checkpoint = torch.load(out / f'{name}.pt', map_location='cpu', weights_only=True)
        model = SpatialClothVAE(latent_channels=channels)
        model.load_state_dict(checkpoint['state_dict'])
        latents = torch.load(out / f'res_latents_{name}_test_id.pt', map_location='cpu', weights_only=True)
        assert latents.shape == (38, 179, channels, 8, 8) and torch.isfinite(latents).all()
        norm = NormalizationStats.from_dict(checkpoint['res_norm'])
        sample = norm.normalize_grid(residual).reshape(-1, 6, 32, 32).cuda()
        model = model.cuda().eval()
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            expected = model.encode_mean(sample).float().cpu()
        delta = (expected - latents[0, :2]).abs().max().item()
        assert delta < 0.03, f'{name}: cache mismatch {delta}'
        print(name, 'cache max absolute difference:', delta)
        for split in ('train', 'val', 'test_id', 'test_ood'):
            assert (out / f'res_latents_{name}_{split}.pt').is_file()
        print(name, 'checkpoint loaded, test-ID latents finite:', tuple(latents.shape))


if __name__ == '__main__':
    asyncio.run(main())
