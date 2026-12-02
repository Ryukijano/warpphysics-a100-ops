import os, torch, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
d = torch.load('phase2_dynamics/comparison_rollouts.pt', map_location='cpu', weights_only=False)
out = 'figures'; os.makedirs(out, exist_ok=True)
methods = ['D0_cnn_1step_tf', 'D0_cnn_4step_rec_noise', 'D1_direct_abs_tf', 'D2_abs_resid_tf', 'D3_ded_resid_tf_1step', 'D3_ded_resid_tf_4step_rec_noise']
for k in [k for k in d if k.endswith('_t40')]:
    e = d[k]
    gt = np.asarray(e['gt_V'].float().numpy())
    mods = [m for m in methods if m in e]
    series = [('Ground truth', gt)] + [(m, np.asarray(e[m].float().numpy())) for m in mods]
    ax_ids = np.argsort(-gt.reshape(-1, 3).var(0))[:2]
    c_id = [i for i in range(3) if i not in ax_ids][0]
    a0, a1 = ax_ids
    pad = 0.05
    lo0, hi0 = gt[..., a0].min(), gt[..., a0].max(); lo1, hi1 = gt[..., a1].min(), gt[..., a1].max()
    pad0, pad1 = (hi0 - lo0) * pad + 1e-6, (hi1 - lo1) * pad + 1e-6
    lc, hc = gt[..., c_id].min(), gt[..., c_id].max()
    n = len(series)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.4), dpi=80)
    scats = []
    for ax, (name, arr) in zip(np.atleast_1d(axes), series):
        ax.set_title(name, fontsize=8)
        ax.set_xlim(lo0 - pad0, hi0 + pad0); ax.set_ylim(lo1 - pad1, hi1 + pad1)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        sc = ax.scatter(arr[0, :, a0], arr[0, :, a1], c=arr[0, :, c_id], s=3, cmap='viridis', vmin=lc, vmax=hc)
        scats.append((sc, arr))
    T = gt.shape[0]
    writer = PillowWriter(fps=8)
    with writer.saving(fig, os.path.join(out, k + '_gt_vs_models.gif'), 80):
        for t in range(T):
            for sc, arr in scats:
                sc.set_offsets(np.c_[arr[t, :, a0], arr[t, :, a1]]); sc.set_array(arr[t, :, c_id])
            fig.suptitle(k + '  frame ' + str(t + 1) + '/' + str(T), fontsize=8)
            writer.grab_frame()
    plt.close(fig)
    print('wrote', k, 'models:', mods)
