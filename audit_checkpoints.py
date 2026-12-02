import hashlib, torch
def tensor_hash(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        if torch.is_tensor(v):
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
for n in ['D0_cnn_1step_tf_s42', 'D0_cnn_2step_rec_s42', 'D0_cnn_4step_rec_noise_s42', 'D3_ded_resid_tf_1step_s42', 'D3_ded_resid_tf_2step_rec_s42', 'D3_ded_resid_tf_4step_rec_noise_s42']:
    c = torch.load('artifacts/phase2_dynamics/' + n + '.pt', map_location='cpu', weights_only=False)
    sd = c.get('model_state', c.get('state_dict', c))
    print(n, tensor_hash(sd)[:12], 'best_epoch', c.get('best_epoch'), 'best_val_rollout', c.get('best_val_rollout'))
