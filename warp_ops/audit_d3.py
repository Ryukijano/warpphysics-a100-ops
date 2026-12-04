import hashlib, json, torch
def th(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        if torch.is_tensor(v):
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def fh(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
P = {'2step': 'artifacts/phase2_dynamics/D3_ded_resid_tf_2step_rec_s42.pt', '4step': 'artifacts/phase2_dynamics/D3_ded_resid_tf_4step_rec_noise_s42.pt', 'D0_1step': 'artifacts/phase2_dynamics/D0_cnn_1step_tf_s42.pt'}
out = {}
for k, p in P.items():
    c = torch.load(p, map_location='cpu', weights_only=False)
    sd = c.get('model_state', c.get('state_dict', c)) if isinstance(c, dict) else {}
    meta = {kk: str(vv)[:160] for kk, vv in c.items() if not torch.is_tensor(vv) and not isinstance(vv, dict)} if isinstance(c, dict) else {}
    out[k] = {'file': fh(p), 'tensors': th(sd) if isinstance(sd, dict) else None, 'top_keys': list(c.keys())[:20] if isinstance(c, dict) else None, 'meta': meta}
print(json.dumps(out, indent=1))
