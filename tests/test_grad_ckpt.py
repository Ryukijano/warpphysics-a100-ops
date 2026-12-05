"""Activation checkpointing in D3 must not change the forward output or the gradients."""

import torch

from warpphysics.models.residual_models import DedicatedResidualLatentTransformer


def _inputs(B: int = 3, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(B, 4, 16, 8, 8, generator=g),
        torch.randn(B, 3, 16, 8, 8, generator=g),
        torch.randn(B, 16, 8, 8, generator=g),
        torch.randn(B, 41, generator=g),
        torch.randn(B, 5, 8, 8, generator=g),
    )


def _run(model, inputs, ckpt: bool):
    DedicatedResidualLatentTransformer.grad_checkpoint = ckpt
    try:
        model.zero_grad(set_to_none=True)
        out = model(*inputs)
        # Two chained calls, as in the recursive stages, so gradients flow through a re-fed prediction.
        z_res = torch.cat([inputs[1][:, 1:], out.unsqueeze(1)], dim=1)
        out2 = model(inputs[0], z_res, inputs[2], inputs[3], inputs[4])
        (out.square().mean() + out2.square().mean()).backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return out.detach().clone(), out2.detach().clone(), grads
    finally:
        DedicatedResidualLatentTransformer.grad_checkpoint = False


def test_grad_checkpoint_matches_plain_forward_and_backward():
    torch.manual_seed(0)
    model = DedicatedResidualLatentTransformer(d_model=32, n_layers=2, n_heads=4)
    # out_head is zero-initialised; give it weights so gradients reach every layer.
    torch.nn.init.normal_(model.out_head.weight, std=0.05)
    model.train()
    inputs = _inputs()
    o1, o2, g_plain = _run(model, inputs, ckpt=False)
    c1, c2, g_ckpt = _run(model, inputs, ckpt=True)
    torch.testing.assert_close(c1, o1, rtol=0, atol=0)
    torch.testing.assert_close(c2, o2, rtol=0, atol=0)
    assert g_plain.keys() == g_ckpt.keys() and len(g_plain) > 0
    for name in g_plain:
        torch.testing.assert_close(g_ckpt[name], g_plain[name], rtol=1e-6, atol=1e-7, msg=name)


def test_grad_checkpoint_is_actually_used(monkeypatch):
    # The equality test above would also pass if the flag were ignored; count real checkpoint calls.
    calls = []
    real = torch.utils.checkpoint.checkpoint

    def spy(fn, *args, **kwargs):
        calls.append(type(fn).__name__)
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", spy)
    model = DedicatedResidualLatentTransformer(d_model=32, n_layers=2, n_heads=4).train()
    inputs = _inputs()
    _run(model, inputs, ckpt=False)
    assert calls == []
    _run(model, inputs, ckpt=True)
    # Two forward calls per _run, each checkpointing the context layer and both blocks.
    assert calls.count("ContextEncoderBlock") == 2 and calls.count("TransformerBlock") == 4
    calls.clear()
    with torch.no_grad():  # inference never checkpoints, even with the flag on
        DedicatedResidualLatentTransformer.grad_checkpoint = True
        try:
            model(*inputs)
        finally:
            DedicatedResidualLatentTransformer.grad_checkpoint = False
    assert calls == []


def test_grad_checkpoint_off_by_default():
    assert DedicatedResidualLatentTransformer.grad_checkpoint is False
