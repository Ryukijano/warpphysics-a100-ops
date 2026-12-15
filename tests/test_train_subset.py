"""--train-subset (HANDOFF item 3): stratified, deterministic, and every per-trajectory field aligned."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
dy = pytest.importorskip("run_phase2_dynamics_big2")


def _regimes(n_a: int, n_s: int, n_m: int, interleave: bool = False) -> list:
    r = ["smooth_no_contact"] * n_a + ["static_sphere"] * n_s + ["moving_sphere"] * n_m
    if interleave:  # same counts, mixed order
        r = r[::2] + r[1::2]
    return r


def test_counts_follow_the_generator_formula():
    idx, counts = dy.train_subset_indices(_regimes(622, 689, 689), 200)
    assert counts == {"smooth_no_contact": 62, "static_sphere": 69, "moving_sphere": 69}
    assert len(idx) == 200 == len(set(idx)) and idx == sorted(idx)


def test_first_per_regime_in_file_order_and_deterministic():
    regs = _regimes(622, 689, 689, interleave=True)
    idx, counts = dy.train_subset_indices(regs, 200)
    assert idx == dy.train_subset_indices(regs, 200)[0]
    for reg, cnt in counts.items():
        expected = [i for i, r in enumerate(regs) if r == reg][:cnt]
        assert [i for i in idx if regs[i] == reg] == expected


@pytest.mark.parametrize("regs,n,msg", [
    (_regimes(622, 689, 689), 0, "too small"),
    (_regimes(622, 689, 689), 2, "too small"),
    (_regimes(10, 69, 69), 200, "needs 62 smooth_no_contact"),
    (_regimes(62, 69, 69) + ["cylinder_only"], 200, "regimes ['cylinder_only']"),
])
def test_bad_requests_fail(regs, n, msg):
    with pytest.raises(ValueError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        dy.train_subset_indices(regs, n)


def test_subset_split_keeps_every_per_trajectory_field_aligned():
    K, T = 7, 5
    data = {
        "V": torch.arange(K, dtype=torch.float32).view(K, 1, 1, 1).expand(K, T, 4, 3).clone(),
        "seeds": torch.arange(100, 100 + K),
        "regime": [f"r{i}" for i in range(K)],
        "ground_y": torch.arange(K, dtype=torch.float32),
        "H": 2, "W": 2, "dt": 0.01,
        "per_frame": torch.zeros(T),  # first dim is not K: must be left alone
    }
    idx = [1, 4, 6]
    out = dy.subset_split(data, idx)
    assert out["V"][:, 0, 0, 0].tolist() == [1.0, 4.0, 6.0]
    assert out["seeds"].tolist() == [101, 104, 106] and out["regime"] == ["r1", "r4", "r6"]
    assert out["ground_y"].tolist() == [1.0, 4.0, 6.0]
    assert (out["H"], out["W"], out["dt"]) == (2, 2, 0.01) and out["per_frame"].shape == (T,)
    assert data["V"].shape[0] == K  # input untouched
