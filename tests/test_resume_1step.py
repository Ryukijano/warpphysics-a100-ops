"""--init-1step validation in scripts/run_phase2_dynamics_big2.py (synthetic checkpoints, CPU only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
dy = pytest.importorskip("run_phase2_dynamics_big2")

RES_CH = 16
SMALL_T = dict(d_model=64, n_layers=2, n_heads=4)


@pytest.fixture(autouse=True)
def _small_transformer():
    saved = dict(dy.BIG_T)
    dy.BIG_T.clear()
    dy.BIG_T.update(SMALL_T)
    yield
    dy.BIG_T.clear()
    dy.BIG_T.update(saved)


def _d3_ckpt(path: Path, **overrides) -> Path:
    model = dy.DedicatedResidualLatentTransformer(abs_latent_ch=16, res_latent_ch=RES_CH, **SMALL_T)
    meta = {
        "tag": "D3_ded_resid_tf_1step", "arch": "D3", "res_ch": RES_CH, "seed": 42,
        "best_epoch": 3, "is_warm_start": False, "best_val_rollout": {"val_h1_rmse_mm": 1.0},
        "gpu_hours": 0.5, "peak_vram_mb": 100.0, "train_seconds": 1800.0,
        "state_dict": model.state_dict(),
    }
    meta.update(overrides)
    torch.save(meta, path)
    return path


def test_valid_checkpoint_returns_metadata_and_provenance(tmp_path):
    ck = _d3_ckpt(tmp_path / "D3_ded_resid_tf_1step_s42.pt")
    m = dy.load_resume_1step("D3", ck, 42, RES_CH, tmp_path)
    assert m["ckpt_path"] == str(ck)
    assert m["gpu_hours"] == 0.5
    rec = json.loads((tmp_path / "resume_1step.json").read_text())
    assert len(rec["sha256"]) == 64 and rec["best_epoch"] == 3


@pytest.mark.parametrize(
    "overrides, msg",
    [
        ({"seed": 43}, "seed"),
        ({"arch": "D0"}, "arch"),
        ({"tag": "D3_ded_resid_tf_2step_rec"}, "tag"),
        ({"res_ch": 8}, "res_ch"),
        ({"is_final": True}, "_final_"),
    ],
)
def test_mismatched_metadata_is_rejected(tmp_path, overrides, msg):
    ck = _d3_ckpt(tmp_path / "ck.pt", **overrides)
    with pytest.raises(ValueError, match=msg):
        dy.load_resume_1step("D3", ck, 42, RES_CH, tmp_path)


def test_width_mismatch_is_rejected(tmp_path):
    ck = _d3_ckpt(tmp_path / "ck.pt")
    dy.BIG_T.update(d_model=128)
    with pytest.raises(RuntimeError):
        dy.load_resume_1step("D3", ck, 42, RES_CH, tmp_path)


def test_head_count_mismatch_is_rejected_when_recorded(tmp_path):
    # n_heads does not change parameter shapes, so only the recorded model_config can catch it.
    ck = _d3_ckpt(tmp_path / "ck.pt", model_config={**dy._model_config("D3")})
    dy.BIG_T.update(n_heads=8)
    with pytest.raises(ValueError, match="model_config"):
        dy.load_resume_1step("D3", ck, 42, RES_CH, tmp_path)


def test_matching_model_config_is_checked(tmp_path):
    ck = _d3_ckpt(tmp_path / "ck.pt", model_config={**dy._model_config("D3")})
    dy.load_resume_1step("D3", ck, 42, RES_CH, tmp_path)
    rec = json.loads((tmp_path / "resume_1step.json").read_text())
    assert rec["model_config_checked"] is True and "unverified" not in rec


def test_missing_model_config_is_recorded_as_unverified(tmp_path):
    ck = _d3_ckpt(tmp_path / "ck.pt")  # like the 2026-12-03 checkpoints: no model_config
    dy.load_resume_1step("D3", ck, 42, RES_CH, tmp_path)
    rec = json.loads((tmp_path / "resume_1step.json").read_text())
    assert rec["model_config_checked"] is False and "n_heads" in rec["unverified"]


def test_provenance_note_matches_eval_only_mode(tmp_path):
    ck = _d3_ckpt(tmp_path / "ck.pt")
    vae = tmp_path / "vae.pt"
    vae.write_bytes(b"x")
    m = dy.load_resume_1step("D3", ck, 42, RES_CH, tmp_path, evaluated_here=True, vae_paths=[vae])
    rec = json.loads((tmp_path / "resume_1step.json").read_text())
    assert "evaluated in this run" in rec["note"] and "not retrained or re-evaluated" not in rec["note"]
    assert rec["vae_files_now"] == {str(vae): "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"}
    assert m["sha256"] == rec["sha256"]
    dy.load_resume_1step("D3", ck, 42, RES_CH, tmp_path)
    rec = json.loads((tmp_path / "resume_1step.json").read_text())
    assert "not retrained or re-evaluated" in rec["note"]
