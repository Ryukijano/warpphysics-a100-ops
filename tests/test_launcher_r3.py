"""isambard/r3_batch_data.sh (dry run): the approved C1-C3 flags, seed checks, existing runs skipped."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")


def _launch(tmp_path: Path, **env) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if k not in ("SEED", "CELL")}
    e.update(WP_ROOT=str(tmp_path).replace("\\", "/"), WP_REPO=str(REPO).replace("\\", "/"), **env)
    return subprocess.run([BASH, "isambard/r3_batch_data.sh"], cwd=REPO, env=e, capture_output=True, text=True)


@pytest.mark.skipif(BASH is None, reason="bash not available")
def test_launcher_dry_run_flags(tmp_path):
    p = _launch(tmp_path, SEED="43")
    assert p.returncode == 0, p.stderr
    lines = [l for l in p.stdout.splitlines() if l.startswith("sbatch")]
    assert len(lines) == 3
    c1, c2, c3 = lines
    for l in lines:
        assert "--d-model\\ 768" in l and "--grad-ckpt" in l and "--seed\\ 43" in l and "--mem=230000M" in l
        assert "ONLY=d3" in l and "cloth_v2" in l
    assert "d3_768_v2_bd_C1_s43" in c1 and "--batch-mult\\ 2.0\\ --epochs-tf\\ 3\\ --rec-epochs-d3\\ 2" in c1
    assert "--train-subset" not in c1
    assert "d3_768_v2_bd_C2_s43" in c2 and "--train-subset\\ 200\\ --batch-mult\\ 8.0\\ --epochs-tf\\ 30\\ --rec-epochs-d3\\ 20" in c2
    assert "d3_768_v2_bd_C3_s43" in c3 and "--train-subset\\ 200\\ --batch-mult\\ 2.0\\ --epochs-tf\\ 30\\ --rec-epochs-d3\\ 20" in c3


@pytest.mark.skipif(BASH is None, reason="bash not available")
@pytest.mark.parametrize("env,code,msg", [
    ({}, 2, "SEED is required"),
    ({"SEED": "042"}, 2, "not a plain non-negative integer"),
    ({"SEED": "4294967296"}, 2, "above 4294967295"),
    ({"SEED": "42", "CELL": "C9"}, 2, "matches no cell"),
])
def test_launcher_refusals(tmp_path, env, code, msg):
    p = _launch(tmp_path, **env)
    assert p.returncode == code and msg in p.stderr and "sbatch" not in p.stdout


@pytest.mark.skipif(BASH is None, reason="bash not available")
def test_launcher_skips_existing_run(tmp_path):
    (tmp_path / "runs" / "d3_768_v2_bd_C2_s44").mkdir(parents=True)
    p = _launch(tmp_path, SEED="44")
    assert p.returncode == 1 and "SKIP d3_768_v2_bd_C2_s44" in p.stderr
    assert sum(l.startswith("sbatch") for l in p.stdout.splitlines()) == 2
