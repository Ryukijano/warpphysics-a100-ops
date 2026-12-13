"""isambard/r1_resume_all.sh (dry run): SEED is validated, and existing run folders are not reused."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash not available")


def _run(tmp_path: Path, **env) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if k not in ("SEED", "FULL", "RUN_FILTER", "EVAL1STEP", "GRAD_CKPT")}
    e.update(WP_ROOT=str(tmp_path).replace("\\", "/"), WP_REPO=str(REPO).replace("\\", "/"), **env)
    return subprocess.run([BASH, "isambard/r1_resume_all.sh"], cwd=REPO, env=e, capture_output=True, text=True)


@pytest.mark.parametrize("seed", ["042", "-1", "4.2", "abc", "4 2"])
def test_bad_seed_is_refused_before_any_command(tmp_path, seed):
    p = _run(tmp_path, FULL="1", SEED=seed)
    assert p.returncode == 2, p.stderr
    assert "not a plain non-negative integer" in p.stderr and "sbatch" not in p.stdout


@pytest.mark.parametrize("seed", ["4294967296", "9999999999", "18446744073709551617"])
def test_seed_above_numpy_range_is_refused(tmp_path, seed):
    p = _run(tmp_path, FULL="1", SEED=seed)
    assert p.returncode == 2, p.stderr
    assert "above 4294967295" in p.stderr and "sbatch" not in p.stdout


@pytest.mark.parametrize("seed", ["0", "4294967295"])
def test_seed_range_edges_are_accepted(tmp_path, seed):
    p = _run(tmp_path, FULL="1", SEED=seed, RUN_FILTER="d0_192_v1_rerun")
    assert p.returncode == 0, p.stderr
    assert f"_s{seed}" in p.stdout


def test_good_seed_dry_run(tmp_path):
    p = _run(tmp_path, FULL="1", SEED="43", RUN_FILTER="d0_192_v1_rerun")
    assert p.returncode == 0, p.stderr
    assert "d0_192_v1_rerun_gh200_full_s43" in p.stdout and "--seed\\ 43" in p.stdout


def test_existing_run_folder_is_skipped(tmp_path):
    (tmp_path / "runs" / "d0_192_v1_rerun_gh200_full_s43").mkdir(parents=True)
    p = _run(tmp_path, FULL="1", SEED="43", RUN_FILTER="d0_192_v1_rerun")
    assert p.returncode == 1
    assert "SKIP d0_192_v1_rerun_gh200_full_s43" in p.stderr and "sbatch" not in p.stdout
