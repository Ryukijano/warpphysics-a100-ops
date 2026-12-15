"""isambard/r4_physics_check.sh (dry run): the design's runs, seed checks, finished and failed outputs, RECLAIM."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
RUNS = ("d3_768_v2_rerun_gh200_full_gc_s{}", "d3_768_v2_bd_C1_s{}", "d3_768_v1_rerun_gh200_full_s{}",
        "d0_192_v1_rerun_gh200_full_s{}")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash not available")


def _make_runs(root: Path, seed: int, skip: str = "") -> None:
    for pat in RUNS:
        run = pat.format(seed)
        if run == skip:
            continue
        d = root / "runs" / run
        d.mkdir(parents=True)
        for i in range(6):
            (d / f"ckpt{i}_s{seed}.pt").write_text("x")
        for i in range(3):
            (d / f"eval_{i}_s{seed}.json").write_text("[]")


def _launch(root: Path, *args: str, **env) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if k not in ("SEED", "RUN", "RECLAIM")}
    e.update(WP_ROOT=str(root).replace("\\", "/"), WP_REPO=str(REPO).replace("\\", "/"), **env)
    return subprocess.run([BASH, "isambard/r4_physics_check.sh", *args], cwd=REPO, env=e, capture_output=True,
                          text=True)


def _sbatch(p):
    return [ln for ln in p.stdout.splitlines() if ln.startswith("sbatch")]


def test_dry_run_lists_the_four_runs(tmp_path):
    _make_runs(tmp_path, 43)
    p = _launch(tmp_path, SEED="43")
    assert p.returncode == 0, p.stderr
    lines = _sbatch(p)
    assert len(lines) == 4
    for pat, ln in zip(RUNS, lines):
        assert f"RUN_NAME={pat.format(43)}" in ln and "WP_REPO=" in ln and "--gpus=1" in ln and ln.endswith("--job ")


@pytest.mark.parametrize("env,msg", [
    ({}, "SEED is required"),
    ({"SEED": "45"}, "seeds 42, 43 and 44 only"),
    ({"SEED": "42", "RUN": "nope"}, "is not one of the design's runs"),
])
def test_refusals(tmp_path, env, msg):
    p = _launch(tmp_path, **env)
    assert p.returncode == 2 and msg in p.stderr and not _sbatch(p)


def test_unfinished_training_run_is_skipped(tmp_path):
    _make_runs(tmp_path, 42)
    (tmp_path / "runs" / RUNS[1].format(42) / "exit_code").write_text("1\n")
    p = _launch(tmp_path, SEED="42")
    assert p.returncode == 1 and f"SKIP {RUNS[1].format(42)}: exit_code is not 0" in p.stderr
    assert len(_sbatch(p)) == 3


def test_finished_output_is_never_reclaimed(tmp_path):
    _make_runs(tmp_path, 44)
    out = tmp_path / "physics_check" / RUNS[0].format(44)
    out.mkdir(parents=True)
    (out / "physics_check.json").write_text("{}")
    (out / "exit_code").write_text("0\n")
    p = _launch(tmp_path, SEED="44", RECLAIM="1")
    assert p.returncode == 1 and "already done" in p.stderr
    assert len(_sbatch(p)) == 3 and out.is_dir()


def test_failed_output_needs_reclaim_and_dry_run_moves_nothing(tmp_path):
    _make_runs(tmp_path, 42)
    out = tmp_path / "physics_check" / RUNS[1].format(42)
    out.mkdir(parents=True)
    (out / "exit_code").write_text("1\n")
    p = _launch(tmp_path, SEED="42")
    assert p.returncode == 1 and "RECLAIM=1 moves it aside" in p.stderr and len(_sbatch(p)) == 3
    p = _launch(tmp_path, SEED="42", RECLAIM="1")
    assert p.returncode == 0, p.stderr
    assert "(dry run) would move" in p.stdout and len(_sbatch(p)) == 4
    assert out.is_dir() and not (tmp_path / "physics_check_failed").exists()
