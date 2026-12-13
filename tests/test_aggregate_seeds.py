"""isambard/aggregate_seeds.py: exact copies of per-seed values, correct mean/std, every gap reported."""

import importlib.util
import json
import math
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "aggregate_seeds", Path(__file__).resolve().parents[1] / "isambard" / "aggregate_seeds.py"
)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)

STAGES = ("D3_ded_resid_tf_1step", "D3_ded_resid_tf_2step_rec", "D3_ded_resid_tf_4step_rec_noise")


def _write(run: Path, method: str, seed: int, base: float, horizons=agg.HORIZONS, splits=agg.SPLITS) -> None:
    """One eval file with value base*h for every split and horizon, plus a row that must be ignored."""
    run.mkdir(parents=True, exist_ok=True)
    rows = [
        {"method": method, "split": sp, "regime_subset": "all", "horizon": h, "seed": seed, "pos_rmse_mm": base * h}
        for sp in splits for h in horizons
    ]
    rows.append({"method": method, "split": "test_id", "regime_subset": "contact", "horizon": 1, "seed": seed,
                 "pos_rmse_mm": 999.0})
    (run / f"eval_{method}_s{seed}.json").write_text(json.dumps(rows))


def _complete_run(runs: Path, seed: int, base: float, exit_code: str = "0") -> Path:
    run = runs / f"cfg_s{seed}"
    for m in STAGES:
        _write(run, m, seed, base)
    (run / "exit_code").write_text(exit_code + "\n")
    return run


def _line(text: str, method: str, h: int, split: str = "test_id") -> list:
    block = text.split(f"### {split}")[1]
    line = next(l for l in block.splitlines() if l.startswith(f"| {method} | {h} |"))
    return [c.strip() for c in line.strip("|").split("|")]


def test_mean_std_and_exact_copies(tmp_path):
    for seed, v in ((42, 1.0), (43, 2.0), (44, 4.0)):
        _complete_run(tmp_path, seed, v)
    text = agg.render(tmp_path, ["cfg"], [42, 43, 44])
    cells = _line(text, STAGES[0], 1)
    assert cells[2:5] == ["1.0", "2.0", "4.0"] and cells[5] == "3"
    mu = 7.0 / 3.0
    sd = math.sqrt(((1 - mu) ** 2 + (2 - mu) ** 2 + (4 - mu) ** 2) / 2)
    assert math.isclose(float(cells[6]), mu, rel_tol=1e-12) and math.isclose(float(cells[7]), sd, rel_tol=1e-12)
    assert "999.0" not in text and "PROBLEM" not in text


def test_missing_seed_is_reported_not_filled(tmp_path):
    _complete_run(tmp_path, 42, 1.5)
    text = agg.render(tmp_path, ["cfg"], [42, 43])
    assert "PROBLEM: cfg_s43: no eval_*.json" in text
    cells = _line(text, STAGES[0], 1)
    assert cells[3] == "missing" and cells[4] == "1" and cells[6] == "n/a"


def test_wrong_seed_rows_are_rejected(tmp_path):
    _write(tmp_path / "cfg_s43", STAGES[0], 42, 1.5)  # file in the s43 folder claims seed 42
    text = agg.render(tmp_path, ["cfg"], [43], stages=("1step",), require_exit_code=False)
    assert "row seed 42 != 43" in text


def test_run_stopped_after_1step_is_a_problem(tmp_path):
    # Every seed stopped after the 1-step evaluation: no seed has 2-step or 4-step rows.
    for seed in (42, 43):
        _write(tmp_path / f"cfg_s{seed}", STAGES[0], seed, 1.0)
        (tmp_path / f"cfg_s{seed}" / "exit_code").write_text("0\n")
    text = agg.render(tmp_path, ["cfg"], [42, 43])
    assert "PROBLEM: cfg: no 2step evaluation in any seed" in text
    assert "PROBLEM: cfg: no 4step evaluation in any seed" in text
    assert "no 1step" not in text
    assert "PROBLEM" not in agg.render(tmp_path, ["cfg"], [42, 43], stages=("1step",))


def test_one_seed_missing_a_stage_is_a_problem(tmp_path):
    _complete_run(tmp_path, 42, 1.0)
    run = _complete_run(tmp_path, 43, 2.0)
    (run / f"eval_{STAGES[2]}_s43.json").unlink()
    text = agg.render(tmp_path, ["cfg"], [42, 43])
    assert f"PROBLEM: cfg: {STAGES[2]} test_id h=32 missing for seed(s) 43" in text


def test_missing_horizon_or_split_is_a_problem(tmp_path):
    for seed in (42, 43):
        _complete_run(tmp_path, seed, 1.0)
    _write(tmp_path / "cfg_s43", STAGES[1], 43, 1.0, horizons=(1, 4, 16), splits=("test_id",))
    text = agg.render(tmp_path, ["cfg"], [42, 43])
    assert f"PROBLEM: cfg: {STAGES[1]} test_id h=32 missing for seed(s) 43" in text
    assert f"PROBLEM: cfg: {STAGES[1]} test_ood h=1 missing for seed(s) 43" in text


def test_repeated_seed_is_refused(tmp_path):
    _complete_run(tmp_path, 42, 1.0)
    with pytest.raises(ValueError):
        agg.render(tmp_path, ["cfg"], [42, 42])
    with pytest.raises(SystemExit):
        agg.main([str(tmp_path), str(tmp_path / "out.md"), "--seeds", "42", "42", "--configs", "cfg"])


def test_unreadable_eval_file_is_a_problem_not_a_crash(tmp_path):
    run = _complete_run(tmp_path, 42, 1.0)
    (run / f"eval_{STAGES[1]}_s42.json").write_text('[{"method": "D3_ded_resid')  # as if caught mid-write
    text = agg.render(tmp_path, ["cfg"], [42])
    assert f"PROBLEM: cfg_s42/eval_{STAGES[1]}_s42.json: unreadable (JSONDecodeError)" in text


def test_exit_code_marker(tmp_path):
    _complete_run(tmp_path, 42, 1.0, exit_code="137")
    run = _complete_run(tmp_path, 43, 1.0)
    (run / "exit_code").unlink()
    text = agg.render(tmp_path, ["cfg"], [42, 43])
    assert "PROBLEM: cfg_s42: exit_code '137'" in text
    assert "PROBLEM: cfg_s43: no exit_code file" in text
    relaxed = agg.render(tmp_path, ["cfg"], [42, 43], require_exit_code=False)
    assert "cfg_s43: no exit_code" not in relaxed and "exit_code '137'" in relaxed


def test_main_exit_status(tmp_path):
    _complete_run(tmp_path, 42, 1.0)
    assert agg.main([str(tmp_path), str(tmp_path / "ok.md"), "--seeds", "42", "--configs", "cfg"]) == 0
    assert agg.main([str(tmp_path), str(tmp_path / "bad.md"), "--seeds", "42", "43", "--configs", "cfg"]) == 1


@pytest.mark.parametrize("content", ['{"rows": []}', '[1, 2]', '[{"split": "test_id", "regime_subset": "all", "seed": 42}]',
                                     '[{"method": "m", "split": "test_id", "regime_subset": "all", "horizon": "x", '
                                     '"seed": 42, "pos_rmse_mm": 1.0}]'])
def test_malformed_eval_content_is_a_problem_not_a_crash(tmp_path, content):
    run = _complete_run(tmp_path, 42, 1.0)
    (run / "eval_extra_s42.json").write_text(content)
    text = agg.render(tmp_path, ["cfg"], [42])
    assert "PROBLEM: cfg_s42/eval_extra_s42.json:" in text


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_value_is_a_problem_and_kept_out_of_the_mean(tmp_path, bad):
    _complete_run(tmp_path, 42, 1.0)
    run = _complete_run(tmp_path, 43, 2.0)
    p = run / f"eval_{STAGES[0]}_s43.json"
    rows = json.loads(p.read_text())
    rows[0]["pos_rmse_mm"] = float(bad.replace("Infinity", "inf"))  # test_id, h=1
    p.write_text(json.dumps(rows))  # json writes NaN / Infinity literals
    text = agg.render(tmp_path, ["cfg"], [42, 43])
    assert f"{STAGES[0]} test_id h=1 pos_rmse_mm is" in text
    assert f"PROBLEM: cfg: {STAGES[0]} test_id h=1 missing for seed(s) 43" in text
    cells = _line(text, STAGES[0], 1)
    assert cells[3] == "missing" and cells[4] == "1"


def test_unreadable_exit_code_is_a_problem_not_a_crash(tmp_path):
    run = _complete_run(tmp_path, 42, 1.0)
    (run / "exit_code").write_bytes(b"\xff\xfe\x00")  # not UTF-8
    text = agg.render(tmp_path, ["cfg"], [42])
    assert "PROBLEM: cfg_s42: exit_code unreadable" in text


def test_resume_runs_pass_with_their_stages(tmp_path):
    for seed in (42, 43):  # resume runs: 2-step and 4-step evals only
        for m in STAGES[1:]:
            _write(tmp_path / f"cfg_s{seed}", m, seed, 1.0)
        (tmp_path / f"cfg_s{seed}" / "exit_code").write_text("0\n")
    assert "no 1step evaluation" in agg.render(tmp_path, ["cfg"], [42, 43])
    assert "PROBLEM" not in agg.render(tmp_path, ["cfg"], [42, 43], stages=("2step", "4step"))
