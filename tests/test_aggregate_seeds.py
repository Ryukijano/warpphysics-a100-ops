"""isambard/aggregate_seeds.py: exact copies of per-seed values, correct mean/std, missing runs reported."""

import importlib.util
import json
import math
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "aggregate_seeds", Path(__file__).resolve().parents[1] / "isambard" / "aggregate_seeds.py"
)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)


def _write(run: Path, method: str, seed: int, vals: dict) -> None:
    run.mkdir(parents=True, exist_ok=True)
    rows = [
        {"method": method, "split": "test_id", "regime_subset": "all", "horizon": h, "seed": seed, "pos_rmse_mm": v}
        for h, v in vals.items()
    ]
    rows.append({"method": method, "split": "test_id", "regime_subset": "contact", "horizon": 1, "seed": seed,
                 "pos_rmse_mm": 999.0})  # must be ignored
    (run / f"eval_{method}_s{seed}.json").write_text(json.dumps(rows))


def test_mean_std_and_exact_copies(tmp_path):
    for seed, v in ((42, 1.0), (43, 2.0), (44, 4.0)):
        _write(tmp_path / f"cfg_s{seed}", "D3_ded_resid_tf_1step", seed, {1: v, 32: 10.0 * v})
    text = agg.render(tmp_path, ["cfg"], [42, 43, 44])
    line = next(l for l in text.splitlines() if l.startswith("| D3_ded_resid_tf_1step | 1 |"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[2:5] == ["1.0", "2.0", "4.0"] and cells[5] == "3"
    mu = 7.0 / 3.0
    sd = math.sqrt(((1 - mu) ** 2 + (2 - mu) ** 2 + (4 - mu) ** 2) / 2)
    assert math.isclose(float(cells[6]), mu, rel_tol=1e-12) and math.isclose(float(cells[7]), sd, rel_tol=1e-12)
    assert "999.0" not in text and "PROBLEM" not in text


def test_missing_seed_is_reported_not_filled(tmp_path):
    _write(tmp_path / "cfg_s42", "D0_cnn_1step_tf", 42, {1: 1.5})
    text = agg.render(tmp_path, ["cfg"], [42, 43])
    assert "PROBLEM: cfg_s43: no eval_*.json" in text
    line = next(l for l in text.splitlines() if l.startswith("| D0_cnn_1step_tf | 1 |"))
    assert "missing" in line and "| 1 |" in line and line.rstrip().endswith("| n/a |")


def test_wrong_seed_rows_are_rejected(tmp_path):
    _write(tmp_path / "cfg_s43", "D0_cnn_1step_tf", 42, {1: 1.5})  # file in the s43 folder claims seed 42
    text = agg.render(tmp_path, ["cfg"], [43])
    assert "row seed 42 != 43" in text
