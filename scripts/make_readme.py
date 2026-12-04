import csv, os
H = os.path.expanduser("~")
def rows(p): return list(csv.DictReader(open(p)))
can = rows("/tmp/wp/results/phase2_canonical_summary.csv")
rer = rows(H + "/artifacts/rerun_dec3/rerun_1step_eval_summary.csv")
def v(rs, **kw):
    m = [r for r in rs if all(r[k] == str(x) for k, x in kw.items())]
    assert len(m) == 1, (kw, len(m))
    return "%.2f" % float(m[0]["pos_rmse_mm"])
hs = (1, 8, 32)
t1 = ["| Method | " + " | ".join("ID h%d" % h for h in hs) + " | " + " | ".join("OOD h%d" % h for h in hs) + " |", "|---|" + "---:|" * 6]
for m in ["D0_cnn_1step_tf", "D0_cnn_2step_rec", "D0_cnn_4step_rec_noise", "D1_direct_abs_tf", "D2_abs_resid_tf", "D3_ded_resid_tf_1step", "D3_ded_resid_tf_2step_rec", "D3_ded_resid_tf_4step_rec_noise"]:
    c = [v(can, method=m, split=s, regime_subset="all", horizon=h) for s in ("test_id", "test_ood") for h in hs]
    t1.append("| `%s`%s | " % (m, " †" if "4step_rec_noise" in m and m.startswith("D3") else "") + " | ".join(c) + " |")
t2 = list(t1[:2])
for r in ["d0_192_v1_rerun", "d3_512_v1", "d3_512_v2_rerun", "d3_768_v1_rerun", "d3_768_v2_rerun"]:
    mm = "D0_cnn_1step_tf" if r.startswith("d0") else "D3_ded_resid_tf_1step"
    c = [v(rer, run=r, method=mm, split=s, regime_subset="all", horizon=h) for s in ("test_id", "test_ood") for h in hs]
    t2.append("| `%s` | " % r + " | ".join(c) + " |")
R = """# WarpPhysics: latent dynamics for cloth

Experiments on learning fast surrogate dynamics for simulated cloth in a learned latent space. The repository holds the experiment code, run records, evaluation tables, rollout visualisations and the integrity audits for the Phase 2 runs. Compute was a single A100-80GB per job on the Quadrillion Qualia platform.

**Status: research code and a results record, not a finished benchmark.** All numbers come from a single training seed (42) unless a table says otherwise. Please read [Limitations](#limitations) before citing anything. To continue the work, start with [HANDOFF.md](HANDOFF.md).

![Ground truth versus model rollouts, in-distribution](figures/test_id_traj0_t40_gt_vs_models.gif)
![Ground truth versus model rollouts, out-of-distribution](figures/test_ood_traj0_t40_gt_vs_models.gif)

## What was compared

Four dynamics models predict the next cloth state in a compressed representation, each trained with 1-step, and in some cases 2-step and 4-step, recursive rollout objectives.

- **D0** is a CNN dynamics model.
- **D1** and **D2** are Transformers on absolute-state latents.
- **D3** is a Transformer on the latents of a residual VAE.

Method names in the tables below are the identifiers used in the result files. Cloth trajectories are procedurally simulated; datasets are not redistributed here. `docs/license-clearance.md` records which third-party datasets and code were checked and why none of that data is used.

## Results (canonical run, seed 42)

Position RMSE in millimetres, all contact regimes, at rollout horizons 1, 8 and 32 steps, on the in-distribution (ID) and out-of-distribution (OOD) test splits. Values are rounded to two decimals from `results/phase2_canonical_summary.csv` (96 rows, which also holds velocity RMSE and horizons 2, 4 and 16). That file was transcribed by hand and then diffed programmatically against the original export on 2026-12-04: all 96 rows match.

""" + "\n".join(t1) + """

† `D3_ded_resid_tf_4step_rec_noise` is not a distinct model: it saved the warm-start (2-step) weights, because no recursive epoch improved on the warm-start validation score. Treat it as a duplicate of the 2-step row. Details in [INVALIDATED.md](INVALIDATED.md).

At horizon 1, D0 and D3 are around 1 mm in distribution, while D1 and D2 are around 9 to 11 mm. At horizon 32 every method is above 100 mm in distribution and above 250 mm out of distribution. These are open-loop rollouts, and none of the models is accurate over long horizons.

## Scaled-data and larger-model reruns (1-step stage only)

A second series trained D0 and D3 on a 2000-trajectory dataset (`cloth_v2`) and with different model widths. On 2026-12-03 a rerun was cut short when compute credits ran out, so only the 1-step stage finished; the 2-step and 4-step stages did not. Position RMSE in millimetres, same layout as above, from `results/rerun_1step_eval_summary.csv`:

""" + "\n".join(t2) + """

Run names encode model width (`512`, `768`, `192`) and data version (`v1`, `v2`). The `v2` runs use a larger batch than the `v1` runs, so data size and batch size are confounded in these rows. More detail, including the reconstructed run configuration, is in `results/RERUN_2026-12-03_partial.md`. The full scaled-series evaluation (1188 rows, seeds 42 and 43 for some runs) is in `results/scaled_v2_eval_summary.csv`.

## Limitations

- Single training seed for the canonical tables, so differences of a few percent between methods are not established as real.
- The 2-step and 4-step stages of the 2026-12-03 rerun never completed.
- D3 4-step recursive training did not improve validation error at any epoch in the canonical run, and recursive training worsened D3 validation at 4 steps. This is an open problem, not a result.
- Held-out splits are drawn from the same simulator, so these results say nothing about real cloth.
- Hyperparameters were fixed in advance and not tuned per method.

## Layout

| Path | Contents |
|---|---|
| `scripts/` | Data generation, representation learning, dynamics training, evaluation, plotting and upload scripts |
| `src/warpphysics/` | Models, physics helpers and metrics |
| `tests/` | Unit tests for models and physics |
| `results/` | Evaluation CSVs, run status and the partial rerun note |
| `figures/` | Rollout GIFs and `printable/` contact sheets and a PDF of the same rollouts |
| `docs/` | Experiment ledger, E0 solver convergence, licence clearance |
| `warp_ops/` | Latent-cache generation, dataset merge, checkpoint audit and the Qualia SDK shim |
| top level | Qualia run scripts, `HANDOFF.md`, `INVALIDATED.md`, `STATUS_2026-12-02.md` |

Training scripts expect `PYTHONPATH=src` and, on Qualia, the stand-in `qualia.py` shim. The datasets (about 7 GB) and the 7.9 GB of checkpoints are not in this repository. The checkpoints, raw rollout tensors and a manifest with SHA-256 hashes are on Hugging Face: https://huggingface.co/Ryukijano/warpphysics-phase2-checkpoints

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Author

Gyanateet Dutta ([@Ryukijano](https://github.com/Ryukijano)), MSc Computer Science and AI, University of Leeds; AimsGroup.
"""
open("/tmp/wp/README.md", "w").write(R)
print(len(R), "chars"); print("\n".join(t1)); print("\n".join(t2))
