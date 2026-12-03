# Partial rerun, 2026-12-03 (stopped when credits reached 0.00)

One A100x4 instance, one job per GPU. Promotional credits ran out at about 03:03 UTC and the instance was removed. Only the 1-step teacher-forced stage finished (and was evaluated) for each job. The 2-step and 4-step stages of these reruns were cut off and are NOT reported. No credits were bought and billing was not enabled.

Metric: pos_rmse_mm, regime_subset all, read from eval_*.json. Cells are horizon 1 / 8 / 32 frames. Full rows are in the Qualia workspace at artifacts/rerun_dec3/rerun_1step_eval_summary.csv.

| run | test_id h1 / h8 / h32 | test_ood h1 / h8 / h32 |
|---|---|---|
| d0_192_v1_rerun (D0 CNN, base ch 192) | 0.83 / 20.27 / 135.53 | 1.15 / 29.85 / 228.45 |
| d3_512_v1 (earlier run, for reference) | 1.11 / 24.73 / 154.00 | 1.55 / 32.14 / 205.81 |
| d3_512_v2_rerun | 1.03 / 20.10 / 114.35 | 1.45 / 29.65 / 191.21 |
| d3_768_v1_rerun | 1.13 / 26.00 / 198.55 | 1.58 / 33.52 / 224.53 |
| d3_768_v2_rerun | 1.07 / 23.93 / 145.26 | 1.50 / 31.28 / 213.82 |

## Configuration used (reconstructed, original launch flags were not recoverable)

Script scripts/run_phase2_dynamics_big2.py, --stage d0_d3, seed 42, one GPU per job.

d3_512_v2_rerun: d-model 512, 8 layers, 8 heads, batch-mult 8.0 (bs 1024), 5 epochs 1-step, 2 recursive epochs, data cloth_v2 with e1_v2 and phase2_reps_v2 caches.

d3_768_v2_rerun: d-model 768, 8 layers, 12 heads, batch-mult 8.0 (bs 1024), 3 epochs 1-step, 2 recursive epochs, same v2 data and caches.

d3_768_v1_rerun: d-model 768, 8 layers, 12 heads, batch-mult 2.0 (bs 256), 25 epochs 1-step, cloth_v1.

d0_192_v1_rerun: cnn-base-ch 192, batch-mult 2.0 (bs 256), 30 epochs 1-step, cloth_v1.

dyn_params match the earlier logs (37,152,272 for 512; 83,450,128 for 768). The number of attention heads of the earlier runs could not be recovered, so heads here are an assumption (8 and 12).

## Caveats

Single seed, 1-step checkpoints only. Do not read these as final D3 or D0 results.

v1 versus v2 rows also differ in epochs and batch size, so the data-scale effect is confounded with training budget.

Earlier attempts in the same folder (_pilot_only_*, _wrong_bs_*, _aborted_*) were stopped on purpose after launch mistakes (missing --stage, wrong batch multiplier) and are not results.
