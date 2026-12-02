# INVALIDATED (not deleted)

D3_ded_resid_tf_4step_rec_noise_s42 is not a distinct model.
- Tensor sha256 prefix 54166d1fa5ed is identical to D3_ded_resid_tf_2step_rec_s42.
- The run warm-starts from the 2-step checkpoint (scripts/run_phase2_dynamics.py, init_ckpt logic around L539-542 and the D3 4-step call near L2405).
- Saved best_epoch is 0, and best_val_rollout is identical to the 2-step value (val_h1_rmse_mm 1.123041033744812, val_h4_rmse_mm 8.71290397644043).
- Its eval JSON and canonical rows (test_id horizon-8 22.593345642089844 mm; test_ood horizon-8 35.9553108215332 mm) therefore describe the 2-step weights.

Other checkpoints checked (distinct tensor hashes): D0 1step 49ed17ee79cc, D0 2step deca0febdc20, D0 4step fadee1576108, D3 1step 6f3c28fc (prefix as printed), D3 2step 54166d1fa5ed.

Open: the cause of identical weights after one training epoch is unresolved. Check optimizer parameter groups and gradient flow before any rerun.

## Update 2026-12-02 (root cause identified)

The open question above is resolved. The identical D3 checkpoints are a best-checkpoint selection effect, not a gradient or optimizer bug. In finetune_d3_recursive (scripts/run_phase2_dynamics.py, about L1285-1500) the function computes a validation rollout of the warm-start weights before fine-tuning and sets best_score to that value, best_ep to 0, and best_state to a clone of the warm-start weights. best_state is only replaced when an epoch's val_rollout_gmean_mm is strictly lower than best_score. If no epoch improves, the saved checkpoint is the warm-start weights written under a new name, with best_epoch 0.

Evidence from the one-epoch diagnostic (warp_ops/diag2/run.log, A100): the 2-step recursive stage started at val_rollout_gmean_mm 25.53 and ended epoch 1 at 26.59; the 4-step stage started at 25.53 and ended epoch 1 at 35.38. Both were worse than the warm start, so both were discarded, and the saved 2-step and 4-step checkpoints carry the same tensor sha256 prefix (b940f088d67a) as the 1-step checkpoint. A fresh seeded initialization shares 0 of 111 tensors with these checkpoints, so the weights did change during training. Parameters are updated by loss.backward() and opt.step() in the normal path; no frozen-decoder or detached-gradient problem was found. The D3 1-step loss is a latent-space MSE and does not pass through the decoder.

The canonical-run D3 4-step duplicate has the same mechanism: its 8 recursive epochs never beat the 2-step validation score (best_epoch 0). The canonical 2-step checkpoint did improve (best_epoch 5), which is why canonical D3 1-step and 2-step differ.

Consequence: the D3 4-step row is still not a distinct model and must be reported as no recursive improvement over the 2-step weights. The real open problem is that recursive training worsens validation for D3, most visibly at 4 steps. Pre-registered hyperparameters were not retuned.

Fix in the scaled series (scripts/run_phase2_dynamics_big.py and big2.py): last-epoch weights are additionally saved as <tag>_final_s<seed>.pt and is_warm_start = (best_epoch == 0) is recorded in the checkpoint. Selection logic is unchanged.
