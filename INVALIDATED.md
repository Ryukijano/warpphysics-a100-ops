# INVALIDATED (not deleted)

D3_ded_resid_tf_4step_rec_noise_s42 is not a distinct model.
- Tensor sha256 prefix 54166d1fa5ed is identical to D3_ded_resid_tf_2step_rec_s42.
- The run warm-starts from the 2-step checkpoint (scripts/run_phase2_dynamics.py, init_ckpt logic around L539-542 and the D3 4-step call near L2405).
- Saved best_epoch is 0, and best_val_rollout is identical to the 2-step value (val_h1_rmse_mm 1.123041033744812, val_h4_rmse_mm 8.71290397644043).
- Its eval JSON and canonical rows (test_id horizon-8 22.593345642089844 mm; test_ood horizon-8 35.9553108215332 mm) therefore describe the 2-step weights.

Other checkpoints checked (distinct tensor hashes): D0 1step 49ed17ee79cc, D0 2step deca0febdc20, D0 4step fadee1576108, D3 1step 6f3c28fc (prefix as printed), D3 2step 54166d1fa5ed.

Open: the cause of identical weights after one training epoch is unresolved. Check optimizer parameter groups and gradient flow before any rerun.
