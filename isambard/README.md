# Isambard-AI (GH200) job kit: finishing the scaled Phase 2 rerun

Written 2026-12-04. Purpose: HANDOFF.md "What is left" item 1, finishing the 2-step and 4-step stages of the four 2026-12-03 reruns, on Isambard-AI project u6xn. The kit ran end to end on 2026-12-04; results, job IDs and caveats are in [RESULTS_2026-12-04_gh200_resume.md](RESULTS_2026-12-04_gh200_resume.md). Read [HANDOFF.md](../HANDOFF.md) and [INVALIDATED.md](../INVALIDATED.md) first.

## Layout on the cluster

Everything lives under `/projects/u6xn/warpphysics/`; no other folder under `/projects/u6xn` is touched.

| Path | Contents |
|---|---|
| `repo/` | clone of this repository; `repo/data` and `repo/artifacts` are symlinks to the folders below |
| `data/` | regenerated `cloth_v1/`, `cloth_v2/` |
| `ckpt_hf/` | download from `Ryukijano/warpphysics-phase2-checkpoints` (VAEs, `rerun_dec3/` 1-step checkpoints) |
| `artifacts/` | latent caches `e1/`, `phase2_reps/`, `e1_v2/`, `phase2_reps_v2/` |
| `runs/` | one new folder per job, each with `stamp.txt` (git head, container, torch, GPU, C-kernel status) |
| `logs/` | Slurm output |
| `venv/` | `--system-site-packages` venv created inside `pytorch_26.09-py3.sif` |

Slurm conventions follow the other u6xn projects: `--nodes=1`, `--gpus=N`, `--time` required, no account, partition or gres lines, `apptainer exec --nv` with explicit binds.

## Order

| Step | Who / where | Command | Needs |
|---|---|---|---|
| 0 | Yana, laptop | `clifton auth`, then `ssh u6xn.aip2.isambard` | |
| 1 | login node | `git clone https://github.com/Ryukijano/warpphysics-a100-ops /projects/u6xn/warpphysics/repo` then `bash repo/isambard/setup_env.sh` | 0 |
| 2 | Slurm, 1 GPU, ≤1 h | `sbatch repo/isambard/s0_smoke.sbatch` | 1 |
| 3 | login node | `bash repo/isambard/fetch_checkpoints.sh` (needs a Hugging Face login on the cluster; check with `apptainer exec <sif> hf auth whoami`) | 1 |
| 4 | Slurm, ≤12 h | `sbatch repo/isambard/e0_data.sbatch` | 2 passed |
| 5 | Slurm, 1 GPU, ≤4 h | `sbatch repo/isambard/c0_caches.sbatch` | 3, 4 |
| 6 | login node | `bash repo/isambard/r1_resume_all.sh` (dry run), then `--submit` | 2, 5; owner approval |

Step 2 runs the unit tests and `smoke_pipeline.py`: a tiny dataset from the real generator, random VAEs, latent caches, a 1-epoch D0 and D3 run, and a `--init-1step` resume of each. It checks mechanics only. Its numbers mean nothing.

Step 3's `verify_hf_download.py` hashes every downloaded file against `MANIFEST.json` and reports where it found the VAEs and the four 1-step checkpoints. The repository layout it expects (`e1/`, `phase2_reps/`, `rerun_dec3/<run>/`) is inferred from `scripts/upload_to_hf.py` and has not been checked against the live repository. If it reports `ABSENT`, it prints the manifest paths to use instead.

Step 6 submits one job per run, one GPU each, with the flags from HANDOFF.md's run table and `--init-1step` pointing at that run's downloaded checkpoint. Only the 2-step and 4-step stages train and are evaluated; `resume_1step.json` in the run folder records which checkpoint (path, sha256, best_epoch) the stages started from. `FULL=1 bash repo/isambard/r1_resume_all.sh` instead retrains every stage from scratch on GH200.

HANDOFF item 3 (training-set size against batch size): `SEED=<n> bash repo/isambard/r3_batch_data.sh` (dry run), then `--submit`, submits cells C1–C3 of the approved 2×2 in [`DESIGN_2026-12-13_batch_vs_data.md`](DESIGN_2026-12-13_batch_vs_data.md). C2 and C3 use `--train-subset 200`, a regime-stratified subset of the v2 train split recorded in each run's `train_subset.json`.

## Changes made for this kit (2026-12-04)

- `cloth_solver.py`: the committed `_libxpbd.so` is an x86-64 Linux build. On aarch64 (and Windows) `ctypes` raised `OSError` and every simulation call failed: 6 of the 15 tests failed on Windows before this change. The loader now tries `_libxpbd.<machine>.so` first, then `_libxpbd.so`. If neither loads, it warns and uses the PyTorch sweep, or raises if `WARPPHYSICS_REQUIRE_XPBD_C=1` (which `e0_data.sbatch` sets).
- `scripts/build_xpbd.sh`: builds `_libxpbd.<machine>.so` with `-ffp-contract=off` (see the comment there on FMA).
- `tests/test_physics.py`: the C-vs-PyTorch parity test now skips when no kernel loads; before, it compared the PyTorch sweep with itself and passed.
- `scripts/run_phase2_dynamics_big2.py`: new `--init-1step CKPT` (requires `--stage d0_d3` and `ONLY=d0|d3`). It skips 1-step training and evaluation after checking the checkpoint's arch, tag, seed, residual channels, and a strict weight load into the model built from the current width flags. Training, selection and evaluation code are unchanged.
- `scripts/run_phase2_dynamics_big2.py`: `--eval-1step-only` (with `--init-1step`) evaluates the downloaded checkpoint on this run's test splits and stops, giving a same-data GH200 1-step row. `--grad-ckpt` turns on activation checkpointing in the D3 transformer (`residual_models.py`; off by default; `tests/test_grad_ckpt.py` checks that outputs and gradients are unchanged). Launcher switches: `EVAL1STEP=1`, `GRAD_CKPT=1`, `RUN_FILTER=<run>`, `MEM=<sbatch --mem>`. Results: [RESULTS_2026-12-04_gh200_resume.md](RESULTS_2026-12-04_gh200_resume.md).
- `warp_ops/shim/qualia.py`: creates its output folder (a fresh clone has no `warp_ops/results/`, so the first table write crashed after training) and honours `WARPPHYSICS_QUALIA_DIR`.
- `isambard/rebuild_latent_caches.py`: rebuilds all latent caches from given VAEs. Needed because the caches were not uploaded, and `warp_ops/gen_v2_latents.py` writes neither the v2 validation residual latents nor the VAE copies that the HANDOFF v2 flags point to.

## Inference figures

[`render_inference.py`](render_inference.py) renders one saved test window as a GIF with five panels: the reference solver, velocity + gravity extrapolation, the 1-step model, the 4-step recursive model, and the 4-step model's per-vertex error. It also writes a per-step RMSE plot. Each rollout starts from the true state at frame 40 and runs 32 autoregressive steps (0.53 s at 60 Hz). Predictions that leave the frame are clipped to a box around the reference cloth; the RMSE in each panel title is unclipped.

[`figures/`](figures) holds three windows, rendered on 2026-12-04:
- d3_768_v2, test_id, moving sphere;
- d0_192_v1, test_id, moving sphere;
- d3_768_v2, test_ood, static sphere.

Each is one window out of 190 (test_id) or 240 (test_ood), from a single seed, so use the tables in RESULTS_2026-12-04_gh200_resume.md for any comparison.

[`render_cells.py`](render_cells.py) renders the batch-vs-data cells C0-C3 (seed 42) on one window: the reference solver and each cell's 4-step recursive model, coloured by per-vertex error on one shared scale, plus a per-step RMSE plot. `figures/bd_cells_s42_test_id_moving_sphere.gif` (test_id_traj25_t40) and `figures/bd_cells_s42_test_ood_static_sphere.gif` (test_ood_traj4_t40) were rendered on 2026-12-13. They are single windows from a single seed; use RESULTS_2026-12-13_gh200_batch_vs_data.md for any comparison.

## Caveats to carry into any write-up

- **Mixed provenance in resume runs.** The 1-step checkpoints were trained on Qualia A100s on the original datasets; the 2-step and 4-step stages would train on GH200 on regenerated datasets and caches. The original datasets were never stored, so bit-identity cannot be checked. The aarch64 C kernel and GH200 bf16/TF32 arithmetic may differ slightly from the A100 build. Report resume rows as "1-step on A100 (Qualia), 2/4-step on GH200", or use `FULL=1` for a single-platform series.
- Single seed (42) throughout, and the v1/v2 batch-size confound (HANDOFF.md items 2 and 3) is untouched by these runs.
- D3 recursive stages may again keep the warm-start weights (`is_warm_start: true`, best_epoch 0; see INVALIDATED.md). Report that as "no recursive improvement", not as a separate model.
- **Attention head count is unverified for the 2026-12-03 checkpoints.** They do not record their architecture settings, and `n_heads` does not change parameter shapes, so the strict weight load cannot check it. The resume runs used the head counts from HANDOFF.md's run table, and `resume_1step.json` marks the check as unverified. Checkpoints saved from now on record `model_config`, and resuming from them compares it with the current flags.
- **VAE identity is recorded, not checked.** `resume_1step.json` records the sha256 of the VAE files used in the resumed run (`vae_files_now`). The checkpoints do not record which VAEs they were trained with, so the two cannot be compared. The VAEs come from the same Hugging Face upload as the checkpoints.
- Walltimes: measured on 2026-12-04, s0_smoke took 00:04:52 (job 9091942), e0_data 00:04:32 with 64 workers on 72 cores (job 9092032), and c0_caches 00:02:52 (job 9092210). The 24 h limit per training run is still a guess.
- **Measured provenance gap.** With the same 1-step weights, the epoch-0 validation rollout logged at the start of each GH200 resume run differs slightly from the value stored in that checkpoint from the A100 run. For example, d3_512_v2: stored `val_h1_rmse_mm` 1.03850257396698 and `val_h16_rmse_mm` 51.74650955200195; the GH200 log shows h1=1.08 and h16=51.64. The regenerated validation set (aarch64 C kernel), the GPU arithmetic, or both differ from the originals. Compare resume-run 2/4-step numbers against the GH200 epoch-0 line, not against the stored A100 values.
