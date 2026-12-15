# Handoff: picking up WarpPhysics Phase 2

Written 2026-12-04 for a person or agent continuing this work, most likely on a different cluster (Isambard-AI GH200 with Slurm and Apptainer). Results and caveats are in [README.md](README.md); this file says how to run things and what is left.

## Rules that apply to any continuation

- Do not retune the pre-registered hyperparameters. The flags recorded below are the ones the reported runs used.
- Quote metrics only from the result files (`results/*.csv`, per-run eval JSON). Do not estimate or paraphrase numbers.
- Do not delete checkpoints, and do not commit or push without an explicit instruction from the owner.
- Read [INVALIDATED.md](INVALIDATED.md) before using any D3 recursive (2-step or 4-step) result.

## Verified and not verified

Verified on 2026-12-04, on a CPU-only workspace (torch 2.15.0+cpu, warp-lang 1.20.0): `PYTHONPATH=src python -m pytest tests -q` gives 14 passed, 1 skipped.

Not verified by me: that `scripts/run_e0_convergence_and_dataset.py --mode generate` and `scripts/gen_scaled_v2.py` regenerate the datasets bit-for-bit; that anything runs on aarch64 GH200 or under Apptainer; the Slurm script below. The GPU runs used an A100-80GB with torch 2.11.0+cu128 and CUDA 12.8 on Quadrillion Qualia.

## Isambard-AI job kit (added 2026-12-04)

[isambard/README.md](isambard/README.md) holds the Slurm/Apptainer kit for continuing on Isambard-AI GH200: setup, a pipeline smoke job, checkpoint download with hash checks, data regeneration, latent caches, and the four resume runs. It also lists the code changes made for aarch64 (the committed `_libxpbd.so` is x86-64 only) and the new `--init-1step` option. On 2026-12-04, on Windows (torch 2.11.0+cu128, CPU, PyTorch sweep fallback), `pytest tests` gave 22 passed, 2 skipped after those changes.

The kit ran on Isambard on 2026-12-04:
- Setup and the smoke job: 21 passed, 1 skipped on GH200, with the aarch64 C kernel loaded.
- Checkpoint download: all 40 files match `MANIFEST.json`.
- Data regeneration and latent caches.
- The 2-step and 4-step stages of all four reruns (item 1 below). d3_768_v2 needed `--grad-ckpt` to fit its 4-step stage.

Results, job IDs and caveats are in [isambard/RESULTS_2026-12-04_gh200_resume.md](isambard/RESULTS_2026-12-04_gh200_resume.md). Read its caveats before using any number: the 1-step stage ran on the A100 and the 2/4-step stages on GH200, the data was regenerated, there is a single seed, and two identical runs differed by several percent at h=32. None of it is in `results/` or the README tables.

## Pipeline, in order

All commands run from the repository root. Training scripts need `PYTHONPATH=src:warp_ops/shim` (the shim stands in for the Qualia SDK and writes JSONL rows under `warp_ops/results/`).

1. **Data.** `python scripts/run_e0_convergence_and_dataset.py --mode generate` writes the `cloth_v1` dataset into the fixed directory `data/cloth_v1` (split `.pt` files, `norm_stats.json`, `manifest.json`; options `--substeps 6`, `--iters 8`, `--T32 180`, `--T64 120`, `--workers`). `python scripts/gen_scaled_v2.py --src data/cloth_v1 --out-dir data/cloth_v2 --n-train 2000 --base-seed 100000` builds `cloth_v2` (2000 training trajectories, about 15 GB); validation and test splits are copied unchanged from v1. Simulator provenance and licences are in `docs/license-clearance.md`.
2. **Representations (v1).** `python scripts/run_e1_representations.py --data-dir data/cloth_v1` trains the spatial VAE (40 epochs, batch 64, lr 3e-4, seed 42, KL weight 1e-4) and `python scripts/run_phase2_residual_reps.py --data-dir data/cloth_v1` trains the residual VAE (35 epochs, batch 64, lr 3e-4, KL 1e-4, seed 42). Defaults write `artifacts/e1/spatial_vae_kl1e-4.pt` and `artifacts/phase2_reps/resid_vae_8x8x16.pt`.
3. **Latent caches for v2.** `python warp_ops/gen_v2_latents.py` takes no arguments and needs a CUDA device. It reads the v1 VAEs from `artifacts/e1` and `artifacts/phase2_reps`, encodes `cloth_v2`, and writes the caches to `artifacts/e1_v2` and `artifacts/phase2_reps_v2` (all paths are hard-coded relative to the repository root). Cached v1 latents hold 180 trajectories, so using them with `cloth_v2` makes D3 crash with a CUDA index assert. Recompute the caches first.
4. **Dynamics training.** `scripts/run_phase2_dynamics_big2.py` with `--stage` one of `pilot` (the default, which only runs a pilot), `d0_d3`, `d1_d2`, `baselines` or `all`. The environment variable `ONLY=d0` or `ONLY=d3` restricts `d0_d3` to one model. There is no skip-existing logic, so use a fresh `--out-dir` for every run.
5. **Evaluation and figures.** `scripts/plot_phase2_dynamics.py`, `scripts/render_comparison_video.py`, `render_gifs.py` and `scripts/make_printables.py` read `comparison_rollouts.pt` (on Hugging Face under `rollouts/`) and write the GIFs and printable sheets.

## Run configurations used for the reported rerun

Common environment: `PYTHONPATH=src:warp_ops/shim`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, one job per GPU via `CUDA_VISIBLE_DEVICES`. For v2 set `V2="--data-dir data/cloth_v2 --abs-cache artifacts/e1_v2 --res-cache artifacts/phase2_reps_v2 --abs-vae-ckpt artifacts/e1_v2/spatial_vae_kl1e-4.pt --res-vae-ckpt artifacts/phase2_reps_v2/resid_vae_8x8x16.pt"`.

| Run | Flags after `--stage d0_d3` |
|---|---|
| `d3_512_v2_rerun` | `$V2 --d-model 512 --n-layers 8 --n-heads 8 --batch-mult 8.0 --epochs-tf 5 --rec-epochs-d3 2` |
| `d3_768_v2_rerun` | `$V2 --d-model 768 --n-layers 8 --n-heads 12 --batch-mult 8.0 --epochs-tf 3 --rec-epochs-d3 2` |
| `d3_768_v1_rerun` | `--data-dir data/cloth_v1 --d-model 768 --n-layers 8 --n-heads 12 --batch-mult 2.0` |
| `d0_192_v1_rerun` | `ONLY=d0` and `--data-dir data/cloth_v1 --cnn-base-ch 192 --batch-mult 2.0` |

`--batch-mult 2.0` gives batch size 256 (the v1 runs) and `8.0` gives 1024 (the v2 runs). Approximate seconds per epoch on a lone A100-80GB: D3-512 about 18 on v1 and 126 on v2; D3-768 about 25 on v1 and 214 on v2; D0-192 about 28 on v1; a D3-768 v1 2-step recursive epoch about 38 to 46. These come from run logs and my notes, not from a benchmark.

## What is left, in priority order

1. Finish the 2-step and 4-step stages of the scaled rerun, which were cut off when compute credits ran out on 2026-12-03. Only 1-step checkpoints and evaluations exist for those runs.
2. Add seeds. The canonical tables are seed 42 only; some scaled runs also have seed 43. Report spread before claiming that any method beats another. On 2026-12-12 all four rerun configs were retrained from scratch on GH200 at seeds 42, 43 and 44 (single platform). Per-seed values, mean and spread are in [isambard/RESULTS_2026-12-12_gh200_seeds.md](isambard/RESULTS_2026-12-12_gh200_seeds.md). The canonical tables are unchanged.
3. Separate data size from batch size. The v2 runs use batch 1024 and the v1 runs 256, so the two effects are confounded in the scaling comparison. On 2026-12-13 a 2×2 of training-set size (2000 or 200 v2 trajectories) against batch size (1024 or 256) was run for D3-768 at seeds 42, 43 and 44, with training samples seen held fixed ([isambard/DESIGN_2026-12-13_batch_vs_data.md](isambard/DESIGN_2026-12-13_batch_vs_data.md)). Results and limitations are in [isambard/RESULTS_2026-12-13_gh200_batch_vs_data.md](isambard/RESULTS_2026-12-13_gh200_batch_vs_data.md). The canonical tables are unchanged.
4. Diagnose why D3 recursive training worsens validation error, most clearly at 4 steps (see INVALIDATED.md). This is a diagnosis task, not a retuning task. On 2026-12-15 a solver-based physics check (one-frame defect against the dataset's XPBD solver, on-policy and teacher-forced) was run on the selected and last-epoch checkpoints of C0, C1, D3-768 v1 and D0-192 at seeds 42, 43 and 44 ([isambard/DESIGN_2026-12-15_physics_check.md](isambard/DESIGN_2026-12-15_physics_check.md)). The failure mode is exposure bias rather than bad one-step predictions; the D3-768 v1 4-step stage is the case where recursion makes on-policy steps worse. Results and limitations are in [isambard/RESULTS_2026-12-15_gh200_physics_check.md](isambard/RESULTS_2026-12-15_gh200_physics_check.md).
5. ~~Scale D1 and D2 (`--stage d1_d2`); only D0 and D3 were scaled.~~ Dropped by the owner on 2026-12-15: D1 and D2 are not to be scaled. Their only results remain the canonical Phase 2 rows.

## Where things are

- Checkpoints (7.9 GB), raw rollout tensors and a SHA-256 manifest: Hugging Face `Ryukijano/warpphysics-phase2-checkpoints` (private until the owner publishes it). Verify any download against `MANIFEST.json`; `warp_ops/audit_d3.py` and `audit_checkpoints.py` compare tensor hashes between checkpoints.
- Datasets are not stored anywhere public. Regenerate them.
- `scripts/upload_to_hf.py`, `upload_extras_to_hf.py` and `finish_hf.py` push to Hugging Face with a hidden token prompt; they do nothing without `--upload` or `--make-public`.
- `scripts/make_readme.py` regenerates the results tables in the README from the CSVs; rerun it after any change to `results/`.

## Slurm skeleton (untested, site-specific)

```bash
#!/bin/bash
#SBATCH --job-name=wp-d3
#SBATCH --gpus=1
#SBATCH --time=12:00:00
export PYTHONPATH=src:warp_ops/shim
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/run_phase2_dynamics_big2.py --stage d0_d3 --data-dir data/cloth_v1 \
  --d-model 512 --n-layers 8 --n-heads 8 --batch-mult 2.0 --out-dir artifacts/gh200_d3_512_v1
```

Account, partition, module and container directives are missing on purpose; take them from the cluster's own documentation. PyTorch needs an aarch64 CUDA build on GH200.
