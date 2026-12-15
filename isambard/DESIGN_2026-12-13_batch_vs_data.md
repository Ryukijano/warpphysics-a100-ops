# Design: separating training-set size from batch size (HANDOFF item 3)

Status: **approved as written on 2026-12-13** (2×2, D3-768 only, fixed samples seen, no C0 rerun). Cells C1–C3 are launched by `isambard/r3_batch_data.sh`.

## Problem

The scaling comparison sets v1 runs (180 training trajectories) against v2 runs (2000). They differ in three ways at once (HANDOFF run table, `results/RERUN_2026-12-03_partial.md`):

| | d3_768_v1_rerun | d3_768_v2_rerun |
|---|---|---|
| training trajectories | 180 (seeds 10000–10179) | 2000 (seeds 100000–101999) |
| `--batch-mult` (1-step batch) | 2.0 (256) | 8.0 (1024) |
| epochs: 1-step / 2-step / 4-step | 25 / 8 / 8 | 3 / 2 / 2 |

So "v2 is better" cannot be attributed to data. Two facts help:

- **Shared evaluation sets.** v2's val, test_id and test_ood splits are byte-identical copies of v1's (`scripts/gen_scaled_v2.py`, `copied_byte_identical_from_v1`). All runs are therefore scored on the same splits, and checkpoint selection uses the same validation set.
- **Shared generator.** v2 train comes from the same generator and solver as v1 train, It has 622 / 689 / 689 trajectories per regime, set by the generator's 62/180 static and moving proportions. I have not checked v1's own regime counts against these proportions. Only the seeds differ.

The seed series also shows that the d3_768_v2 budget may be too short. At all three seeds its 1-step stage selected epoch 3 of 3 and its 2-step stage epoch 2 of 2 (`RESULTS_2026-12-12_gh200_seeds.md`).

## Proposal: a 2×2 inside the v2 pool, D3-768

The design varies training-set size N and batch size within one data pool, so the v1/v2 seed pools are not a factor. It keeps the number of training samples seen fixed in every cell. All other flags are as in the d3_768_v2 row: `--d-model 768 --n-layers 8 --n-heads 12`, the v2 caches, `--grad-ckpt`, lr 3e-4, and the code's stage lr multipliers.

| cell | N (train traj) | `--batch-mult` | epochs 1s / 2s / 4s | status |
|---|---|---|---|---|
| C0 | 2000 | 8.0 | 3 / 2 / 2 | exists (seeds 42, 43, 44) |
| C1 | 2000 | 2.0 | 3 / 2 / 2 | new |
| C2 | 200 | 8.0 | 30 / 20 / 20 | new |
| C3 | 200 | 2.0 | 30 / 20 / 20 | new |

- **Why N=200, not 180:** 2000/200 = 10 is an integer, so 10× the epochs gives the same samples seen. With 180, matching would need 2.25 / 25 epochs, and epochs must be integers.
- **Building the subset:** stratified by regime with the generator's formula (`n_s = n_m = round(200·62/180) = 69`, `n_a = 62`), taking the first trajectories of each regime in file order (no RNG). The run records the index list and its sha256.

Optimizer steps per stage, derived from the training loops (T = 180 frames from the v2 manifest; pairs per trajectory 176 / 88 / 58; per-stage batch = floor(base·mult) with base 128 / 64 / 48; last partial batch dropped):

| cell | 1-step | 2-step | 4-step |
|---|---|---|---|
| C0 | 3 × 343 = 1029 | 2 × 343 = 686 | 2 × 302 = 604 |
| C1 | 3 × 1375 = 4125 | 2 × 1375 = 2750 | 2 × 1208 = 2416 |
| C2 | 30 × 34 = 1020 | 20 × 34 = 680 | 20 × 30 = 600 |
| C3 | 30 × 137 = 4110 | 20 × 137 = 2740 | 20 × 120 = 2400 |

What each comparison isolates:

- **Data effect**: C0 vs C2, and C1 vs C3. Batch, samples seen and steps are the same (to within 1%); only N changes. The smaller set is passed over 10× more often, which is the point of the comparison.
- **Batch effect**: C0 vs C1, and C2 vs C3. N and samples seen are the same; the 4× smaller batch takes 4× more steps. A batch-size effect cannot be separated from step count at fixed data passes. The comparison does answer whether the v2 runs' larger batch, at their budget, explains part of the difference.
- **Interaction**: whether the data effect has the same sign at both batch sizes.

## Pre-registered readouts

- **Primary:** `pos_rmse_mm`, regime subset `all`, test_id and test_ood, h ∈ {1, 4, 16, 32}, for each stage (1/2/4-step) and seed (42, 43, 44). Each value is copied from the eval files by `isambard/aggregate_seeds.py`.
- **Paired differences** per seed for the four comparisons above.
- **What can be claimed:** an effect is reported as "consistent in sign" only if all three seeds share the sign. With n = 3 there are no significance tests and no thresholds. The seed spread at h=32 is tens of mm in some configs, so a difference smaller than that spread is reported as unresolved.
- **Selected epoch per stage**: whether it is still the last epoch, i.e. whether the cell may be under-budget.

Nothing in the existing four configs changes. C1–C3 are new cells with their own run names, not reruns of a pre-registered row.

## Code needed (small; no change to training arithmetic when the flag is off)

1. **`scripts/run_phase2_dynamics_big2.py`: `--train-subset N`.** After loading, keep the stratified first-N trajectories in `train_data` (tensors with first dimension K, and lists of length K) and in the train latent caches `z_abs_tr` and `z_res_tr`. This happens before the velocity base latents are computed.
   - Write `train_subset.json` (indices, counts per regime, sha256), and add `train_subset_n` and `train_subset_sha256` to every eval row.
   - Fail if N exceeds the pool or any regime has too few trajectories.
2. **`isambard/r3_batch_data.sh`: a new launcher with its own table for C1–C3** (`FULL=1` semantics, `SEED`, run names `d3_768_v2_bd_<cell>_s<seed>`). The HANDOFF table in `r1_resume_all.sh` stays untouched. It reuses `r1_dynamics.sbatch`, which gives the atomic run-dir claim and `exit_code`.
3. **Tests** on a tiny synthetic split:
   - the subset is stratified, deterministic and identical across calls;
   - caches and data stay aligned;
   - without the flag, nothing changes.

## Cost (estimate, not measured)

- 9 new jobs: 3 cells × 3 seeds, 1 GH200 each, `--mem=230000M`. Each job still loads the full v2 pool before subsetting.
- C0 took 24:40–26:00 per seed. C2 sees the same samples, plus 10× as many validation rollouts (one per epoch). C1 and C3 run 4× as many smaller steps.
- My guess is 0.5–1.5 h per job and about 5–12 GPU-hours in total. The walltime cap is 24 h.

## Limitations

- The design uses one width (D3-768) and one model family. D0 has no v2 config, and D3-512 has no v1 counterpart.
- Three seeds, as before; GPU training is not bit-deterministic.
- The cosine schedule steps once per epoch. C2/C3 therefore have 30/20 lr values against C0/C1's 3/2: the same shape over the run, but finer steps.
- The comparison does not test the original v1 pool. v1 against C3 differs in pool seeds, N (180 against 200), epochs (25 against 30) and recursive epochs (8 against 20).
- C0 was produced by the code at 52a5574. C1–C3 will run on newer code, which adds only the subset flag and atomic eval writes. A same-code C0 rerun is optional: 3 more jobs.

## Decisions for Yana

1. Approve the 2×2 as written, or choose another fixed budget (fixed optimizer steps instead of fixed samples seen).
2. Choose D3-768 only, or add D3-512.
3. Decide whether to rerun C0 on the new code.
