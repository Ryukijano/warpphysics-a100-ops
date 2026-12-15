# Design: a solver-based physics check on model rollouts (HANDOFF item 4)

Status: **approved as written, 2026-12-15** (results: `RESULTS_2026-12-15_gh200_physics_check.md`). Evaluation only: no training, no hyperparameter or selection change. Decisions needed from the owner are listed at the end.

## Problem

HANDOFF item 4 asks why recursive training makes D3 worse on validation, most clearly at 4 steps. It is a diagnosis task, not a retuning task. What is known:

- **Selection.** The identical-checkpoint issue was a best-checkpoint selection effect: a recursive epoch is kept only if its validation rollout score beats the warm start (INVALIDATED.md, 2026-12-02 update). In the one-epoch A100 diagnostic, `val_rollout_gmean_mm` went from 25.53 to 26.59 in the 2-step stage and from 25.53 to 35.38 in the 4-step stage.
- **Seeds** (`RESULTS_2026-12-12_gh200_seeds.md`, test_id, h=32):
  - D0-192 improves at every recursive stage for every seed.
  - D3-768 v1 at 4-step against 2-step is mixed: worse for seeds 42 and 43, better for seed 44.
  - D3-768 v2 4-step is lower than 1-step for every seed.
- **Batch size** (`RESULTS_2026-12-13_gh200_batch_vs_data.md`): at fixed samples seen, batch 256 beats batch 1024 in most rows. Part of the D3 picture may therefore be an optimisation budget effect rather than a property of recursive training.

The current metrics compare positions with the reference trajectory. They say how far a rollout is from the truth, but not whether each predicted transition is physically consistent. They cannot separate two different failure modes:
- **Exposure bias:** the model is accurate on true states but wrong on its own drifting states.
- **Bad steps everywhere:** the model's steps are inaccurate on every state, true or predicted.

## What exists already

The eval JSON rows already contain checks of **state validity**: `edge_strain_err`, `penetration_rate_pct`, `max_penetration_mm`, `bc_viol_mm` and `constraint_residual`. The last is the RMS edge strain plus penetration from `compute_constraint_residual` in `src/warpphysics/physics/cloth_solver.py`. These test whether a predicted state is a plausible cloth. They do not test whether it is the correct successor of the previous state.

## Idea

NeDO (Zhou et al., NVIDIA and Dalian University of Technology, Dec 2026; [project page](https://zhoujingyu.com/nedo), [code](https://github.com/zhojyu/nedo)) keeps the implicit-Euler incremental potential and its contact handling classical. It learns only the iterate update, and the potential itself is the training loss. The point that transfers to item 4 is the use of the physics as a referee for each transition, not NeDO's solver. Our setup has an exact referee: the XPBD solver that generated the data.

## Proposal

### M1: on-policy solver defect (primary)

For a rollout with predicted states (V̂_t, V̂dot_t):

1. Restart the authoritative solver from each predicted state and advance it one frame:
   (V^S_{t+1}, ·) = `step_authoritative`(V̂_t, V̂dot_t; collider trajectory, wind[t], material, pinned mask, dt = 1/60, n_substeps = 6, n_iters = 8, t_start = t·dt).
2. Report δ_t = RMS over unpinned vertices of (V^S_{t+1} − V̂_{t+1}), in mm. Report the velocity defect the same way.

These solver settings are the dataset's: `n_substeps` 6 and `n_iters` 8 are recorded in `data/cloth_v1/manifest.json` on Isambard, and the material, wind and collider rebuild follow `evaluate_numerical_baselines_exact`.

Two versions of δ at each step h of a window:
- **On-policy δ_h:** the model's state at h−1 comes from its own rollout.
- **Teacher-forced δ_h:** the model takes one step from the true history ending at t0+h−1.

The gap between them measures exposure bias directly, which is the thing recursive training is meant to reduce.

**Floor (gate).** Apply step 1 to true states (V_t, Vdot_t) and compare with V_{t+1}. This would be zero, except that:
- the material is rebuilt from the stored float32 log10 vector;
- `contact_offset` is fixed at 0.004;
- lift is set to 0.25 × drag.

This is the same reconstruction the numerical baselines in the eval use. Proposed gate: M1 is used only if the median floor on test_id is below 10% of the smallest mean model h=1 RMSE in the seed tables. That is D0 1-step, 0.8501960039138794 mm, so the floor must be below about 0.085 mm. **The 10% figure is a proposal for the owner to approve, not a pre-registered value.**

### M2: implicit-Euler residual (secondary, exploratory)

M2 needs no solver call, so it could later serve as a NeDO-style training loss. It is only measured here. For each transition:

- E(x) = (1 / 2h²) Σ_i m_i ‖x_i − x̃_i‖² + Σ_{c ∈ stretch, shear, bend} C_c(x)² / (2 α_c)
- x̃ = x_t + h·v_t + h²·(g + f_wind(x_t, v_t) / m)
- h = 1/60 s. The energies use the solver's own edge sets and compliances (`compute_energies`).

Report ‖∇E(x_{t+1})‖ / m per vertex (m/s²) over unpinned vertices that are not in contact. Contact and friction are inequality and dissipative terms, so they are excluded rather than approximated.

The data was made with 6 XPBD substeps plus exponential damping, not with one implicit step at frame dt, so the true states will not have zero residual. **Gate:** M2 is kept only if its median on the true states is below one tenth of its median on the vel+gravity baseline. Otherwise it is reported as uninformative and dropped.

## Questions, fixed before running

- **Q1 Exposure bias.** For D3, does on-policy δ_h exceed teacher-forced δ_h, and does the gap grow with h?
- **Q2 What recursion changes.** Compare the 1-step, 2-step and 4-step checkpoints of the same run on the same windows. Does recursive training reduce on-policy δ? Is any reduction larger for D0 than for D3?
- **Q3 Positive control.** Recursive training improves D0 at h=32 for every seed. If D0's on-policy δ does not fall from 1-step to 4-step, M1 does not track what recursion fixes. M1 is then reported as uninformative for item 4, and no conclusion is drawn from it.
- **Q4 Where.** Split δ into the existing regime buckets: `non_contact`, `contact`, `contact_onset`, `contact_separation`, `contact_transition`.
- **Q5 Selection.** Compare each stage's selected checkpoint (`<tag>_s<seed>.pt`) with its last-epoch weights (`<tag>_final_s<seed>.pt`). Do the epochs that selection rejected have lower δ even though their position score was higher?

## Runs (evaluation only; checkpoints are read, never written)

| model | runs | seeds |
|---|---|---|
| D3-768 v2, bs 1024 (C0) | `d3_768_v2_rerun_gh200_full_gc_s<seed>` | 42, 43, 44 |
| D3-768 v2, bs 256 (C1) | `d3_768_v2_bd_C1_s<seed>` | 42, 43, 44 |
| D3-768 v1 | `d3_768_v1_rerun_gh200_full_s<seed>` | 42, 43, 44 |
| D0-192 v1 (control) | `d0_192_v1_rerun_gh200_full_s<seed>` | 42, 43, 44 |

That is 12 runs × 3 stages × 2 weight sets (selected and final) = 72 checkpoints, on test_id (190 windows) and test_ood (240 windows). Each window has 32 steps. True states and vel+gravity are scored once per split as references. C2 and C3 can be added if the owner wants the N=200 cells.

## Implementation

- **`isambard/physics_check.py`** (new). It imports the model loading and `causal_rollout_batch` from `scripts/run_phase2_dynamics_big2.py`. It rebuilds the collider trajectory and material as `evaluate_numerical_baselines_exact` does, and writes one JSON per run with per-split, per-stage, per-horizon and per-bucket δ and M2 values. Writes are atomic, as in the training script.
- **`isambard/r4_physics_check.sh`** (new). One Slurm job per run. It skips runs whose output exists or is queued, and requires SEED, as in `r3_batch_data.sh`.
- **Cost.** One smoke job on one run first, to measure wall time before the other 11 runs are submitted. Each δ needs one XPBD frame per step, per-window, because the material is scalar per trajectory.
- **Tests:**
  - (a) On a short trajectory from the dataset generator, the floor is near zero when the material is passed unrounded.
  - (b) ∇E matches autograd and a central finite difference.
  - (c) Pinned vertices are excluded.
  - (d) The bucket assignment matches the eval's.

## What this does not do

- It does not train or retune anything, or change checkpoint selection.
- It does not add a physics loss. A NeDO-style energy loss during training would be a new method (roadmap H2) and needs its own design and approval.
- It does not test NeDO itself. Benchmarking NeDO as a solver baseline on our cloth is a separate question.

## Limitations

- **M1 gives the size of each step's error, not its cause.** A large on-policy δ says the model's step is wrong on its own states, not why.
- **History vs Markov.** D3 conditions on four past frames, while the solver uses only the current state. M1 compares the model with the solver on the solver's Markov state, so any information the model gets from history is not credited.
- **Reconstructed material.** The material is rebuilt from the stored vector, so the floor is not exactly zero. The gate above handles this.
- **Approximate M2.** M2 ignores contact, friction, substepping and damping, so it is at best a proxy.
- **Three seeds, one dataset generation.** These are the same limits as the existing tables.

## Decisions for the owner

1. Approve or change the M1 floor gate: 10% of 0.8501960039138794 mm.
2. Keep M2 under its gate, or drop it now.
3. Include C2 and C3 (the N=200 cells), or not.
4. Approve the smoke job on one run (proposed: `d3_768_v2_bd_C1_s42`) before the rest are submitted.
