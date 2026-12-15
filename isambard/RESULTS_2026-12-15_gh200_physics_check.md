# GH200: solver-based physics check on model rollouts (2026-12-15)

HANDOFF.md "What is left" item 4: why recursive training makes D3 worse, most clearly at 4 steps. This note reports the evaluation in `isambard/DESIGN_2026-12-15_physics_check.md`, approved as written on 2026-12-15, with four owner decisions:
- the floor gate as proposed;
- M2 kept under its gate;
- no C2 or C3 cells;
- one smoke job first.

This is evaluation only. No checkpoint, training setting or selection rule was changed, and nothing here is in `results/` or the README tables.

## What ran

- **Code:** `isambard/physics_check.py`, `isambard/r4_physics_check.sh` and `isambard/summarise_physics_check.py`. Tests (a)–(d) of the design are in `tests/test_physics_check.py`; all 10 pass in the container on Isambard.
  - The jobs ran from the Isambard clone on branch `batch-vs-data` at 1591d62, with these files untracked (each output folder's `stamp.txt` lists them).
  - Each JSON records the sha256 of `physics_check.py` and of every checkpoint it read.
- **Platform:** `pytorch_26.09-py3.sif`, one GH200 and 72 Grace cores per job.
  - Model rollouts ran on the GPU (bf16, as in the eval).
  - Solver steps ran on CPU with the aarch64 C kernel, one process per trajectory.
- **Jobs:**
  - Smoke job 9425482 on `d3_768_v2_bd_C1_s42`: 00:02:27.
  - Jobs 9425585–9425596 for the other 11 runs: 00:02:13 to 00:02:18 each.
  - All COMPLETED, exit code 0, and each output folder's `exit_code` reads 0.
  - A first smoke submission (9425415) stopped before computing anything, because last-epoch `*_final_s*` checkpoints store no `arch` field (the training script saves only `state_dict`, `tag`, `is_final` and `seed` for them). The loader now checks `arch`, `res_ch` and `model_config` only where they are recorded; tag, seed, `is_final` and a strict weight load are always checked. The failed job's folder was moved to `physics_check_failed/`.
- **Outputs:** `/projects/u6xn/warpphysics/physics_check/<run>/physics_check.json`, one per run, 45 MB in total; not in git. The tables below are the summariser's output, unedited.
- **Scope:** 12 runs × 3 stages × 2 weight sets = 72 checkpoints, on test_id (190 windows, 5928 distinct transitions) and test_ood (240 windows, 7488 distinct transitions). vel+gravity and the true states were scored in every run as references.

## Definitions as implemented

- **M1 defect.** For a transition from state (V_t, Vdot_t) to the model's V̂_{t+1}, the authoritative solver is restarted from (V_t, Vdot_t) and advanced one frame. The defect is the RMS over unpinned vertices of the difference, in mm.
  - Solver: `step_authoritative`, dt 1/60, 6 substeps, 8 iterations, wind[t], the collider trajectory, t_start = t·dt.
  - The material, mesh and collider are rebuilt exactly as `evaluate_numerical_baselines_exact` does.
  - *On-policy* (OP) at h: the transition from the model's own state at h−1 (the true state when h=1).
  - *Teacher-forced* (TF) at h: one model step from the true four-frame history ending at t0+h−1.
  - *Floor*: the solver from the true state, against the stored next state.
- **Windows and buckets.** The eval's: ANCHOR_STARTS, h = 1..32, and the eval's own regime-bucket rule (test (d) checks that the rule's lines appear verbatim in both eval functions).
- **Statistic.** Tables give the median over windows. "Mean of seed medians" is the arithmetic mean of the three per-seed medians.
- **M2 deviations from the design text** (no effect on the conclusions, since M2 failed its gate):
  - the elastic energy uses the solver's constraint batches including their `stiffness_scale` (0.5 on boundary structural edges), not `compute_energies`, which ignores it;
  - "not in contact" uses the dataset's own contact flag, sdf(x_{t+1}) < contact_offset + 1 mm;
  - the gate's vel+gravity side is the one-step transition from the same true states.
- **Reproduction check.** For every selected checkpoint, the h=32 pooled position RMSE of this script's rollouts matches the value in the run's `eval_*.json` on both splits, within 2.19707e-05 mm (table below). The model loading, data and rollout path are therefore the eval's.

## Gates

- **M1 floor gate: passes in all 12 runs.** The median floor on test_id is 0.0003714336489792913 mm against a threshold of 0.08501960039138795 mm. The test split files are byte-identical in cloth_v1 and cloth_v2, so every run reports the same floor. The solver restarted from the stored states reproduces the data to well under a micrometre, so M1 is used.
- **M2 gate: fails in all 12 runs.**
  - The median on true transitions is 8632.025390625 m/s², against 11958.3359375 m/s² for vel+gravity one-step transitions. The rule requires the true median to be below a tenth of the vel+gravity one.
  - The implicit-Euler residual at frame dt does not separate the solver's own transitions from vel+gravity, so, per the design, M2 is reported as uninformative and dropped. Its values stay in the JSON files and are not used below.

## Answers to the design's questions

**Q1 Exposure bias: yes, in every model, and the gap grows with h.**
- **Teacher-forced defect is flat.** It stays between 0.3138631582260132 and 0.526309460401535 mm at h=2, 8 and 32 for every configuration and stage (means of seed medians in the tables).
- **On-policy defect grows.** For C0 1-step on test_id it goes 1.0504761934280396 mm at h=2, 9.187929471333822 at h=8 and 66.52828725179036 at h=32; the other configurations behave the same way.
- **D3 is not bad from true states.** Its one-step accuracy from true states is of the same order as D0's: at h=32 on test_id, TF is 0.4312642365694046 mm for C0 1-step and 0.3597241888443629 mm for D0 1-step. The error comes from stepping on its own states.

**Q2 What recursion changes.**
- **Teacher-forced defect rises slightly at 4 steps.** At h=32 it is higher at 4-step than at 1-step for every configuration and seed on both splits (per-seed TF tables). For example, C1 seed 42 on test_id: 0.39683711528778076 → 0.4265047609806061 mm.
- **On-policy defect falls for C0, C1 and D0.** At h=32 it falls monotonically 1→2→4 steps for all three seeds on test_id, and on test_ood as well.
- **D3-768 v1 is the exception.** Its on-policy h=32 defect is higher at 4-step than at 2-step for seeds 42 and 43 on both splits, and lower for seed 44. For example, seed 42 on test_id: 52.81013298034668 → 68.40137481689453 mm. This matches the seed-table pattern for v1 position error that item 4 is about.
- **Is the reduction larger for D0 than for D3?** Not uniformly. On test_id (means of seed medians, 1-step → 4-step):
  - D0: 43.85509427388509 → 26.001625061035156;
  - C1: 52.64922205607096 → 29.896753629048664;
  - C0: 66.52828725179036 → 46.62970479329427;
  - v1: 68.56223742167155 → 63.95642344156901.
  - So D0 and C1 drop most, C0 less, and v1 least.

**Q3 Positive control: passes.** D0's on-policy defect at h=32 falls 1→2→4 for every seed on both splits. M1 therefore moves with what recursive training fixes, and the D3 readings above are interpretable.

**Q4 Where.** Contact buckets carry the largest on-policy defects. On test_id at 1-step, contact is 105.77586491902669 mm against 23.961386998494465 mm for non-contact for C0, and every configuration shows the same ordering. Where recursion helps, most of the reduction is in the contact buckets:
- C1 contact: 85.55315017700195 → 47.12630971272787 mm (1-step → 4-step);
- C1 non-contact: 29.016455332438152 → 14.68788226445516 mm.

For D3-768 v1 the non-contact defect rises from 31.380071957906086 to 36.427483876546226 mm. Bucket sizes at h=32 are small for `contact_separation` on test_id (4 windows), so that column is not reliable there.

**Q5 Selection.** In 26 of the 36 run-stages the selected and last-epoch state dicts are identical. All 36 pairs were compared tensor by tensor with `isambard/compare_selected_final.py` (job 9430778), and they are exactly the 26 pairs whose pooled RMSEs are equal. Where the weights differ there is no consistent direction:
- **D0 1-step:** the last epoch has a lower on-policy defect than the selected one in all three seeds (s42 38.20309638977051 against 40.43700981140137 mm).
- **D0 4-step:** the last epoch is higher in s42 and s44.
- **D3-768 v1 1-step:** mixed. The last epoch is lower in s42 and higher in s43 and s44.
- **D3-768 v1 s44 4-step:** the last epoch is higher, 58.359243392944336 against 56.79524612426758 mm.
- **C0 s44 4-step:** the selected epoch 1 (39.768301010131836 mm) is lower than the last epoch (48.23264122009277 mm).

So selection does not systematically discard epochs that are more physically consistent on-policy.

## What this says about item 4

- **The failure mode is exposure bias, not bad steps everywhere.** Every D3 variant steps about as well as D0 from true states, and degrades on its own states.
- **Recursive training mostly does what it should.** It trades a small teacher-forced loss for a lower on-policy defect, and it does this for D3 v2 at both batch sizes as well as for D0.
- **Where D3 does get worse, the on-policy defect gets worse too.** This is D3-768 v1, 4-step against 2-step, in two of three seeds. The physics check points at the v1 4-step stage itself, not at a metric artefact.
- **Combined with item 3,** C1 (batch 256 on the 2000-trajectory v2 pool) gives the lowest D3 on-policy defects at every stage. v1 also trains at batch 256, but on a different training pool (180 trajectories) and with a different epoch schedule. The frozen VAE files on disk are byte-identical between the v1 and v2 paths today (see Provenance for what this does and does not establish about the runs). Which of these differences makes the v1 4-step stage worse is not tested here.

## Provenance added after review (PR #8)

- **VAE files.** The 2026-12-15 `physics_check.json` files did not record the frozen VAE files; `physics_check.py` now records their paths and sha256. For these results, `isambard/compare_selected_final.py` recorded the current files in `/projects/u6xn/warpphysics/physics_check/selected_vs_final.json`. All four were last modified on 2026-12-04, before every physics-check job:

  | file | sha256 | modified (UTC) |
  |---|---|---|
  | artifacts/e1/spatial_vae_kl1e-4.pt | d8a770bf4bc7ca7c2fe5dd5eeeaf1f61f16d72c1ca349fc0f70c32a5950f92f7 | 2026-12-04T22:32:59 |
  | artifacts/e1_v2/spatial_vae_kl1e-4.pt | d8a770bf4bc7ca7c2fe5dd5eeeaf1f61f16d72c1ca349fc0f70c32a5950f92f7 | 2026-12-04T22:32:59 |
  | artifacts/phase2_reps/resid_vae_8x8x16.pt | 178eaff3246ae298968435da709c534d63f229c47ac2fd52cfbfe6bae1dba33b | 2026-12-04T22:30:30 |
  | artifacts/phase2_reps_v2/resid_vae_8x8x16.pt | 178eaff3246ae298968435da709c534d63f229c47ac2fd52cfbfe6bae1dba33b | 2026-12-04T22:30:30 |

  The v1 and v2 VAE paths hold byte-identical files today. That the training runs and the physics-check jobs used these same bytes is inferred, not recorded:
  - neither the training runs nor the 2026-12-15 physics-check jobs hashed the VAE files when they ran;
  - the evidence is today's hashes plus modification times that predate every job, and a modification time can be reset.

  New `physics_check.py` runs record the VAE hashes at load time.
- **Safer loading.** Dynamics checkpoints are now loaded with `weights_only=True`. All 72 load this way (job 9430778). The VAEs and the dataset still go through the training code's loaders.
- **Selected vs last epoch.** The Q5 weights column below comes from a tensor-by-tensor comparison of all 36 pairs.

## Figures

These are in `isambard/figures/`. `isambard/plot_physics_check.py` draws the charts from the 12 JSON files. `isambard/physics_check_window.py` (job 9430621, rerun as job 9431373 to store the pinned mask) and `isambard/render_physics_check.py` produce the window GIFs. In the GIFs, coordinates are drawn unclipped in a view box that covers the reference and every model frame, and the RMS defect uses the data's pinned mask.

- **`pc_defect_vs_h_<split>.png`:** median defect against h for each configuration and stage. On-policy is solid, teacher-forced is dashed, and vel+gravity one-step is dotted.
- **`pc_h32_by_stage_<split>.png`:** on-policy defect at h=32 by stage, one thin line per seed, with a thick line for the mean.
- **`pc_buckets_<split>.png`:** on-policy defect at h=32 by contact bucket, 1-step against 4-step.
- **`pc_{c1,d3v1,d0}_s42_{test_id_moving_sphere,test_ood_static_sphere}.gif`, with matching `_defect.png`:** seed 42 on windows test_id traj 25, t0 40 and test_ood traj 4, t0 40. The reference cloth is shown next to two stages, each coloured by its per-vertex one-frame defect.
  - C1 shows 1-step against 4-step, v1 shows 2-step against 4-step, and D0 shows 1-step against 4-step.
  - These are single windows and illustrate the definitions only. On the test_id window, v1's 4-step RMS defect at h=32 (59.8167610168457 mm) is lower than its 2-step one (70.93107604980469 mm), the opposite of the seed-42 median over windows.

- **Video:** `isambard/make_physics_check_video.py` builds a 30-second explainer MP4 (4:5 or 9:16) from window GIFs rendered with `render_physics_check.py <window.pt> <out.gif> <label> 160 video` and from charts drawn from the 12 JSON files. Its captions carry no numbers, and the MP4s are not kept in git.

## Limitations

- **A large defect mixes two things.** At large h, on-policy states are far from valid cloth, and the solver's one-frame correction then includes snapping the stretched state back. So a large on-policy defect mixes "wrong step" with "invalid state".
- **Agreement with position RMSE.** Across the 72 within-run stage pairs, the h=32 on-policy median defect ranks the stages the same way as the h=32 pooled position RMSE in 63.
  - Of the 9 disagreements, 5 are 1-step against 2-step: C0 s42 (both splits), C0 s44 (test_ood) and C1 s44 (both splits). There the median defect falls while pooled RMSE rises. Pooled RMSE weighs the worst windows, the median does not.
  - The other 4 are D3-768 v1 1-step against a later stage in s43 and s44. There pooled RMSE falls while the median defect rises.
  - M1 is therefore not a restatement of the position metric, but the main new information is the flat teacher-forced defect against the growing on-policy one (Q1).
- **History vs Markov.** D3 and D0 condition on four frames; the solver uses only the current state.
- **M2 failed its gate.** No conclusion uses it.
- **Three seeds, one dataset generation, medians over windows.** No confidence intervals.
- **Q5 compares only the selected and last-epoch weights,** not every epoch selection rejected.

## Tables

### Gates (test_id, distinct transitions)

| run | median floor (mm) | gate | M2 median, true (m/s^2) | M2 median, vel+gravity one step (m/s^2) | gate |
|---|---|---|---|---|---|
| d3_768_v2_rerun_gh200_full_gc_s42 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d3_768_v2_rerun_gh200_full_gc_s43 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d3_768_v2_rerun_gh200_full_gc_s44 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d3_768_v2_bd_C1_s42 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d3_768_v2_bd_C1_s43 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d3_768_v2_bd_C1_s44 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d3_768_v1_rerun_gh200_full_s42 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d3_768_v1_rerun_gh200_full_s43 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d3_768_v1_rerun_gh200_full_s44 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d0_192_v1_rerun_gh200_full_s42 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d0_192_v1_rerun_gh200_full_s43 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |
| d0_192_v1_rerun_gh200_full_s44 | 0.0003714336489792913 | pass | 8632.025390625 | 11958.3359375 | FAIL |

### Reproduction of the stored evals (selected weights, h=32, all windows, pooled position RMSE mm)

| run | split | stage | this script | eval JSON |
|---|---|---|---|---|
| d3_768_v2_rerun_gh200_full_gc_s42 | test_id | 1-step | 171.54932062685288 | 171.54933166503906 |
| d3_768_v2_rerun_gh200_full_gc_s42 | test_id | 2-step | 183.65994120887095 | 183.65994262695312 |
| d3_768_v2_rerun_gh200_full_gc_s42 | test_id | 4-step | 104.80987757348566 | 104.80988311767578 |
| d3_768_v2_rerun_gh200_full_gc_s42 | test_ood | 1-step | 225.40063031771987 | 225.400634765625 |
| d3_768_v2_rerun_gh200_full_gc_s42 | test_ood | 2-step | 239.45579352013294 | 239.455810546875 |
| d3_768_v2_rerun_gh200_full_gc_s42 | test_ood | 4-step | 168.161331432316 | 168.1613311767578 |
| d3_768_v2_rerun_gh200_full_gc_s43 | test_id | 1-step | 132.95175783184757 | 132.95175170898438 |
| d3_768_v2_rerun_gh200_full_gc_s43 | test_id | 2-step | 130.65448688708406 | 130.6544952392578 |
| d3_768_v2_rerun_gh200_full_gc_s43 | test_id | 4-step | 115.79248107983089 | 115.79247283935547 |
| d3_768_v2_rerun_gh200_full_gc_s43 | test_ood | 1-step | 209.53100872034608 | 209.531005859375 |
| d3_768_v2_rerun_gh200_full_gc_s43 | test_ood | 2-step | 208.97454921666804 | 208.97454833984375 |
| d3_768_v2_rerun_gh200_full_gc_s43 | test_ood | 4-step | 169.7607706667657 | 169.76077270507812 |
| d3_768_v2_rerun_gh200_full_gc_s44 | test_id | 1-step | 159.10968373808774 | 159.1096954345703 |
| d3_768_v2_rerun_gh200_full_gc_s44 | test_id | 2-step | 148.44649512488394 | 148.44650268554688 |
| d3_768_v2_rerun_gh200_full_gc_s44 | test_id | 4-step | 125.93268786356388 | 125.93269348144531 |
| d3_768_v2_rerun_gh200_full_gc_s44 | test_ood | 1-step | 207.73705478549414 | 207.737060546875 |
| d3_768_v2_rerun_gh200_full_gc_s44 | test_ood | 2-step | 225.51545593651906 | 225.51547241210938 |
| d3_768_v2_rerun_gh200_full_gc_s44 | test_ood | 4-step | 168.77461089065403 | 168.77459716796875 |
| d3_768_v2_bd_C1_s42 | test_id | 1-step | 154.03524757167676 | 154.03526306152344 |
| d3_768_v2_bd_C1_s42 | test_id | 2-step | 126.65238342494135 | 126.65238952636719 |
| d3_768_v2_bd_C1_s42 | test_id | 4-step | 75.10411846112362 | 75.10411834716797 |
| d3_768_v2_bd_C1_s42 | test_ood | 1-step | 203.75008984112688 | 203.75009155273438 |
| d3_768_v2_bd_C1_s42 | test_ood | 2-step | 177.2900194877541 | 177.29002380371094 |
| d3_768_v2_bd_C1_s42 | test_ood | 4-step | 140.11675170698342 | 140.11672973632812 |
| d3_768_v2_bd_C1_s43 | test_id | 1-step | 137.73291949851696 | 137.73292541503906 |
| d3_768_v2_bd_C1_s43 | test_id | 2-step | 100.76179571734131 | 100.76180267333984 |
| d3_768_v2_bd_C1_s43 | test_id | 4-step | 76.43538142397013 | 76.43537902832031 |
| d3_768_v2_bd_C1_s43 | test_ood | 1-step | 189.64081794598005 | 189.6408233642578 |
| d3_768_v2_bd_C1_s43 | test_ood | 2-step | 168.09351276967462 | 168.093505859375 |
| d3_768_v2_bd_C1_s43 | test_ood | 4-step | 142.98460025347578 | 142.98460388183594 |
| d3_768_v2_bd_C1_s44 | test_id | 1-step | 118.60032216806091 | 118.60031127929688 |
| d3_768_v2_bd_C1_s44 | test_id | 2-step | 136.35018554809008 | 136.35018920898438 |
| d3_768_v2_bd_C1_s44 | test_id | 4-step | 84.02874136329486 | 84.02873992919922 |
| d3_768_v2_bd_C1_s44 | test_ood | 1-step | 166.81487664826935 | 166.81488037109375 |
| d3_768_v2_bd_C1_s44 | test_ood | 2-step | 177.39725419342395 | 177.39724731445312 |
| d3_768_v2_bd_C1_s44 | test_ood | 4-step | 142.4512144311237 | 142.4512176513672 |
| d3_768_v1_rerun_gh200_full_s42 | test_id | 1-step | 201.26274062274132 | 201.2627410888672 |
| d3_768_v1_rerun_gh200_full_s42 | test_id | 2-step | 134.97156644201573 | 134.97157287597656 |
| d3_768_v1_rerun_gh200_full_s42 | test_id | 4-step | 160.01750538739893 | 160.01751708984375 |
| d3_768_v1_rerun_gh200_full_s42 | test_ood | 1-step | 244.9976988254703 | 244.9976806640625 |
| d3_768_v1_rerun_gh200_full_s42 | test_ood | 2-step | 186.91020802414985 | 186.9102020263672 |
| d3_768_v1_rerun_gh200_full_s42 | test_ood | 4-step | 207.9330055730456 | 207.93301391601562 |
| d3_768_v1_rerun_gh200_full_s43 | test_id | 1-step | 147.35779803206952 | 147.35780334472656 |
| d3_768_v1_rerun_gh200_full_s43 | test_id | 2-step | 130.63705162293044 | 130.63705444335938 |
| d3_768_v1_rerun_gh200_full_s43 | test_id | 4-step | 135.7647432775905 | 135.76473999023438 |
| d3_768_v1_rerun_gh200_full_s43 | test_ood | 1-step | 206.85435685189984 | 206.85435485839844 |
| d3_768_v1_rerun_gh200_full_s43 | test_ood | 2-step | 182.90102581312638 | 182.90103149414062 |
| d3_768_v1_rerun_gh200_full_s43 | test_ood | 4-step | 197.21667789882696 | 197.2166748046875 |
| d3_768_v1_rerun_gh200_full_s44 | test_id | 1-step | 205.2681426047236 | 205.2681427001953 |
| d3_768_v1_rerun_gh200_full_s44 | test_id | 2-step | 137.40518708590923 | 137.40518188476562 |
| d3_768_v1_rerun_gh200_full_s44 | test_id | 4-step | 133.6409716016474 | 133.64097595214844 |
| d3_768_v1_rerun_gh200_full_s44 | test_ood | 1-step | 235.00450572746138 | 235.0045166015625 |
| d3_768_v1_rerun_gh200_full_s44 | test_ood | 2-step | 194.57242429818544 | 194.5724334716797 |
| d3_768_v1_rerun_gh200_full_s44 | test_ood | 4-step | 181.03453228757792 | 181.03453063964844 |
| d0_192_v1_rerun_gh200_full_s42 | test_id | 1-step | 138.20485296019206 | 138.20484924316406 |
| d0_192_v1_rerun_gh200_full_s42 | test_id | 2-step | 97.13766375651883 | 97.13766479492188 |
| d0_192_v1_rerun_gh200_full_s42 | test_id | 4-step | 85.24435679534896 | 85.24435424804688 |
| d0_192_v1_rerun_gh200_full_s42 | test_ood | 1-step | 270.5831055197423 | 270.5830993652344 |
| d0_192_v1_rerun_gh200_full_s42 | test_ood | 2-step | 228.70356004817285 | 228.7035675048828 |
| d0_192_v1_rerun_gh200_full_s42 | test_ood | 4-step | 197.93089548254721 | 197.93089294433594 |
| d0_192_v1_rerun_gh200_full_s43 | test_id | 1-step | 153.62352026687554 | 153.62351989746094 |
| d0_192_v1_rerun_gh200_full_s43 | test_id | 2-step | 97.53323585117437 | 97.53324127197266 |
| d0_192_v1_rerun_gh200_full_s43 | test_id | 4-step | 87.26830334518654 | 87.26830291748047 |
| d0_192_v1_rerun_gh200_full_s43 | test_ood | 1-step | 276.84496938067423 | 276.844970703125 |
| d0_192_v1_rerun_gh200_full_s43 | test_ood | 2-step | 263.3947158857475 | 263.39471435546875 |
| d0_192_v1_rerun_gh200_full_s43 | test_ood | 4-step | 246.21231966946394 | 246.21231079101562 |
| d0_192_v1_rerun_gh200_full_s44 | test_id | 1-step | 127.04568802024603 | 127.04569244384766 |
| d0_192_v1_rerun_gh200_full_s44 | test_id | 2-step | 100.06125435299379 | 100.06124877929688 |
| d0_192_v1_rerun_gh200_full_s44 | test_id | 4-step | 86.8502374978169 | 86.85023498535156 |
| d0_192_v1_rerun_gh200_full_s44 | test_ood | 1-step | 231.75421920099726 | 231.7542266845703 |
| d0_192_v1_rerun_gh200_full_s44 | test_ood | 2-step | 228.52626127437867 | 228.52626037597656 |
| d0_192_v1_rerun_gh200_full_s44 | test_ood | 4-step | 202.48833162364684 | 202.4883270263672 |

### Q1/Q2 test_id: median one-frame defect (mm), selected weights, mean of the three seed medians

| config | stage | TF h=2 | OP h=2 | TF h=8 | OP h=8 | TF h=32 | OP h=32 |
|---|---|---|---|---|---|---|---|
| C0 D3-768 v2 bs1024 | 1-step | 0.45010727643966675 | 1.0504761934280396 | 0.4703334371248881 | 9.187929471333822 | 0.4312642365694046 | 66.52828725179036 |
| C0 D3-768 v2 bs1024 | 2-step | 0.44783472021420795 | 1.0186090469360352 | 0.4599132239818573 | 8.651703357696533 | 0.43124109506607056 | 51.893906911214195 |
| C0 D3-768 v2 bs1024 | 4-step | 0.4706577956676483 | 1.0401137669881184 | 0.5121123939752579 | 8.57015609741211 | 0.46537667512893677 | 46.62970479329427 |
| C1 D3-768 v2 bs256 | 1-step | 0.3930974056323369 | 0.907371997833252 | 0.3999469578266144 | 7.097549041112264 | 0.3978894253571828 | 52.64922205607096 |
| C1 D3-768 v2 bs256 | 2-step | 0.38997138539950055 | 0.8604574700196584 | 0.3954105277856191 | 6.222709099451701 | 0.3982095370690028 | 42.726816177368164 |
| C1 D3-768 v2 bs256 | 4-step | 0.4335075169801712 | 0.9009385108947754 | 0.4217509130636851 | 6.122863372166951 | 0.4304615656534831 | 29.896753629048664 |
| D3-768 v1 | 1-step | 0.4606700539588928 | 1.0770493547121684 | 0.4799826393524806 | 10.068293730417887 | 0.44001507262388867 | 68.56223742167155 |
| D3-768 v1 | 2-step | 0.4695396622021993 | 1.0396245916684468 | 0.46758099893728894 | 8.685036023457846 | 0.4446460356314977 | 54.422139485677086 |
| D3-768 v1 | 4-step | 0.48215360442797345 | 1.030478040377299 | 0.5094604988892873 | 8.924507141113281 | 0.48011915882428485 | 63.95642344156901 |
| D0-192 v1 (control) | 1-step | 0.35574503242969513 | 0.755034347375234 | 0.36209826171398163 | 7.404598077138265 | 0.3597241888443629 | 43.85509427388509 |
| D0-192 v1 (control) | 2-step | 0.3413599928220113 | 0.6913573841253916 | 0.35594816009203595 | 6.122009913126628 | 0.3540506064891815 | 34.179077784220375 |
| D0-192 v1 (control) | 4-step | 0.37215899924437207 | 0.706887940565745 | 0.38594917953014374 | 5.561465342839559 | 0.38967999815940857 | 26.001625061035156 |

vel+gravity reference (C0 seed 42 file): TF h=32 1.496030330657959, OP h=32 2214.91015625.

#### Per seed, test_id: on-policy median defect at h=32 (mm), selected weights

| config | seed | 1-step | 2-step | 4-step | falls 1>2>4 |
|---|---|---|---|---|---|
| C0 D3-768 v2 bs1024 | 42 | 67.20051574707031 | 55.732839584350586 | 49.82368850708008 | yes |
| C0 D3-768 v2 bs1024 | 43 | 68.6247673034668 | 51.49246406555176 | 50.2971248626709 | yes |
| C0 D3-768 v2 bs1024 | 44 | 63.759578704833984 | 48.456417083740234 | 39.768301010131836 | yes |
| C1 D3-768 v2 bs256 | 42 | 58.74743461608887 | 46.09020805358887 | 30.351377487182617 | yes |
| C1 D3-768 v2 bs256 | 43 | 48.99199676513672 | 38.54042625427246 | 31.00856304168701 | yes |
| C1 D3-768 v2 bs256 | 44 | 50.208234786987305 | 43.549814224243164 | 28.330320358276367 | yes |
| D3-768 v1 | 42 | 84.97118377685547 | 52.81013298034668 | 68.40137481689453 | 1>4 only |
| D3-768 v1 | 43 | 64.38574600219727 | 49.70477867126465 | 66.67264938354492 | no |
| D3-768 v1 | 44 | 56.329782485961914 | 60.75150680541992 | 56.79524612426758 | no |
| D0-192 v1 (control) | 42 | 40.43700981140137 | 34.1909065246582 | 26.61310863494873 | yes |
| D0-192 v1 (control) | 43 | 44.827545166015625 | 34.41991424560547 | 26.84910011291504 | yes |
| D0-192 v1 (control) | 44 | 46.30072784423828 | 33.92641258239746 | 24.5426664352417 | yes |

#### Per seed, test_id: teacher-forced median defect at h=32 (mm), selected weights

| config | seed | 1-step | 2-step | 4-step |
|---|---|---|---|---|
| C0 D3-768 v2 bs1024 | 42 | 0.42932625114917755 | 0.4318886548280716 | 0.4715914726257324 |
| C0 D3-768 v2 bs1024 | 43 | 0.43405215442180634 | 0.429375559091568 | 0.46682775020599365 |
| C0 D3-768 v2 bs1024 | 44 | 0.4304143041372299 | 0.4324590712785721 | 0.45771080255508423 |
| C1 D3-768 v2 bs256 | 42 | 0.39683711528778076 | 0.39539356529712677 | 0.4265047609806061 |
| C1 D3-768 v2 bs256 | 43 | 0.4030020833015442 | 0.40368635952472687 | 0.43547672033309937 |
| C1 D3-768 v2 bs256 | 44 | 0.3938290774822235 | 0.3955486863851547 | 0.4294032156467438 |
| D3-768 v1 | 42 | 0.4467514902353287 | 0.4499650150537491 | 0.48672647774219513 |
| D3-768 v1 | 43 | 0.43081820011138916 | 0.4377857595682144 | 0.4705965518951416 |
| D3-768 v1 | 44 | 0.4424755275249481 | 0.4461873322725296 | 0.4830344468355179 |
| D0-192 v1 (control) | 42 | 0.3555038571357727 | 0.3574086129665375 | 0.39006562530994415 |
| D0-192 v1 (control) | 43 | 0.369565024971962 | 0.35584211349487305 | 0.394020676612854 |
| D0-192 v1 (control) | 44 | 0.354103684425354 | 0.34890109300613403 | 0.38495369255542755 |

### Q1/Q2 test_ood: median one-frame defect (mm), selected weights, mean of the three seed medians

| config | stage | TF h=2 | OP h=2 | TF h=8 | OP h=8 | TF h=32 | OP h=32 |
|---|---|---|---|---|---|---|---|
| C0 D3-768 v2 bs1024 | 1-step | 0.4404447426398595 | 1.1144449710845947 | 0.45223282774289447 | 10.225331942240397 | 0.37516748408476513 | 77.50125885009766 |
| C0 D3-768 v2 bs1024 | 2-step | 0.4433940301338832 | 1.0605624318122864 | 0.4486992259820302 | 9.22859811782837 | 0.375594362616539 | 66.58634821573894 |
| C0 D3-768 v2 bs1024 | 4-step | 0.4919375578562419 | 1.1555676261583965 | 0.5073640644550323 | 8.693895022074381 | 0.40227995812892914 | 53.85530153910319 |
| C1 D3-768 v2 bs256 | 1-step | 0.3719037026166916 | 0.9613253474235535 | 0.3845220059156418 | 7.652842839558919 | 0.3148482988278071 | 67.07782936096191 |
| C1 D3-768 v2 bs256 | 2-step | 0.37290305892626446 | 0.933871308962504 | 0.3892274747292201 | 6.878402868906657 | 0.3158786743879318 | 48.09484418233236 |
| C1 D3-768 v2 bs256 | 4-step | 0.4296206484238307 | 1.0038197040557861 | 0.4469311734040578 | 6.715672254562378 | 0.3665498693784078 | 36.030548095703125 |
| D3-768 v1 | 1-step | 0.4630429744720459 | 1.1857926646868389 | 0.48977815608183545 | 11.114326159159342 | 0.39297496775786084 | 80.02918497721355 |
| D3-768 v1 | 2-step | 0.46820993224779767 | 1.1906440655390422 | 0.4898410240809123 | 9.87025006612142 | 0.38302601873874664 | 61.66562525431315 |
| D3-768 v1 | 4-step | 0.5098253140846888 | 1.224549412727356 | 0.526309460401535 | 10.146929264068604 | 0.41682779292265576 | 68.58918635050456 |
| D0-192 v1 (control) | 1-step | 0.37627361714839935 | 0.9475589791933695 | 0.38518425822257996 | 9.84296719233195 | 0.31420064469178516 | 65.82652727762859 |
| D0-192 v1 (control) | 2-step | 0.36194083591302234 | 0.9284104605515798 | 0.3813036034504573 | 9.034434159596762 | 0.3138631582260132 | 58.117682774861656 |
| D0-192 v1 (control) | 4-step | 0.40950413544972736 | 1.0099705855051677 | 0.42291389405727386 | 8.529894510904947 | 0.36601025859514874 | 42.79811032613119 |

vel+gravity reference (C0 seed 42 file): TF h=32 1.5092642307281494, OP h=32 2226.1221923828125.

#### Per seed, test_ood: on-policy median defect at h=32 (mm), selected weights

| config | seed | 1-step | 2-step | 4-step | falls 1>2>4 |
|---|---|---|---|---|---|
| C0 D3-768 v2 bs1024 | 42 | 78.9709243774414 | 72.49930191040039 | 54.97638511657715 | yes |
| C0 D3-768 v2 bs1024 | 43 | 77.58316040039062 | 62.347564697265625 | 58.62383270263672 | yes |
| C0 D3-768 v2 bs1024 | 44 | 75.94969177246094 | 64.91217803955078 | 47.9656867980957 | yes |
| C1 D3-768 v2 bs256 | 42 | 74.7770881652832 | 52.81056594848633 | 37.99308776855469 | yes |
| C1 D3-768 v2 bs256 | 43 | 65.5957145690918 | 41.149885177612305 | 39.46906661987305 | yes |
| C1 D3-768 v2 bs256 | 44 | 60.86068534851074 | 50.32408142089844 | 30.62948989868164 | yes |
| D3-768 v1 | 42 | 102.71340560913086 | 62.938209533691406 | 75.5422592163086 | 1>4 only |
| D3-768 v1 | 43 | 68.87405395507812 | 59.18666648864746 | 70.30040740966797 | no |
| D3-768 v1 | 44 | 68.50009536743164 | 62.871999740600586 | 59.92489242553711 | yes |
| D0-192 v1 (control) | 42 | 64.04213905334473 | 61.9326114654541 | 45.13106155395508 | yes |
| D0-192 v1 (control) | 43 | 68.95619201660156 | 57.6386661529541 | 44.05133628845215 | yes |
| D0-192 v1 (control) | 44 | 64.48125076293945 | 54.78177070617676 | 39.21193313598633 | yes |

#### Per seed, test_ood: teacher-forced median defect at h=32 (mm), selected weights

| config | seed | 1-step | 2-step | 4-step |
|---|---|---|---|---|
| C0 D3-768 v2 bs1024 | 42 | 0.3742816895246506 | 0.36771632730960846 | 0.4008256793022156 |
| C0 D3-768 v2 bs1024 | 43 | 0.37339016795158386 | 0.3769382834434509 | 0.4068361967802048 |
| C0 D3-768 v2 bs1024 | 44 | 0.3778305947780609 | 0.3821284770965576 | 0.39917799830436707 |
| C1 D3-768 v2 bs256 | 42 | 0.3140512853860855 | 0.31203141808509827 | 0.37182681262493134 |
| C1 D3-768 v2 bs256 | 43 | 0.3190217614173889 | 0.32640817761421204 | 0.3749704658985138 |
| C1 D3-768 v2 bs256 | 44 | 0.3114718496799469 | 0.30919642746448517 | 0.35285232961177826 |
| D3-768 v1 | 42 | 0.3898972272872925 | 0.38711945712566376 | 0.42972971498966217 |
| D3-768 v1 | 43 | 0.3862777650356293 | 0.3721909672021866 | 0.4084300845861435 |
| D3-768 v1 | 44 | 0.4027499109506607 | 0.3897676318883896 | 0.41232357919216156 |
| D0-192 v1 (control) | 42 | 0.3141065388917923 | 0.31889156997203827 | 0.3703346848487854 |
| D0-192 v1 (control) | 43 | 0.3199808597564697 | 0.31763024628162384 | 0.3770049810409546 |
| D0-192 v1 (control) | 44 | 0.3085145354270935 | 0.30506765842437744 | 0.3506911098957062 |

### Q4 test_id: on-policy median defect at h=32 by bucket (mm), selected weights, mean of seed medians

| config | stage | all | non_contact | contact | contact_onset | contact_separation | contact_transition |
|---|---|---|---|---|---|---|---|
| C0 D3-768 v2 bs1024 | 1-step | 66.52828725179036 | 23.961386998494465 | 105.77586491902669 | 107.51534271240234 | 111.65882746378581 | 109.60404968261719 |
| C0 D3-768 v2 bs1024 | 4-step | 46.62970479329427 | 23.230804443359375 | 64.84763463338216 | 64.85764376322429 | 56.464329401652016 | 61.73587163289388 |
| C1 D3-768 v2 bs256 | 1-step | 52.64922205607096 | 29.016455332438152 | 85.55315017700195 | 99.33676274617513 | 70.10460344950359 | 96.59985605875652 |
| C1 D3-768 v2 bs256 | 4-step | 29.896753629048664 | 14.68788226445516 | 47.12630971272787 | 45.76289494832357 | 41.05499521891276 | 44.91738255818685 |
| D3-768 v1 | 1-step | 68.56223742167155 | 31.380071957906086 | 114.75280888875325 | 99.4335110982259 | 137.0572255452474 | 115.36951700846355 |
| D3-768 v1 | 4-step | 63.95642344156901 | 36.427483876546226 | 78.92173894246419 | 79.99587122599284 | 62.76841735839844 | 77.6648178100586 |
| D0-192 v1 (control) | 1-step | 43.85509427388509 | 18.279046694437664 | 66.46438725789388 | 85.20443216959636 | 48.1217991511027 | 81.42650095621745 |
| D0-192 v1 (control) | 4-step | 26.001625061035156 | 9.812259356180826 | 43.49040412902832 | 50.64178911844889 | 26.948492368062336 | 47.822523752848305 |

windows per bucket at h=32: all 190, non_contact 64, contact 126, contact_onset 26, contact_separation 4, contact_transition 29

### Q4 test_ood: on-policy median defect at h=32 by bucket (mm), selected weights, mean of seed medians

| config | stage | all | non_contact | contact | contact_onset | contact_separation | contact_transition |
|---|---|---|---|---|---|---|---|
| C0 D3-768 v2 bs1024 | 1-step | 77.50125885009766 | 49.65464655558268 | 96.20431518554688 | 97.11339950561523 | 112.35557428995769 | 102.4540278116862 |
| C0 D3-768 v2 bs1024 | 4-step | 53.85530153910319 | 37.238091786702476 | 66.7222188313802 | 64.95424207051595 | 64.7841625213623 | 69.70014063517253 |
| C1 D3-768 v2 bs256 | 1-step | 67.07782936096191 | 45.1559944152832 | 82.61061350504558 | 89.30732091267903 | 90.54611460367839 | 91.53294626871745 |
| C1 D3-768 v2 bs256 | 4-step | 36.030548095703125 | 24.990360895792644 | 45.200243631998696 | 45.5964552561442 | 47.87330881754557 | 47.89919916788737 |
| D3-768 v1 | 1-step | 80.02918497721355 | 56.80947494506836 | 107.3364486694336 | 104.80707550048828 | 134.989133199056 | 115.56927490234375 |
| D3-768 v1 | 4-step | 68.58918635050456 | 54.47320048014323 | 80.03577423095703 | 76.05669212341309 | 81.43553797403972 | 81.45564270019531 |
| D0-192 v1 (control) | 1-step | 65.82652727762859 | 46.416133880615234 | 77.15774027506511 | 85.76314798990886 | 72.34863154093425 | 80.37263488769531 |
| D0-192 v1 (control) | 4-step | 42.79811032613119 | 30.62501843770345 | 50.97583516438802 | 59.3432502746582 | 44.532531102498375 | 54.84162902832031 |

windows per bucket at h=32: all 240, non_contact 97, contact 143, contact_onset 36, contact_separation 26, contact_transition 47

### Q5: selected against last-epoch weights (test_id, on-policy median defect at h=32, mm)

| run | stage | best_epoch | selected | final | pooled RMSE equal (all h, both splits) | weights |
|---|---|---|---|---|---|---|
| d3_768_v2_rerun_gh200_full_gc_s42 | 1-step | 3 | 67.20051574707031 | 67.20051574707031 | yes | identical |
| d3_768_v2_rerun_gh200_full_gc_s42 | 2-step | 2 | 55.732839584350586 | 55.732839584350586 | yes | identical |
| d3_768_v2_rerun_gh200_full_gc_s42 | 4-step | 2 | 49.82368850708008 | 49.82368850708008 | yes | identical |
| d3_768_v2_rerun_gh200_full_gc_s43 | 1-step | 3 | 68.6247673034668 | 68.6247673034668 | yes | identical |
| d3_768_v2_rerun_gh200_full_gc_s43 | 2-step | 2 | 51.49246406555176 | 51.49246406555176 | yes | identical |
| d3_768_v2_rerun_gh200_full_gc_s43 | 4-step | 2 | 50.2971248626709 | 50.2971248626709 | yes | identical |
| d3_768_v2_rerun_gh200_full_gc_s44 | 1-step | 3 | 63.759578704833984 | 63.759578704833984 | yes | identical |
| d3_768_v2_rerun_gh200_full_gc_s44 | 2-step | 2 | 48.456417083740234 | 48.456417083740234 | yes | identical |
| d3_768_v2_rerun_gh200_full_gc_s44 | 4-step | 1 | 39.768301010131836 | 48.23264122009277 | no | different |
| d3_768_v2_bd_C1_s42 | 1-step | 3 | 58.74743461608887 | 58.74743461608887 | yes | identical |
| d3_768_v2_bd_C1_s42 | 2-step | 2 | 46.09020805358887 | 46.09020805358887 | yes | identical |
| d3_768_v2_bd_C1_s42 | 4-step | 2 | 30.351377487182617 | 30.351377487182617 | yes | identical |
| d3_768_v2_bd_C1_s43 | 1-step | 3 | 48.99199676513672 | 48.99199676513672 | yes | identical |
| d3_768_v2_bd_C1_s43 | 2-step | 2 | 38.54042625427246 | 38.54042625427246 | yes | identical |
| d3_768_v2_bd_C1_s43 | 4-step | 2 | 31.00856304168701 | 31.00856304168701 | yes | identical |
| d3_768_v2_bd_C1_s44 | 1-step | 3 | 50.208234786987305 | 50.208234786987305 | yes | identical |
| d3_768_v2_bd_C1_s44 | 2-step | 2 | 43.549814224243164 | 43.549814224243164 | yes | identical |
| d3_768_v2_bd_C1_s44 | 4-step | 2 | 28.330320358276367 | 28.330320358276367 | yes | identical |
| d3_768_v1_rerun_gh200_full_s42 | 1-step | 11 | 84.97118377685547 | 66.6035041809082 | no | different |
| d3_768_v1_rerun_gh200_full_s42 | 2-step | 8 | 52.81013298034668 | 52.81013298034668 | yes | identical |
| d3_768_v1_rerun_gh200_full_s42 | 4-step | 8 | 68.40137481689453 | 68.40137481689453 | yes | identical |
| d3_768_v1_rerun_gh200_full_s43 | 1-step | 11 | 64.38574600219727 | 68.43025207519531 | no | different |
| d3_768_v1_rerun_gh200_full_s43 | 2-step | 8 | 49.70477867126465 | 49.70477867126465 | yes | identical |
| d3_768_v1_rerun_gh200_full_s43 | 4-step | 8 | 66.67264938354492 | 66.67264938354492 | yes | identical |
| d3_768_v1_rerun_gh200_full_s44 | 1-step | 11 | 56.329782485961914 | 65.2490005493164 | no | different |
| d3_768_v1_rerun_gh200_full_s44 | 2-step | 8 | 60.75150680541992 | 60.75150680541992 | yes | identical |
| d3_768_v1_rerun_gh200_full_s44 | 4-step | 7 | 56.79524612426758 | 58.359243392944336 | no | different |
| d0_192_v1_rerun_gh200_full_s42 | 1-step | 21 | 40.43700981140137 | 38.20309638977051 | no | different |
| d0_192_v1_rerun_gh200_full_s42 | 2-step | 12 | 34.1909065246582 | 34.1909065246582 | yes | identical |
| d0_192_v1_rerun_gh200_full_s42 | 4-step | 11 | 26.61310863494873 | 27.279465675354004 | no | different |
| d0_192_v1_rerun_gh200_full_s43 | 1-step | 17 | 44.827545166015625 | 36.06327247619629 | no | different |
| d0_192_v1_rerun_gh200_full_s43 | 2-step | 12 | 34.41991424560547 | 34.41991424560547 | yes | identical |
| d0_192_v1_rerun_gh200_full_s43 | 4-step | 12 | 26.84910011291504 | 26.84910011291504 | yes | identical |
| d0_192_v1_rerun_gh200_full_s44 | 1-step | 18 | 46.30072784423828 | 41.48538589477539 | no | different |
| d0_192_v1_rerun_gh200_full_s44 | 2-step | 12 | 33.92641258239746 | 33.92641258239746 | yes | identical |
| d0_192_v1_rerun_gh200_full_s44 | 4-step | 11 | 24.5426664352417 | 25.010045051574707 | no | different |
