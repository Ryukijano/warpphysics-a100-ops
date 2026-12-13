#!/bin/bash
# Submit the four 2026-12-03 reruns so their 2-step and 4-step stages finish, each from its own
# downloaded 1-step checkpoint (HANDOFF.md, "What is left" item 1). Flags are copied from HANDOFF.md's
# run table and must not be changed (pre-registered). Run on the login node from the repo clone, after
# s0_smoke, fetch_checkpoints and c0_caches have all succeeded.
#   bash isambard/r1_resume_all.sh            # print the sbatch commands only
#   bash isambard/r1_resume_all.sh --submit   # submit them
# Set FULL=1 to retrain from scratch instead (no --init-1step; the 1-step stage is retrained and
# re-evaluated on GH200). Run names get a _gh200 suffix either way so nothing collides with Qualia runs.
# Set EVAL1STEP=1 to only evaluate each downloaded 1-step checkpoint on the regenerated test splits
# (--eval-1step-only, no training): the same-data, same-hardware baseline for the resumed 2/4-step rows.
# Set GRAD_CKPT=1 to add --grad-ckpt (D3 activation checkpointing: same arithmetic, less GPU memory);
# run names get a _gc suffix. RUN_FILTER=<run name> submits only that row.
# MEM=<sbatch --mem value> overrides host memory. Without MEM, cloth_v2 runs request 230000M: the 1-GPU
# default, 115000M, OOM-killed two v2 jobs while loading data. cloth_v1 runs keep the default.
# SEED=<n> adds --seed n and a _s<n> suffix to the run name. Resume and eval-only runs must use seed 42,
# the seed of the downloaded 1-step checkpoints; use FULL=1 for any other seed. SEED must be a plain
# non-negative integer without leading zeros (42, not 042), at most 4294967295, so the _s<n> folder name matches the
# runner's eval file names and isambard/aggregate_seeds.py finds it.
# A run is skipped (and the exit status is non-zero) if its runs/ folder already exists or a job with
# the same name is already queued or running; r1_dynamics.sbatch also claims the folder atomically.
# Exit status is non-zero if any run was skipped or any sbatch call failed.
source "$(dirname "$0")/common.sh"
V1="--data-dir data/cloth_v1"
V2="--data-dir data/cloth_v2 --abs-cache artifacts/e1_v2 --res-cache artifacts/phase2_reps_v2 --abs-vae-ckpt artifacts/e1_v2/spatial_vae_kl1e-4.pt --res-vae-ckpt artifacts/phase2_reps_v2/resid_vae_8x8x16.pt"
#     run name          ONLY  flags after --stage d0_d3
RUNS_TABLE=(
  "d3_512_v2_rerun|d3|${V2} --d-model 512 --n-layers 8 --n-heads 8 --batch-mult 8.0 --epochs-tf 5 --rec-epochs-d3 2"
  "d3_768_v2_rerun|d3|${V2} --d-model 768 --n-layers 8 --n-heads 12 --batch-mult 8.0 --epochs-tf 3 --rec-epochs-d3 2"
  "d3_768_v1_rerun|d3|${V1} --d-model 768 --n-layers 8 --n-heads 12 --batch-mult 2.0"
  "d0_192_v1_rerun|d0|${V1} --cnn-base-ch 192 --batch-mult 2.0"
)
declare -A ONE_STEP=([d3]=D3_ded_resid_tf_1step_s42.pt [d0]=D0_cnn_1step_tf_s42.pt)
SUBMIT=0; [ "${1:-}" = "--submit" ] && SUBMIT=1
if [ -n "${SEED:-}" ] && ! [[ "${SEED}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "SEED=${SEED} is not a plain non-negative integer (no sign, no leading zeros)" >&2; exit 2
fi
# np.random.seed accepts 0..2**32-1. Compare as strings (length, then lexically) so huge values cannot
# overflow bash arithmetic.
if [ -n "${SEED:-}" ] && { [ "${#SEED}" -gt 10 ] || { [ "${#SEED}" -eq 10 ] && [[ "${SEED}" > "4294967295" ]]; }; }; then
  echo "SEED=${SEED} is above 4294967295, the largest seed np.random.seed accepts" >&2; exit 2
fi
if [ -n "${SEED:-}" ] && [ "${FULL:-0}" != "1" ] && [ "${SEED}" != "42" ]; then
  echo "SEED=${SEED} needs FULL=1: the downloaded 1-step checkpoints are seed 42" >&2; exit 2
fi
FAILED=0
for row in "${RUNS_TABLE[@]}"; do
  IFS='|' read -r name only flags <<< "${row}"
  [ -n "${RUN_FILTER:-}" ] && [ "${name}" != "${RUN_FILTER}" ] && continue
  init=""
  if [ "${FULL:-0}" != "1" ]; then
    mapfile -t hits < <(find "${CKPT_HF}/rerun_dec3/${name}" -name "${ONE_STEP[$only]}" 2>/dev/null)
    if [ "${#hits[@]}" -ne 1 ]; then
      echo "SKIP ${name}: expected one ${ONE_STEP[$only]} under ${CKPT_HF}/rerun_dec3/${name}, found ${#hits[@]}" >&2
      FAILED=1
      continue
    fi
    init=${hits[0]}
  fi
  run_name="${name}_gh200$([ "${FULL:-0}" = "1" ] && echo _full || echo _resume)"
  if [ "${EVAL1STEP:-0}" = "1" ]; then
    [ -n "${init}" ] || { echo "EVAL1STEP=1 cannot be combined with FULL=1" >&2; exit 2; }
    run_name="${name}_gh200_eval1step"; flags="${flags} --eval-1step-only"
  fi
  if [ "${GRAD_CKPT:-0}" = "1" ]; then run_name="${run_name}_gc"; flags="${flags} --grad-ckpt"; fi
  if [ -n "${SEED:-}" ]; then run_name="${run_name}_s${SEED}"; flags="${flags} --seed ${SEED}"; fi
  if [ -e "${RUNS}/${run_name}" ]; then
    echo "SKIP ${run_name}: ${RUNS}/${run_name} already exists" >&2; FAILED=1; continue
  fi
  if command -v squeue >/dev/null 2>&1 && [ -n "$(squeue -h -u "${USER}" -n "wp_${run_name}" -o %i 2>/dev/null)" ]; then
    echo "SKIP ${run_name}: a job named wp_${run_name} is already queued or running" >&2; FAILED=1; continue
  fi
  mem=${MEM:-}
  [ -z "${mem}" ] && [[ "${flags}" == *cloth_v2* ]] && mem=230000M
  cmd=(sbatch --job-name="wp_${run_name}" ${mem:+--mem=${mem}}
       --export=ALL,RUN_NAME="${run_name}",ONLY="${only}",RUN_FLAGS="${flags}",INIT_1STEP="${init}"
       "${REPO}/isambard/r1_dynamics.sbatch")
  printf '%q ' "${cmd[@]}"; echo
  if [ "${SUBMIT}" = "1" ]; then
    "${cmd[@]}" || { echo "SBATCH FAILED for ${run_name}" >&2; FAILED=1; }
  fi
done
[ "${SUBMIT}" = "1" ] || echo "(dry run; add --submit to submit)"
[ "${FAILED}" = "0" ] || { echo "one or more runs were skipped or not submitted" >&2; exit 1; }
