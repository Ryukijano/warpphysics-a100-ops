#!/bin/bash
# HANDOFF item 4: solver-based physics check (isambard/DESIGN_2026-12-15_physics_check.md, approved 2026-12-15).
# Evaluation only: reads the checkpoints of existing runs and writes ${WP}/physics_check/<run>/physics_check.json.
# The runs below are the design's and must not be changed.
#   SEED=42 bash isambard/r4_physics_check.sh                               # print the sbatch commands only
#   SEED=42 RUN=d3_768_v2_bd_C1_s42 bash isambard/r4_physics_check.sh --submit   # submit one run (the smoke job)
#   SEED=42 bash isambard/r4_physics_check.sh --submit                      # submit every run for this seed
# SEED is required (the design uses 42, 43 and 44). A run is skipped (exit status non-zero) if a job of the same
# name is queued or running, or if its output folder exists. The job itself claims the folder with an atomic mkdir.
# A folder left by a failed or killed job (no exit_code 0 with physics_check.json) blocks resubmission; with
# RECLAIM=1 and --submit it is moved to ${WP}/physics_check_failed/<run>_<UTC time> (never deleted) and the run
# is resubmitted. A finished run (exit_code 0 and physics_check.json) is never reclaimed. Reclaim fails closed: it
# needs squeue to run without error and to show no job of that name, checked again right before the move.
# Inside the Slurm job this script is called again with --job and RUN_NAME set.
# Under Slurm the script runs from a spool copy, so fall back to the common.sh of the clone in WP_REPO (exported
# to the job by the launcher), else the default clone.
if [ -f "$(dirname "$0")/common.sh" ]; then source "$(dirname "$0")/common.sh"
else source "${WP_REPO:-/projects/u6xn/warpphysics/repo}/isambard/common.sh"; fi
OUT_ROOT=${WP}/physics_check

if [ "${1:-}" = "--job" ]; then
  : "${RUN_NAME:?}"
  OUT=${OUT_ROOT}/${RUN_NAME}
  mkdir -p "${OUT_ROOT}"
  mkdir "${OUT}" 2>/dev/null || { echo "STOP: ${OUT} exists; physics check already run or running" >&2; exit 2; }
  stamp "${OUT}"
  echo "[$(ts)] start physics check ${RUN_NAME}"
  wp_exec "${PY}" isambard/physics_check.py --run-dir "${RUNS}/${RUN_NAME}" --out-root "${OUT_ROOT}" \
    --wp-root "${WP}" --workers "${SLURM_CPUS_ON_NODE:-64}" 2>&1 | tee "${OUT}/run.log"
  rc=${PIPESTATUS[0]}
  echo "${rc}" > "${OUT}/exit_code"
  echo "[$(ts)] done ${RUN_NAME} rc=${rc}"
  exit "${rc}"
fi

RUN_PATTERNS=(
  "d3_768_v2_rerun_gh200_full_gc_s%s"   # C0: D3-768 v2, batch 1024
  "d3_768_v2_bd_C1_s%s"                 # C1: D3-768 v2, batch 256
  "d3_768_v1_rerun_gh200_full_s%s"      # D3-768 v1
  "d0_192_v1_rerun_gh200_full_s%s"      # D0-192 v1 (positive control)
)
SUBMIT=0; [ "${1:-}" = "--submit" ] && SUBMIT=1
[ -n "${SEED:-}" ] || { echo "SEED is required (the design uses 42, 43 and 44)" >&2; exit 2; }
[[ "${SEED}" =~ ^(42|43|44)$ ]] || { echo "SEED=${SEED}: the design covers seeds 42, 43 and 44 only" >&2; exit 2; }
FAILED=0; MATCHED=0
for pat in "${RUN_PATTERNS[@]}"; do
  # shellcheck disable=SC2059  # the patterns are fixed above
  run_name=$(printf "${pat}" "${SEED}")
  [ -n "${RUN:-}" ] && [ "${run_name}" != "${RUN}" ] && continue
  MATCHED=1
  # Runs launched before r1_dynamics.sbatch wrote exit_code have none: require the six checkpoints and three
  # eval JSONs instead, and exit_code 0 where the file exists.
  if [ -f "${RUNS}/${run_name}/exit_code" ] && [ "$(cat "${RUNS}/${run_name}/exit_code")" != "0" ]; then
    echo "SKIP ${run_name}: exit_code is not 0" >&2; FAILED=1; continue
  fi
  n_ckpt=$(ls "${RUNS}/${run_name}"/*_s"${SEED}".pt 2>/dev/null | wc -l)
  n_eval=$(ls "${RUNS}/${run_name}"/eval_*_s"${SEED}".json 2>/dev/null | wc -l)
  if [ "${n_ckpt}" != "6" ] || [ "${n_eval}" != "3" ]; then
    echo "SKIP ${run_name}: ${n_ckpt} checkpoints and ${n_eval} eval JSONs (need 6 and 3)" >&2; FAILED=1; continue
  fi
  if command -v squeue >/dev/null 2>&1 && [ -n "$(squeue -h -u "${USER:-$(id -un)}" -n "wp_pc_${run_name}" -o %i 2>/dev/null)" ]; then
    echo "SKIP ${run_name}: a job named wp_pc_${run_name} is already queued or running" >&2; FAILED=1; continue
  fi
  out_dir="${OUT_ROOT}/${run_name}"
  if [ -e "${out_dir}" ]; then
    if [ -f "${out_dir}/physics_check.json" ] && [ "$(cat "${out_dir}/exit_code" 2>/dev/null)" = "0" ]; then
      echo "SKIP ${run_name}: already done (${out_dir})" >&2; FAILED=1; continue
    fi
    if [ "${RECLAIM:-0}" != "1" ]; then
      echo "SKIP ${run_name}: ${out_dir} is left by a failed or killed job; RECLAIM=1 moves it aside" >&2
      FAILED=1; continue
    fi
    # Fail closed: never move a folder unless the queue can be read and shows no job for this run.
    if ! command -v squeue >/dev/null 2>&1; then
      echo "SKIP ${run_name}: squeue is not available, so the queue state is unknown; not reclaiming" >&2
      FAILED=1; continue
    fi
    if ! q=$(squeue -h -u "${USER:-$(id -un)}" -n "wp_pc_${run_name}" -o %i 2>/dev/null); then
      echo "SKIP ${run_name}: squeue failed, so the queue state is unknown; not reclaiming" >&2; FAILED=1; continue
    fi
    if [ -n "${q}" ]; then
      echo "SKIP ${run_name}: job ${q} is queued or running; not reclaiming" >&2; FAILED=1; continue
    fi
    dest="${WP}/physics_check_failed/${run_name}_$(date -u +%Y%m%dT%H%M%SZ)"
    if [ "${SUBMIT}" = "1" ]; then
      mkdir -p "${WP}/physics_check_failed" && mv "${out_dir}" "${dest}" \
        || { echo "SKIP ${run_name}: could not move ${out_dir} aside" >&2; FAILED=1; continue; }
      echo "moved ${out_dir} -> ${dest}"
    else
      echo "(dry run) would move ${out_dir} -> ${dest}"
    fi
  fi
  cmd=(sbatch --job-name="wp_pc_${run_name}" --nodes=1 --gpus=1 --cpus-per-task=72 --mem=230000M
       --time=08:00:00 --output="${LOGS}/r4_%x_%j.out"
       --export=ALL,RUN_NAME="${run_name}",WP_REPO="${REPO}" "${REPO}/isambard/r4_physics_check.sh" --job)
  printf '%q ' "${cmd[@]}"; echo
  if [ "${SUBMIT}" = "1" ]; then
    "${cmd[@]}" || { echo "SBATCH FAILED for ${run_name}" >&2; FAILED=1; }
  fi
done
[ "${MATCHED}" = "1" ] || { echo "RUN=${RUN} is not one of the design's runs for SEED=${SEED}" >&2; exit 2; }
[ "${SUBMIT}" = "1" ] || echo "(dry run; add --submit to submit)"
[ "${FAILED}" = "0" ] || { echo "one or more runs were skipped or not submitted" >&2; exit 1; }
