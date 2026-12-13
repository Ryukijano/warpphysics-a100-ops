#!/bin/bash
#SBATCH --job-name=wp_r1_dyn
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=/projects/u6xn/warpphysics/logs/r1_%x_%j.out
# R1: one Phase 2 dynamics run on one GPU (no GPU sharing: shared GPUs caused the Dec 2 OOMs).
# Submitted by isambard/r1_resume_all.sh, which sets:
#   RUN_NAME   output folder name under runs/ (must not exist yet; there is no skip-existing logic)
# The folder is claimed with a plain mkdir, which is atomic: if two jobs with the same RUN_NAME start
# together, exactly one gets it and the other stops before writing anything.
# On exit the job writes ${OUT}/exit_code (the runner's exit status). isambard/aggregate_seeds.py treats
# a run without exit_code, or with a non-zero one, as unfinished.
#   ONLY       d0 or d3
#   RUN_FLAGS  flags after --stage d0_d3, exactly as in HANDOFF.md
#   INIT_1STEP optional: a 1-step checkpoint; then only the 2-step and 4-step stages run
# The walltime is the cluster maximum because GH200 epoch times are not measured yet.
source /projects/u6xn/warpphysics/repo/isambard/common.sh
: "${RUN_NAME:?}" "${ONLY:?}" "${RUN_FLAGS:?}"
OUT=${RUNS}/${RUN_NAME}
mkdir -p "${RUNS}"
mkdir "${OUT}" 2>/dev/null || { echo "STOP: ${OUT} exists or cannot be created; pick a new RUN_NAME" >&2; exit 2; }
stamp "${OUT}"
{ echo "RUN_NAME=${RUN_NAME}"; echo "ONLY=${ONLY}"; echo "RUN_FLAGS=${RUN_FLAGS}"; echo "INIT_1STEP=${INIT_1STEP:-}"; } > "${OUT}/launch.txt"
EXTRA=()
[ -n "${INIT_1STEP:-}" ] && EXTRA=(--init-1step "${INIT_1STEP}")
echo "[$(ts)] start ${RUN_NAME}"
# shellcheck disable=SC2086  # RUN_FLAGS is a flag list on purpose
wp_exec env ONLY="${ONLY}" WARPPHYSICS_QUALIA_DIR="${OUT}/qualia_rows" \
  "${PY}" scripts/run_phase2_dynamics_big2.py --stage d0_d3 ${RUN_FLAGS} --out-dir "${OUT}" "${EXTRA[@]}" \
  2>&1 | tee "${OUT}/run.log"
rc=${PIPESTATUS[0]}
echo "${rc}" > "${OUT}/exit_code"
echo "[$(ts)] done ${RUN_NAME} rc=${rc}"
exit "${rc}"
