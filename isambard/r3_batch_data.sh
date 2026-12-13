#!/bin/bash
# HANDOFF item 3: separate training-set size from batch size. Submits cells C1-C3 of the 2x2 in
# isambard/DESIGN_2026-12-13_batch_vs_data.md (approved 2026-12-13). C0 is the existing
# d3_768_v2_rerun_gh200_full_gc_s<seed> run. All cells: D3-768 on the v2 pool, from scratch, --grad-ckpt,
# and the same number of training samples seen. The flags below are the design's and must not be changed.
#   SEED=42 bash isambard/r3_batch_data.sh            # print the sbatch commands only
#   SEED=42 bash isambard/r3_batch_data.sh --submit   # submit them
# SEED is required: a plain non-negative integer, at most 4294967295. CELL=C1|C2|C3 submits one cell.
# A cell is skipped (exit status non-zero) if its runs/ folder exists or a job of the same name is
# queued or running; r1_dynamics.sbatch also claims the folder atomically and writes exit_code.
source "$(dirname "$0")/common.sh"
V2="--data-dir data/cloth_v2 --abs-cache artifacts/e1_v2 --res-cache artifacts/phase2_reps_v2 --abs-vae-ckpt artifacts/e1_v2/spatial_vae_kl1e-4.pt --res-vae-ckpt artifacts/phase2_reps_v2/resid_vae_8x8x16.pt"
ARCH="--d-model 768 --n-layers 8 --n-heads 12 --grad-ckpt"
#     cell | flags after --stage d0_d3 (besides V2, ARCH and --seed)
CELLS=(
  "C1|--batch-mult 2.0 --epochs-tf 3 --rec-epochs-d3 2"
  "C2|--train-subset 200 --batch-mult 8.0 --epochs-tf 30 --rec-epochs-d3 20"
  "C3|--train-subset 200 --batch-mult 2.0 --epochs-tf 30 --rec-epochs-d3 20"
)
SUBMIT=0; [ "${1:-}" = "--submit" ] && SUBMIT=1
[ -n "${SEED:-}" ] || { echo "SEED is required (the design uses 42, 43 and 44)" >&2; exit 2; }
if ! [[ "${SEED}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "SEED=${SEED} is not a plain non-negative integer (no sign, no leading zeros)" >&2; exit 2
fi
if [ "${#SEED}" -gt 10 ] || { [ "${#SEED}" -eq 10 ] && [[ "${SEED}" > "4294967295" ]]; }; then
  echo "SEED=${SEED} is above 4294967295, the largest seed np.random.seed accepts" >&2; exit 2
fi
FAILED=0; MATCHED=0
for row in "${CELLS[@]}"; do
  IFS='|' read -r cell cflags <<< "${row}"
  [ -n "${CELL:-}" ] && [ "${cell}" != "${CELL}" ] && continue
  MATCHED=1
  run_name="d3_768_v2_bd_${cell}_s${SEED}"
  flags="${V2} ${ARCH} ${cflags} --seed ${SEED}"
  if [ -e "${RUNS}/${run_name}" ]; then
    echo "SKIP ${run_name}: ${RUNS}/${run_name} already exists" >&2; FAILED=1; continue
  fi
  if command -v squeue >/dev/null 2>&1 && [ -n "$(squeue -h -u "${USER}" -n "wp_${run_name}" -o %i 2>/dev/null)" ]; then
    echo "SKIP ${run_name}: a job named wp_${run_name} is already queued or running" >&2; FAILED=1; continue
  fi
  cmd=(sbatch --job-name="wp_${run_name}" --mem=230000M
       --export=ALL,RUN_NAME="${run_name}",ONLY=d3,RUN_FLAGS="${flags}",INIT_1STEP=
       "${REPO}/isambard/r1_dynamics.sbatch")
  printf '%q ' "${cmd[@]}"; echo
  if [ "${SUBMIT}" = "1" ]; then
    "${cmd[@]}" || { echo "SBATCH FAILED for ${run_name}" >&2; FAILED=1; }
  fi
done
[ "${MATCHED}" = "1" ] || { echo "CELL=${CELL} matches no cell (C1, C2, C3)" >&2; exit 2; }
[ "${SUBMIT}" = "1" ] || echo "(dry run; add --submit to submit)"
[ "${FAILED}" = "0" ] || { echo "one or more cells were skipped or not submitted" >&2; exit 1; }
