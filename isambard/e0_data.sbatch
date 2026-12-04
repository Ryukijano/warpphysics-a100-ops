#!/bin/bash
#SBATCH --job-name=wp_e0_data
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=/projects/u6xn/warpphysics/logs/e0_data_%j.out
# E0: regenerate cloth_v1 and cloth_v2 with the committed generator and its default solver settings.
# CPU-bound simulation; one GPU is requested only because CPU-only job rules on Isambard are not yet
# known. The walltime is a guess: generation time on GH200 has not been measured.
# WARPPHYSICS_REQUIRE_XPBD_C=1 makes a missing C kernel an error, so the solver path cannot silently
# change to the PyTorch sweep. The original datasets were never stored, so bit-identity to them cannot
# be checked; the split hashes written here are the reference from now on.
source /projects/u6xn/warpphysics/repo/isambard/common.sh
WORKERS=${WORKERS:-64}
OUT=${RUNS}/e0_data_${SLURM_JOB_ID:-none}
stamp "${OUT}"
for d in cloth_v1 cloth_v2; do
  [ -e "${DATA}/${d}" ] && { echo "STOP: ${DATA}/${d} exists; move it aside first (no overwrite)" >&2; exit 2; }
done
echo "[$(ts)] cloth_v1"
wp_exec env WARPPHYSICS_REQUIRE_XPBD_C=1 WARPPHYSICS_QUALIA_DIR="${OUT}/qualia_rows" \
  "${PY}" scripts/run_e0_convergence_and_dataset.py --mode generate --workers "${WORKERS}" \
  || { echo "[$(ts)] STOP: v1 generation failed" >&2; exit 3; }
echo "[$(ts)] cloth_v2"
wp_exec env WARPPHYSICS_REQUIRE_XPBD_C=1 \
  "${PY}" scripts/gen_scaled_v2.py --src data/cloth_v1 --out-dir data/cloth_v2 --n-train 2000 --base-seed 100000 \
  --workers "${WORKERS}" || { echo "[$(ts)] STOP: v2 generation failed" >&2; exit 3; }
# cloth_v2/shards/ holds per-chunk copies of train.pt (merged above, about 15 GB). Kept; delete by hand if space is short.
( cd "${DATA}" && sha256sum cloth_v1/* cloth_v2/*.pt cloth_v2/*.json ) | tee "${OUT}/data_sha256.txt"
echo "[$(ts)] done"
