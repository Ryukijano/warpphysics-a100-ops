#!/bin/bash
#SBATCH --job-name=wp_s0_smoke
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --output=/projects/u6xn/warpphysics/logs/s0_smoke_%j.out
# S0: does the stack work on GH200? Unit tests, then the tiny end-to-end pipeline
# (isambard/smoke_pipeline.py: simulate -> latent caches -> D0/D3 1-step -> resumed 2/4-step).
# Produces no reportable numbers. Everything else waits for this to pass.
source /projects/u6xn/warpphysics/repo/isambard/common.sh
OUT=${RUNS}/s0_smoke_${SLURM_JOB_ID:-none}
stamp "${OUT}"
cat "${OUT}/stamp.txt"
echo "[$(ts)] UNIT TESTS"
wp_exec "${PY}" -m pytest -q -p no:cacheprovider tests 2>&1 | tee "${OUT}/pytest.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[$(ts)] STOP: unit tests failed" >&2; exit 3; }
echo "[$(ts)] PIPELINE SMOKE"
wp_exec "${PY}" isambard/smoke_pipeline.py --workdir "${OUT}/work" --workers 16 2>&1 | tee "${OUT}/smoke.txt"
rc=${PIPESTATUS[0]}
echo "[$(ts)] done rc=${rc}"
exit "${rc}"
