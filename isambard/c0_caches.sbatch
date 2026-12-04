#!/bin/bash
#SBATCH --job-name=wp_c0_caches
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=/projects/u6xn/warpphysics/logs/c0_caches_%j.out
# C0: latent caches for cloth_v1 and cloth_v2 from the DOWNLOADED v1 VAEs (the same weights the
# rerun 1-step checkpoints were trained against). Trains nothing. Needs e0_data and fetch_checkpoints.
# Output layout matches the HANDOFF.md flags: artifacts/{e1,phase2_reps} for v1 and
# artifacts/{e1_v2,phase2_reps_v2} for v2, each with a copy of the VAE checkpoint.
source /projects/u6xn/warpphysics/repo/isambard/common.sh
OUT=${RUNS}/c0_caches_${SLURM_JOB_ID:-none}
stamp "${OUT}"
ABS=${CKPT_HF}/e1/spatial_vae_kl1e-4.pt
RES=${CKPT_HF}/phase2_reps/resid_vae_8x8x16.pt
for f in "${ABS}" "${RES}" "${DATA}/cloth_v1/train.pt" "${DATA}/cloth_v2/train.pt"; do
  [ -f "${f}" ] || { echo "STOP: missing ${f}" >&2; exit 2; }
done
for d in e1 phase2_reps e1_v2 phase2_reps_v2; do
  [ -e "${ART}/${d}" ] && { echo "STOP: ${ART}/${d} exists; move it aside first (no overwrite)" >&2; exit 2; }
done
wp_exec "${PY}" isambard/rebuild_latent_caches.py --data-dir data/cloth_v1 --abs-vae-ckpt "${ABS}" --res-vae-ckpt "${RES}" \
  --out-abs artifacts/e1 --out-res artifacts/phase2_reps || { echo "[$(ts)] STOP: v1 caches failed" >&2; exit 3; }
wp_exec "${PY}" isambard/rebuild_latent_caches.py --data-dir data/cloth_v2 --abs-vae-ckpt "${ABS}" --res-vae-ckpt "${RES}" \
  --out-abs artifacts/e1_v2 --out-res artifacts/phase2_reps_v2 || { echo "[$(ts)] STOP: v2 caches failed" >&2; exit 3; }
cp "${ART}/phase2_reps/latent_cache_manifest.json" "${OUT}/manifest_v1.json"
cp "${ART}/phase2_reps_v2/latent_cache_manifest.json" "${OUT}/manifest_v2.json"
echo "[$(ts)] done"
