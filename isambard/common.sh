# Sourced by every isambard/*.sbatch and isambard/*.sh script. Paths are for project u6xn.
# This project's folder is /projects/u6xn/warpphysics; never write anywhere else under /projects/u6xn.
set -uo pipefail
export PYTHONNOUSERSITE=1   # keep ~/.local out of the container python

WP=${WP_ROOT:-/projects/u6xn/warpphysics}   # WP_ROOT only for dry-run tests elsewhere
REPO=${WP_REPO:-${WP}/repo}             # git clone of Ryukijano/warpphysics-a100-ops
DATA=${WP}/data                         # cloth_v1/, cloth_v2/ (regenerated here; never uploaded anywhere)
CKPT_HF=${WP}/ckpt_hf                   # Hugging Face download of warpphysics-phase2-checkpoints
ART=${WP}/artifacts                     # latent caches (e1, phase2_reps, e1_v2, phase2_reps_v2)
RUNS=${WP}/runs                         # one fresh folder per training run
LOGS=${WP}/logs                         # Slurm stdout/stderr (must exist before sbatch)
SIF=/projects/u6xn/sif-images/pytorch_26.09-py3.sif
# The venv python is a symlink that is only valid INSIDE the container: never test it with -x on the bare node.
PY=${WP}/venv/bin/python
BINDS=(--bind "${WP}:${WP}")

ts() { date -u +%FT%TZ; }

# wp_exec <cmd...>: run inside the container from the repository root, with GPU access.
wp_exec() {
  apptainer exec --nv "${BINDS[@]}" --pwd "${REPO}" \
    --env "PYTHONPATH=${REPO}/src:${REPO}/warp_ops/shim" \
    --env "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
    --env "PYTHONNOUSERSITE=1" \
    "${SIF}" "$@"
}

# stamp <out_dir>: record exactly what ran (git state, container, python stack, GPU).
stamp() {
  local out="$1"; mkdir -p "${out}"
  {
    echo "job=${SLURM_JOB_ID:-none} host=$(hostname) utc=$(ts)"
    echo "git_head=$(git -C "${REPO}" rev-parse HEAD 2>/dev/null)"
    echo "git_dirty_files:"; git -C "${REPO}" status --porcelain 2>/dev/null
    echo "sif=${SIF}"; sha256sum "${SIF}" 2>/dev/null | cut -c1-16
  } > "${out}/stamp.txt"
  wp_exec "${PY}" - >> "${out}/stamp.txt" 2>&1 <<'EOF'
import platform, sys, torch
print("python", sys.version.split()[0], platform.machine())
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("tf32_matmul", torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn", torch.backends.cudnn.allow_tf32)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
from warpphysics.physics.cloth_solver import _xpbd_clib_candidates, _load_xpbd_clib
print("xpbd_c_kernel", bool(_load_xpbd_clib()), [p.name for p in _xpbd_clib_candidates() if p.exists()])
EOF
}
