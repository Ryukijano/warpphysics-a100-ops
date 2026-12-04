#!/bin/bash
# One-time setup on an Isambard-AI login node (Yana runs `clifton auth` and ssh first).
#   1. folders under /projects/u6xn/warpphysics
#   2. repo/data and repo/artifacts symlinks (the training scripts use relative data/ and artifacts/ paths)
#   3. a venv inside the container that reuses the container's torch/numpy/scipy (--system-site-packages)
#   4. the XPBD C kernel built for aarch64
# Usage: bash isambard/setup_env.sh   (from the repo clone at /projects/u6xn/warpphysics/repo)
source "$(dirname "$0")/common.sh"
set -e
mkdir -p "${DATA}" "${CKPT_HF}" "${ART}" "${RUNS}" "${LOGS}"
[ -d "${REPO}/.git" ] || { echo "clone the repo to ${REPO} first" >&2; exit 2; }
for d in data artifacts; do
  if [ -e "${REPO}/${d}" ] && [ ! -L "${REPO}/${d}" ]; then echo "${REPO}/${d} exists and is not a symlink; stop" >&2; exit 2; fi
  ln -sfn "${WP}/${d}" "${REPO}/${d}"
done
if [ ! -e "${WP}/venv/bin/python" ] && [ ! -L "${WP}/venv/bin/python" ]; then
  apptainer exec "${BINDS[@]}" "${SIF}" python -m venv --system-site-packages "${WP}/venv"
fi
# Only packages the container may lack; torch, numpy and scipy come from the container.
apptainer exec "${BINDS[@]}" "${SIF}" "${PY}" -m pip install --quiet \
  "tqdm>=4.65" "einops>=0.7" "imageio>=2.30" "matplotlib>=3.7" "pytest>=7.0" "huggingface_hub>=0.34"   # 0.34+ ships the `hf` command
apptainer exec "${BINDS[@]}" --pwd "${REPO}" "${SIF}" bash -c "PATH=${WP}/venv/bin:\$PATH bash scripts/build_xpbd.sh"
apptainer exec "${BINDS[@]}" "${SIF}" "${PY}" -m pip freeze > "${WP}/venv_freeze.txt"
echo "setup done; package list in ${WP}/venv_freeze.txt"
