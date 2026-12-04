#!/bin/bash
# Download the checkpoints the continuation needs from the private Hugging Face repo, then verify them.
# Run on the login node AFTER Yana has logged in to Hugging Face herself (`hf auth login`); this
# script never asks for, reads or stores a token.
# Fetches MANIFEST.json, the two VAEs (e1/, phase2_reps/) and rerun_dec3/ (1-step checkpoints, about
# a few GB). Nothing else (the canonical and scaled_v2 checkpoints are not needed for the resume runs).
source "$(dirname "$0")/common.sh"
set -e
# `hf` comes from the container (it ships huggingface_hub, so pip does not add one to the venv).
apptainer exec "${BINDS[@]}" "${SIF}" hf download Ryukijano/warpphysics-phase2-checkpoints \
  --include "MANIFEST.json" --include "e1/*" --include "phase2_reps/*" --include "rerun_dec3/*" \
  --local-dir "${CKPT_HF}"   # one --include per pattern: hf 1.x reads extra bare patterns as filenames
apptainer exec "${BINDS[@]}" --pwd "${REPO}" "${SIF}" "${PY}" isambard/verify_hf_download.py "${CKPT_HF}"
