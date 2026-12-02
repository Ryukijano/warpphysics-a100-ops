# WarpPhysics A100 operations

Operational scripts, run notes and integrity audits for the WarpPhysics latent-dynamics experiments on Quadrillion Qualia (A100-SXM4-80GB).

Source code, datasets (about 7.2 GB) and checkpoints (about 2.4 GB of artifacts) are not in this repository. They live in the Qualia workspace and in a backup tarball and are not yet exported.

## Contents
- `experiment_queue.yaml`: resumable job queue with a credit deadline (2026-12-03T00:00:00Z, 30 min margin).
- `run_experiments.py`: runs queued jobs, skips completed ones, stops before the deadline, writes `RESEARCH_STATE.md`.
- `gpu_bench.py`: CUDA check, matmul throughput, checkpoint load check.
- `shim/qualia.py`: no-op/JSONL stand-in for the Qualia SDK so training scripts run in the terminal.
- `audit/audit_checkpoints.py`: state-dict tensor hashing and metadata comparison.
- `INVALIDATED.md`: records metrics that were invalidated and why.

## Measured (from on-disk JSON and the benchmark run)
- GPU: NVIDIA A100-SXM4-80GB, torch 2.11.0+cu128, CUDA 12.8.
- 8192x8192 matmul: 19.1 TFLOPs fp32, 269.9 TFLOPs bf16.
- D1 direct latent Transformer training: 6.7 s/epoch (6.9 min total for D1 and D2).

## Known issues
- D3 4-step noisy checkpoint is byte-identical in weights to the D3 2-step checkpoint. Its metrics are invalidated; see `INVALIDATED.md`.
