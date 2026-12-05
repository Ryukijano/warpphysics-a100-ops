# GH200 resume of the 2026-12-03 reruns: results (2026-12-04)

Single seed (42). Metric: `pos_rmse_mm`, regime subset `all`, copied unrounded from the per-run `eval_*.json` files. test_id has 190 windows and test_ood 240. Nothing here is in `results/` or the README tables yet.

## What ran

- **Platform:** Isambard-AI, NVIDIA GH200 120GB (95 GiB visible), `pytorch_26.09-py3.sif` (torch 2.14.0a0, CUDA 13.4), aarch64 XPBD C kernel, repo `545123a` plus uncommitted working-tree changes.
- **Data:** `cloth_v1` and `cloth_v2` regenerated on Isambard (job 9092032). The originals were never stored, so bit-identity cannot be checked.
- **Latent caches:** rebuilt from the Hugging Face VAEs (job 9092210).
- **1-step checkpoints:** downloaded from `Ryukijano/warpphysics-phase2-checkpoints`; all 40 files match `MANIFEST.json`.
- **Resume runs** (`--init-1step`, flags from HANDOFF.md): jobs 9092252 (d3_512_v2), 9092253 (d3_768_v2), 9092254 (d3_768_v1), 9092255 (d0_192_v1).
- **Same-data 1-step baselines** (`--eval-1step-only`, no training): jobs 9092470, 9092598 (d3_768_v2, rerun with `--mem=230000M` after a host-memory OOM in 9092471), 9092472, 9092473.
- **Outputs:** `/projects/u6xn/warpphysics/runs/<run>_gh200_resume/` and `<run>_gh200_eval1step/`.

## Failures

- **d3_768_v2, 4-step stage (job 9092253):** CUDA out of memory in `finetune_d3_recursive`. The process held 90.87 GiB of the GPU's 95.00 GiB when it tried to allocate 1012.00 MiB more. The original A100 run never reached this stage either.
- **Fix:** the run was repeated with activation checkpointing (`--grad-ckpt`, launcher `GRAD_CKPT=1`) as job 9093042, run `d3_768_v2_rerun_gh200_resume_gc`. Its folder is next to the others. It used `--mem=230000M`, because the first attempt (9092971) was OOM-killed on the host while loading data. The 4-step stage peaked at `peak_vram_mb` 46887.04736328125. `tests/test_grad_ckpt.py` checks that checkpointing gives an identical forward output and gradients equal within 1e-6 relative (CPU, fp32).

## Selection

No recursive stage kept its warm-start weights (`is_warm_start: false` in every `*_rec*_s42.pt`). Stored `best_epoch` values:

| Run | 2-step | 4-step |
|---|---|---|
| d3_512_v2 | 2 | 2 |
| d3_768_v2 (first run, 9092253) | 2 | not run (OOM) |
| d3_768_v2 (`--grad-ckpt`, 9093042) | 2 | 2 |
| d3_768_v1 | 8 | 8 |
| d0_192_v1 | 12 | 11 |

## Corrections after review (2026-12-05)

These points come from a code review of PR #1. None of them changes a `pos_rmse_mm` value above.

- **Cost fields in the GH200 1-step rows.** In the `<run>_gh200_eval1step` evaluation files, `peak_vram_mb` and `gpu_hours` are copied from the 1-step checkpoint's A100 training run. They are not measurements of the GH200 evaluation. In the 2/4-step rows, `gpu_hours` includes the 1-step stage's A100 hours. New runs label both in the rows (`train_cost_source`, `gpu_hours_note`, `init_1step_sha256`); the existing files were left as written.
- **Wrong provenance note.** `resume_1step.json` in the `_eval1step` folders says the checkpoint was "not re-evaluated in this run". That is wrong: those runs exist to re-evaluate it. The note is fixed for new runs.
- **Head count unverified.** The 2026-12-03 checkpoints do not record their attention head count, so it could not be checked on resume. The runs used the head counts in HANDOFF.md's table.

## Reading these tables

- Compare the 2-step and 4-step rows with the **GH200 1-step row**: same hardware, same regenerated test data.
- The A100 row is the original evaluation on the original data. The gap between the two 1-step rows is the provenance gap: same weights, different data and hardware. For example, d3_512_v2 test_id h=1 is 1.0298999547958374 on the A100 and 1.0549709796905518 on GH200.
- These runs are 1-step on the A100 plus 2/4-step on GH200, so they are not single-platform results.

### d3_512_v2_rerun, test_id

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, A100 (Qualia), original data | 1.0298999547958374 | 7.590067386627197 | 51.05317306518555 | 114.3502426147461 |
| 1-step, GH200, regenerated data | 1.0549709796905518 | 7.689927577972412 | 50.92099380493164 | 116.48240661621094 |
| 2-step rec, GH200 | 1.0171284675598145 | 6.896972179412842 | 47.074256896972656 | 118.31783294677734 |
| 4-step rec + noise, GH200 | 1.041798710823059 | 6.9950995445251465 | 44.78331756591797 | 111.90968322753906 |

### d3_512_v2_rerun, test_ood

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, A100 (Qualia), original data | 1.45428466796875 | 10.592828750610352 | 81.03692626953125 | 191.2102508544922 |
| 1-step, GH200, regenerated data | 1.4567404985427856 | 10.42615795135498 | 80.382568359375 | 190.04249572753906 |
| 2-step rec, GH200 | 1.4456007480621338 | 9.781606674194336 | 77.98602294921875 | 190.79537963867188 |
| 4-step rec + noise, GH200 | 1.4789339303970337 | 10.086437225341797 | 74.61719512939453 | 173.78587341308594 |

### d3_768_v2_rerun, test_id

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, A100 (Qualia), original data | 1.0687588453292847 | 8.41879653930664 | 62.77501678466797 | 145.25848388671875 |
| 1-step, GH200, regenerated data | 1.1017999649047852 | 8.567718505859375 | 62.70792007446289 | 147.4713134765625 |
| 2-step rec, GH200 | 1.0538214445114136 | 7.507569313049316 | 53.40955352783203 | 133.45106506347656 |
| 4-step rec + noise, GH200 | not run | not run | not run | not run |

### d3_768_v2_rerun, test_ood

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, A100 (Qualia), original data | 1.4994299411773682 | 11.247282981872559 | 86.3591079711914 | 213.8207550048828 |
| 1-step, GH200, regenerated data | 1.4910814762115479 | 11.050207138061523 | 85.78673553466797 | 213.38243103027344 |
| 2-step rec, GH200 | 1.467919111251831 | 10.24524974822998 | 81.91248321533203 | 226.46603393554688 |
| 4-step rec + noise, GH200 | not run | not run | not run | not run |

### d3_768_v1_rerun, test_id

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, A100 (Qualia), original data | 1.1251896619796753 | 9.132916450500488 | 77.36410522460938 | 198.54852294921875 |
| 1-step, GH200, regenerated data | 1.1512361764907837 | 9.191521644592285 | 77.49842071533203 | 196.4284210205078 |
| 2-step rec, GH200 | 1.1206636428833008 | 8.332901954650879 | 56.22859191894531 | 131.3391876220703 |
| 4-step rec + noise, GH200 | 1.141393780708313 | 8.133204460144043 | 50.35649108886719 | 123.41902923583984 |

### d3_768_v1_rerun, test_ood

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, A100 (Qualia), original data | 1.5833181142807007 | 11.769824981689453 | 93.53263092041016 | 224.53060913085938 |
| 1-step, GH200, regenerated data | 1.56587553024292 | 11.606056213378906 | 93.08089447021484 | 220.63816833496094 |
| 2-step rec, GH200 | 1.5699071884155273 | 11.358774185180664 | 83.80733489990234 | 193.38259887695312 |
| 4-step rec + noise, GH200 | 1.5886701345443726 | 11.346392631530762 | 79.88544464111328 | 183.5919647216797 |

### d0_192_v1_rerun, test_id

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, A100 (Qualia), original data | 0.8317269086837769 | 6.957574844360352 | 53.49440002441406 | 135.53480529785156 |
| 1-step, GH200, regenerated data | 0.8513805866241455 | 7.0174360275268555 | 52.910221099853516 | 137.32838439941406 |
| 2-step rec, GH200 | 0.8247312307357788 | 6.1960601806640625 | 42.96913528442383 | 95.87667846679688 |
| 4-step rec + noise, GH200 | 0.8393155932426453 | 6.042410373687744 | 38.53983688354492 | 84.89873504638672 |

### d0_192_v1_rerun, test_ood

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, A100 (Qualia), original data | 1.1514503955841064 | 9.630016326904297 | 88.93167114257812 | 228.44937133789062 |
| 1-step, GH200, regenerated data | 1.144403100013733 | 9.481822967529297 | 88.5404281616211 | 225.65809631347656 |
| 2-step rec, GH200 | 1.1243664026260376 | 9.388729095458984 | 90.1416015625 | 230.60447692871094 |
| 4-step rec + noise, GH200 | 1.1528565883636475 | 9.329071044921875 | 82.04354095458984 | 201.12867736816406 |

## d3_768_v2 with activation checkpointing (job 9093042)

### Run-to-run spread

The 2-step stage was trained twice from the same 1-step checkpoint with the same flags and data: once without checkpointing (9092253) and once with it (9093042). Both runs logged an identical epoch-0 validation line, yet their test errors differ:

| split | horizon | 9092253 | 9093042 (`--grad-ckpt`) |
|---|---|---|---|
| test_id | h=1 | 1.0538214445114136 | 1.0536390542984009 |
| test_id | h=4 | 7.507569313049316 | 7.523409843444824 |
| test_id | h=16 | 53.40955352783203 | 54.101680755615234 |
| test_id | h=32 | 133.45106506347656 | 140.66537475585938 |
| test_ood | h=1 | 1.467919111251831 | 1.4706590175628662 |
| test_ood | h=4 | 10.24524974822998 | 10.320924758911133 |
| test_ood | h=16 | 81.91248321533203 | 83.94200134277344 |
| test_ood | h=32 | 226.46603393554688 | 232.28929138183594 |

GPU training here is not bit-deterministic (bf16 autocast, non-deterministic CUDA kernels), and checkpointing can change kernel scheduling. These runs cannot separate those causes, and two runs are too few to estimate spread. On this evidence, though, single-run differences of this size (several percent at h=32) are not meaningful. That covers several of the 1-step-to-2-step changes in the tables below.

### Same-data table, test_id (1-step rows as above)

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, GH200, regenerated data | 1.1017999649047852 | 8.567718505859375 | 62.70792007446289 | 147.4713134765625 |
| 2-step rec, GH200, `--grad-ckpt` | 1.0536390542984009 | 7.523409843444824 | 54.101680755615234 | 140.66537475585938 |
| 4-step rec + noise, GH200, `--grad-ckpt` | 1.0783627033233643 | 7.3980278968811035 | 44.76191711425781 | 102.91881561279297 |

### Same-data table, test_ood

| stage | h=1 | h=4 | h=16 | h=32 |
|---|---|---|---|---|
| 1-step, GH200, regenerated data | 1.4910814762115479 | 11.050207138061523 | 85.78673553466797 | 213.38243103027344 |
| 2-step rec, GH200, `--grad-ckpt` | 1.4706590175628662 | 10.320924758911133 | 83.94200134277344 | 232.28929138183594 |
| 4-step rec + noise, GH200, `--grad-ckpt` | 1.5027482509613037 | 10.263809204101562 | 74.36563110351562 | 171.84422302246094 |
