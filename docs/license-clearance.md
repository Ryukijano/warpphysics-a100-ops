# WarpPhysics Dependency License Clearance and Verified Prior-Art Notes

*Compiled during the initial verification pass before task `T-46ee210f5859` was cancelled in favor of the execution-first specification (`sources/warpphysics_execution_spec.md`). Kept compact as a release-compliance and experimental-design reference for downstream tasks.*

## 1. Open-Source Software & Simulation Library License Clearance

All software licenses below were verified directly from each upstream repository's license file via GitHub.

| Library / Project | Verified Repository & File | Exact License | Clearance for Permissive Open-Source Release |
| --- | --- | --- | --- |
| **Newton Physics** | `newton-physics/newton` (`LICENSE.md`, commit `a5c6718f`) | **Apache License 2.0** | **Cleared** for data generation, solver baselines, and Apache-2.0/MIT release (retain copyright/NOTICE). |
| **NVIDIA Warp** | `NVIDIA/warp` (`LICENSE.md`, commit `5584d5ba`) | **Apache License 2.0** | **Cleared** for GPU simulation kernels and training/eval pipelines. |
| **PyTorch** | `pytorch/pytorch` (`LICENSE`, commit `bbe70c59`) | **BSD 3-Clause** | **Cleared** for model training, inference, and weight redistribution. |
| **MuJoCo** | `google-deepmind/mujoco` (`LICENSE`, commit `6c95a0ea`) | **Apache License 2.0** | **Cleared** (optional reference simulator). |
| **Genesis** | `Genesis-Embodied-AI/Genesis` (`LICENSE`, commit `529310ce`) | **Apache License 2.0** | **Cleared** (verify optional bundled third-party plugins before redistribution if used). |
| **Taichi** | `taichi-dev/taichi` (`LICENSE`, commit `ba0e81dc`) | **Apache License 2.0** | **Cleared** (optional GPU kernel backend). |
| **Blender** | `blender/blender` (`COPYING`, `doc/license/GPL-license.txt`, commit `a540d371`) | **GNU GPL v2.0-or-later** (source); distributed binaries **GPL v3.0-or-later** | **Conditional clearance — external CLI only.** Per GPL Section 0 and Blender Foundation guidance, rendered frames, videos, and exported meshes are not covered by GPL. Never link or bundle `bpy` inside a permissively licensed Python package; any published script invoking `import bpy` must be isolated and licensed under GPL-compatible terms. |

### Reference Research Repositories Verified
- `google-deepmind/deepmind-research` (MeshGraphNets / GNS): **Apache License 2.0** (`LICENSE`).
- `Dolorousrtur/HOOD` and `Dolorousrtur/ContourCraft`: **MIT License** (`LICENSE`; note underlying SMPL/AMASS/BEDLAM datasets carry separate academic/non-commercial terms).
- `JarrentWu1031/AnimateAnyMesh` & `JarrentWu/DyMesh_32f`: **Apache License 2.0** (AMASS sequences filtered out for licensing compliance).
- `thuml/Transolver`, `neuraloperator/neuraloperator` (GINO), `L-I-M-I-T/LatentNeuralOperator`, `tum-pbs/Solver-in-the-Loop`, `cpfpengfei/PCFM`: **MIT License** (`amazon-science/ECI-sampling`: **Apache License 2.0**; `Centrum-IntelliPhysics/ANCHOR`: **CC0 1.0**).
- `anuragranj/coma`: **MIT License** with MPI attribution notice (linked data under separate terms).
- `hbertiche/NeuralClothSim`, `hbertiche/PBNS`, `isantesteban/snug`, `gbouritsas/Neural3DMM`, `ml-jku/UPT`, `scailab/HyPER`: no root `LICENSE` file detected on GitHub; do not copy code into releasable WarpPhysics artifacts.

## 2. Hugging Face Dataset Audit & Origin Lab Exclusion

1. **Origin Lab Game Recordings — Strictly Excluded (`PROHIBITED` for Release):**
   - Verified directly from `hf://datasets/originlab/game-recordings-v4/README.md`: gated (`license: other`, `originlab-game-recordings`), with Data Sample Evaluation Terms explicitly stating: *"Models trained on samples are evaluation artifacts and may not be deployed, released, or used commercially. No redistribution of the data in any form, no publication without written consent from Origin Lab, and deletion within 30 days of download — including evaluation weights, or ceasing all use of them."*
   - `originlab/game-recordings-v5` returned `HF_FS_ACCESS_DENIED` (gated). Technically, Origin Lab streams are 1080p RGB-D/normals/camera-pose gameplay videos, lacking Lagrangian mesh vertices, velocities, rest topologies, material compliance, and XPBD/VBD constraint residuals. Zero Origin Lab data enters WarpPhysics.
2. **Public Hugging Face Hub Cloth / Deformable / Physics Datasets Audited:**
   - `chibifire/datasource-garmentcodedata-v2-parquet` (`CC-BY-4.0`, 1.1M rows): static sewing patterns and static draped garment meshes, not dynamic temporal trajectories.
   - `JarrentWu/DyMesh_32f` / `DyMesh_16f` (`Apache-2.0`, `arXiv:2506.09982`): text-annotated animated 3D meshes, lacking physical forces, material parameters, collider states, and solver diagnostics.
   - `jhagnberger/meshgraphnets` (`MIT`, `arXiv:2010.03409`): preprocessed airfoil and cylinder CFD subsets only (no cloth).
   - `clothdojo/fold` (`CC-BY-NC-SA-4.0`): non-commercial license and RGB robotics video observations only.
   - `deformable-bench/*` (`Apache-2.0`): LeRobot bimanual manipulation RGB video episodes, not ground-truth mesh physical states.
   - `PolymathicAI/the_well` (`BSD-3-Clause` code / `CC-BY-4.0` subsets such as `polymathic-ai/*`): Eulerian grid PDE simulations rather than Lagrangian cloth meshes.
   - **Conclusion:** No permissively licensed Hugging Face dataset provides trajectory-disjoint cloth vertex positions, velocities, rest topology, known collider SDF trajectories, external wind/gravity fields, and solver constraint residuals. Generating procedural cloth trajectories with Apache-2.0 Newton Physics / XPBD is both legally cleanest and scientifically necessary.

## 3. Verified Prior-Art Notes Supplementing Execution-First Spec (`H1`–`H4`)

These verified primary-source details complement Section 1 of `sources/warpphysics_execution_spec.md` and inform evaluation design for `E4`, `E6`, and `E7`:

- **WorldParticle (`arXiv:2605.15305v4`, Wang et al., May 2026):** Uses an explicit external-force trapezoidal predictor followed by a 156.73M-parameter super-token Transformer corrector on full Lagrangian particle states (~24.05 fps / 41.6 ms/step on one A100 for cloth, 0.923 TFLOPs/step; trained per material family on GIPC cloth, MPM, DFSPH, VBD, OpenMM). Overlap with H1: prediction-correction over known external forces already exists in full particle space. Narrow distinction for WarpPhysics: testing compact spatial VAE latent residual correction (`[16, 8, 8]`, <10M params) over both velocity+gravity and coarse solver predictors, with explicit contact vs non-contact breakdown.
- **GPWM (`arXiv:2611.08338v1`, Ren et al., Nov 2026):** Object-aware 4-level multi-resolution Transformer combining flow matching and diffusion forcing on 25.5M simulated 3D particle frames (`ParticleWorlds`, up to 12,000 particles). Crucially, GPWM applies no explicit physics-based constraint losses or inference-time contact projection ("predictions can be physically implausible").
- **Physics-Constrained Flow Matching — PCFM (`arXiv:2506.04171v2`, Utkarsh et al., Nov 2025) & ECI (`arXiv:2412.01786`, Cheng et al., ICLR 2025):** Enforce hard PDE constraints at sampling time via extrapolate-project-interpolate (PCFM adds Gauss-Newton tangent projection for nonlinear equality constraints; inequality/contact constraints remain open). Complements WarpPhysics `E6`–`E7` testing lightweight pointwise SDF/BC projection after flow-matching vs deterministic rollouts.
- **Self-Supervised Latent Space Dynamics (`arXiv:2507.07440v1`, Yue Li et al., PACMCGIT 2025):** PCA-initialized MLP ResNet autoencoder + latent integrator achieving 0.272 ms/frame on cloth on workstation CPU, but restricted to single fixed geometry, fixed 30 FPS, no online material conditioning, and no contact handling.
- **Adaptive Solver Fallback & Gating Economics (Critical for `E7` / `H4`):**
  - **Hybrid Neural World Models (`arXiv:2605.28317v1`, Lakshmanan & Chopra, May 2026):** Uses step-doubling disagreement $\|f_\theta(s,T) - f_\theta(f_\theta(s,T/2), T/2)\|_2$ to gate Mode 2 fallback to a reference solver (mean AUROC 0.76 across 54 cells; fails under far-OOD collisions at AUROC 0.44).
  - **ANCHOR (`arXiv:2512.19643v2`, Roy et al., Jun 2026):** Triggers fixed blocks of classical solver steps when an EMA of normalized PDE residual exceeds an adaptive threshold (30–75% runtime savings on 2D/3D PDEs; no speedup on cheap 1D Burgers).
  - **HyPER (`arXiv:2503.10048`, Srikishan et al., Mar 2025):** RL decision policy switching between neural surrogate and simulator (47–78% rollout error reduction).
  - **Negative Result on Solver Gating Economics (`arXiv:2608.23075`, Thümmler & Kuroda, Aug 2026):** Demonstrates three structural failure modes that `E7` must directly measure and guard against: (1) Amdahl's law limits end-to-end speedup when target blocks are small; (2) offline single-step accuracy fails to predict closed-loop survival (within-family Spearman $\rho = -0.04$), and surviving gated runs can accumulate directional bias (-19.9% over 6,000 steps); (3) OOD shift triggers 96.8–99.7% fallback deferral, making total gated runtime 0.94–0.96× (a net slowdown) once gating overhead is included.
