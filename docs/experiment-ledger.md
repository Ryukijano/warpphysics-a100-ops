# WarpPhysics Experiment Ledger

**Project:** WarpPhysics — Geometry Frame Generation through Generative Latent Dynamics
**Specification:** Execution-first specification (`sources/warpphysics_execution_spec.md`)
**Guiding Principle:** *Learn how the world moves. Let artists decide how it looks.*

## Canonical Knowledge Tables (`configs/tables.json`)

| Campaign | Table ID | Description |
| --- | --- | --- |
| Representations (E1, E5) | `C-05439bbd0b23` | E1 and E5 cloth representation reconstruction and latent diagnostics |
| Dynamics (E2–E5 / H1) | `C-41521a42571b` | E2-E5 causal extrapolation, direct vs H1 residual dynamics |
| Generative Flow (E6 / H3) | `C-b8928a964563` | E6 H3 conditional flow matching under full and partial observability |
| Adaptive Correction (E7 / H4) | `C-2e99b4b75e2b` | E7 H4 contact correction, adaptive risk fallback, and solver Pareto |

## Research Hypotheses (Execution-First Spec)

- **H1 (Priority 1):** Predicting residual deformation over an inexpensive numerical predictor (`z_pred = z_base + r_pred`) improves short-horizon prediction accuracy or efficiency compared with predicting complete future physical states.
- **H2 (Priority 2):** A prediction-aware spatial VAE (`L_pred = MSE(g(mu_t, controls), stopgrad(mu_next))`) preserves dynamically useful information more effectively than a reconstruction-only VAE at matched `[16, 8, 8]` latent dimensionality.
- **H3:** Under partially observed physical parameters (withheld stiffness/friction or unobserved wind disturbances), conditional flow matching produces better-calibrated future distributions (energy score, 90% coverage, sharpness) than deterministic prediction.
- **H4:** Physical residual and contact-aware risk estimates improve the accuracy–compute trade-off when deciding whether to invoke numerical correction, evaluated via risk–coverage and error–compute Pareto curves.

## Sequential Decision Gates

| Gate | Requirement | Status | Decision / Notes |
| --- | --- | --- | --- |
| Gate 1 (E0) | Validated simulation (Newton Physics / XPBD convergence test), passing unit tests, trajectory-disjoint 32x32 dataset (contact vs non-contact + OOD) | In Progress | `T-ed19a4a20218` (Physics Simulation, CPU). Broad lit review (`T-46ee210f5859`) cancelled per execution-first spec. |
| Gate 2 (E1) | PCA/POD vs Deterministic AE vs Spatial Gaussian VAE (`[6,32,32] -> [16,8,8]`) | Planned | `T-9f86a6c6fa67` -> Representation Learning (L4 GPU) |
| Gate 3 (E2–E4 / H1) | Numerical baselines (E2), Direct latent Transformer (E3), Numerical predictor + latent residual (E4) | Planned | `T-0c52f1b85390`, `T-2d8c16931d0a` -> Latent Dynamics (L4 GPU) |
| Gate 4 (E5 / H2) | Prediction-aware spatial VAE (temporal weights 0.1 & 1.0) paired with strongest E4 dynamics model | Planned | `T-d643084964be` -> Representation Learning (L4 GPU) |
| Gate 5 (E6 / H3) | Conditional flow matching (1/2/4/8 Euler NFE) under genuine partial observability | Planned | `T-72bceee52248` -> Generative Dynamics (L4 GPU) |
| Gate 6 (E7 / H4) | Contact correction + adaptive risk fallback (fixed, contact, residual, uncertainty, oracle) & synchronized timing | Planned | `T-6edfc1ea8e29` -> Solver Scheduling (L4 GPU) |
| Release | Synchronized comparison MP4s, scientific plots, interactive Three.js 3D viewer, Blender export, full report & repo docs | Planned | `T-6f1c9e1dddcb`, `T-0c4b1d225167` |

## Experiment Log

*(Updated after each gate completion with verified measurements, checkpoints, negative results, failures, and compute accounting.)*
