# TanitRoadExtraction (**TanitString**)

**String-Theoretic, Multi-Hypothesis Road Geometry, Topology & Optimal Trajectory Extraction from TanitMapping BEV Maps and Ego Motion.**

[![Inference](https://img.shields.io/badge/Inference-TanitMap%20blend__v2%20%2B%20Ego%20Motion%20ONLY-00e5ff.svg)](#)
[![Paper](https://img.shields.io/badge/Paper-PDF%20(10%20pages)-ff4d5a.svg)](paper/main.pdf)
[![Explorer](https://img.shields.io/badge/Interactive-HTML5%20Studio-68f09c.svg)](evidence/tanitroad_explorer.html)

---

## Visual Highlights

| Multi-Paradigm Comparison: Closed $S^1$ Roundabout | Unmarked + 45%-Occluded Imagination Rescue |
|---|---|
| ![Roundabout Comparison](evidence/renders/compare_roundabout.png) | ![Unmarked Occluded Comparison](evidence/renders/compare_unmarked_occluded.png) |

| Deep STRF Diagnostic & 5-Mode Trajectory Suite (Comfort · Heilmeier Racing · Pacejka Counter-Steer Drift) |
|---|
| ![STRF Drift Hairpin Diagnostic Board](evidence/renders/strf_board_drift_hairpin.png) |

---

## Overview

**TanitString** builds directly on top of the top-ranked rig-agnostic **[TanitMapping](https://github.com/sayoood/TanitMapping)** model (**`Sayood/tanitmapping-blend-v2`**, wide+tele combined map, mIoU `0.297`, ECE `0.016`). At inference, **TanitString consumes strictly the calibrated 8-class BEV semantic maps from `blend_v2` and planar $\mathrm{SE}(2)$ ego motion** — **zero camera pixels required** — and extracts complete, smooth, certified road intelligence:

- **Smooth $C^2/G^2$ Road Geometry Hypotheses & Confidence Levels**: Clamped open cubic B-splines and periodic closed $S^1$ roundabout rings with analytic curvature $\kappa(s)$, arc length, and validation-calibrated confidence scores.
- **Road Topology Linked to Geometries**: Directed lane-to-lane navigation links (successors, splits, merges, turning connectors, roundabout entry/circulation/exit, lateral lane changes) with explicit geometric & semantic compatibility scores.
- **Unmarked & Occluded Lane Imagination**: Recovers full multi-lane centerlines even when 100% of lane paint is absent or 45% of the road is occluded by vehicle shadows, explicitly tagging *observed* vs. *augmented/imagined* geometry.
- **Road Boundaries, Crosswalks, Arrows & Driving Directions**: Left/right D-brane road edges, crosswalks, observed & topologically augmented road arrows, and dense $U(1)/\mathbb{Z}_2$ driving-direction gauge fields.
- **Environment & 2D TQFT Cobordism Classification**: Roundabouts ($S^1$, certified $\beta_1 \ge 1$), 4-way / T / Y / multi-way intersections, highway split-pants ($\Upsilon_{1\to 2}$) and merge-pants ($\Upsilon_{2\to 1}$), unmarked corridors, and crosswalk zones.
- **String-Theoretic Road Field (STRF) Invariants**: Generalized Polyakov–Willmore–Clothoid string action, singular homology Betti numbers $(\beta_0, \beta_1)$, Euler characteristic $\chi = V - E$, Artin braid crossing index $B_N$, Chan–Paton D-brane lane quantization, and Gibbs String Path-Integral multi-hypothesis posterior ($K=3$).
- **5-Mode Physically Verified Trajectory Hypotheses**:
  1. **Max Comfort** (ISO 2631 minimum-jerk / minimum-snap)
  2. **Ideal Racing Line** (Heilmeier et al. 2020 iterative-QP minimum curvature + forward-backward GGV friction circle)
  3. **Best-for-Drift** (Hindiyeh–Gerdes nonlinear dynamic bicycle + Pacejka Magic Formula counter-steer equilibria $\delta \cdot r < 0$, slip angle $|\beta| \in [14^\circ, 36^\circ]$, swept-chassis clearance & Jacobian saddle verification)
  4. **Max Safety / Defensive** (medial-axis maximum D-brane wall clearance)
  5. **Eco / Minimum Energy** (aero + rolling + inertial propulsion energy minimization)

---

## Three Paradigms Built & Benchmarked Head-to-Head

| System | Paradigm | Core Mechanism |
|---|---|---|
| **System A: `TanitAlgo-STRF`** | Pure Mathematical / Algorithmic (zero weights) | Riemannian map metric, topological hole $S^1$ detection, Chan–Paton D-brane lane quantization, Polyakov–Willmore B-spline relaxation, cobordism graph, Gibbs multi-hypothesis ranking |
| **System B: `TanitAI-StringFormer`** | Frontier End-to-End Neural (`10.08M` params) | 16-ch BEV+Ego ConvNeXt-FPN + Global Masked-Imagination Transformer Bottleneck + Deformable `grid_sample` 40 B-spline & 12 arrow queries + TopoLogic geometric-semantic GNN + 6 dense String-Field heads + self-supervised real-clip ego-future adaptation |
| **System C: `TanitHybrid-STRF`** | **Unified Synergistic (Dominant)** | Precision-weighted variational worldsheet fusion + Hungarian Chamfer string consensus + dense-ridge recovery + Polyakov relaxation + non-destructive Log-Odds factor-graph topological MAP + Gibbs ensemble |

---

## Measured Benchmark Results (Headless Google Colab GPU)

All numbers below are exact measured outputs logged in [`evidence/benchmark_results.json`](evidence/benchmark_results.json) and auto-injected into [`paper/generated_results.tex`](paper/generated_results.tex).

### 1. Main Paradigm Comparison (Unseen City, Unmarked+Occluded, Complex Topology)

| Benchmark Suite | Method | $\mathrm{OLS}_{\mathrm{Tanit}}\uparrow$ | $\mathrm{DET}_l\uparrow$ | $\mathrm{TOP}_{ll}\uparrow$ | Chamfer (m)$\downarrow$ | DirAcc$\uparrow$ | EnvF1$\uparrow$ | $\beta_1$ Acc$\uparrow$ | ECE$\downarrow$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unseen Cross-City**<br>(Pittsburgh Hazelwood, $N=90$) | Naive Skeleton Baseline | 0.339 | 0.165 | 0.044 | 2.34 | 0.421 | 0.463 | 0.567 | 0.666 |
| | System A: `TanitAlgo-STRF` | 0.334 | 0.161 | 0.043 | 2.12 | 0.469 | 0.450 | 0.522 | 0.151 |
| | System B: `TanitAI-StringFormer` | 0.440 | 0.161 | 0.110 | 2.04 | **0.639** | **0.795** | **0.733** | 0.060 |
| | **System C: `TanitHybrid-STRF`** | **0.464** | **0.169** | **0.112** | **2.01** | 0.638 | 0.783 | 0.722 | **0.051** |
| **Unmarked + 45% Occluded**<br>($N=80$, 100% paint erased) | Naive Skeleton Baseline | 0.302 | 0.090 | 0.107 | 2.91 | 0.300 | 0.486 | 0.688 | 0.734 |
| | System A: `TanitAlgo-STRF` | 0.322 | 0.149 | 0.115 | 2.45 | 0.444 | 0.476 | 0.700 | **0.106** |
| | System B: `TanitAI-StringFormer` | 0.546 | **0.325** | 0.346 | 1.85 | 0.692 | **0.781** | **0.812** | 0.242 |
| | **System C: `TanitHybrid-STRF`** | **0.556** | 0.294 | **0.368** | **1.83** | **0.706** | 0.764 | **0.812** | 0.169 |
| **Complex Topology**<br>($N=92$, $S^1$ / Splits / Junctions) | Naive Skeleton Baseline | 0.403 | 0.359 | 0.199 | 2.10 | 0.509 | 0.472 | 0.761 | 0.558 |
| | System A: `TanitAlgo-STRF` | 0.412 | 0.384 | 0.244 | 2.19 | 0.445 | 0.414 | 0.739 | **0.321** |
| | System B: `TanitAI-StringFormer` | 0.735 | **0.572** | **0.608** | **1.56** | **0.750** | **0.987** | **0.826** | 0.534 |
| | **System C: `TanitHybrid-STRF`** | **0.742** | 0.523 | 0.605 | 1.58 | 0.633 | 0.985 | **0.826** | 0.406 |

### 2. Strictly Held-Out REAL TanitMapping Clips ($N=10$ Unseen Clips, Self-Supervised Future 6 s Ego Alignment)

| Method | Future-Ego Lat. Err (m)$\downarrow$ | Hit@1.5 m$\uparrow$ | Hit@2.5 m$\uparrow$ | Willmore Roughness$\downarrow$ | Temporal Chamfer (m)$\downarrow$ |
|---|---:|---:|---:|---:|---:|
| System A: `TanitAlgo-STRF` | 1.59 | 71.8% | 87.9% | 0.390 | **1.40** |
| System B: `TanitAI-StringFormer` | 1.39 | 81.5% | 86.2% | 0.385 | 2.01 |
| **System C: `TanitHybrid-STRF`** | **1.24** | **84.8%** | **88.1%** | **0.165** | 1.71 |

### 3. Controlled Component Ablations (`TanitAI-StringFormer`)

| Variant | Pitt $\mathrm{OLS}\uparrow$ | Unm $\mathrm{OLS}\uparrow$ | Cplx $\mathrm{OLS}\uparrow$ | Pitt $\mathrm{DET}_l\uparrow$ | Cplx $\mathrm{TOP}_{ll}\uparrow$ | Pitt Willmore$\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|
| **Full `TanitAI-StringFormer`** | **0.419** | **0.436** | **0.593** | **0.155** | **0.314** | **0.194** |
| w/o Imagination Bottleneck | 0.409 | 0.398 | 0.382 | 0.122 | 0.216 | 0.126 |
| w/o TopoLogic Geom (TopoMLP) | 0.404 | 0.418 | 0.542 | 0.117 | 0.229 | 0.172 |
| w/o Polyakov–Willmore Loss | 0.415 | 0.423 | 0.508 | 0.117 | 0.138 | 0.663 |
| w/o Dense String-Field Aux | 0.417 | 0.427 | 0.548 | 0.117 | 0.204 | 0.188 |

### 4. 5-Mode Physical Trajectory Verification (`TanitHybrid-STRF`, Complex Suite)

| Physical Metric | Measured Value |
|---|---:|
| Mean D-Brane Boundary Feasibility (all 5 modes) | **1.000 (100.0%)** |
| ISO 2631 Comfort RMS Jerk | `2.05 m/s³` |
| Ideal Racing Traversal Time Gain vs. Comfort | **+52.0%** |
| Pacejka Drift Peak Sideslip Angle $|\beta|_{\max}$ | **19.8°** |
| Drift Counter-Steer Verification ($\delta \cdot r < 0$) | **0.996 (99.6%)** |

---

## Artifacts, Videos & Journal Paper

- **Journal Paper (10-page PDF & LaTeX source)**: [`paper/main.pdf`](paper/main.pdf) · [`paper/main.tex`](paper/main.tex)
- **Interactive Multi-Version HTML5 Studio**: [`evidence/tanitroad_explorer.html`](evidence/tanitroad_explorer.html) (toggle paradigms, layers, STRF diagnostics & trajectory modes offline in any browser)
- **Narrated 1080p Motion-Graphics Explainer Video**: [`evidence/media/tanitroad_explainer.mp4`](evidence/media/tanitroad_explainer.mp4)
- **Multi-Situation Paradigm Comparison Video**: [`evidence/media/tanitroad_scenarios_showcase.mp4`](evidence/media/tanitroad_scenarios_showcase.mp4)
- **Simultaneous 5-Mode Trajectory Dynamics Cinema Video**: [`evidence/media/tanitroad_trajectories_cinema.mp4`](evidence/media/tanitroad_trajectories_cinema.mp4)
- **Real TanitMapping Deployment Rollout Video**: [`evidence/media/tanitroad_real_tanit_rollout.mp4`](evidence/media/tanitroad_real_tanit_rollout.mp4)
- **Measured Benchmarks & Audit Reports**: [`evidence/benchmark_results.json`](evidence/benchmark_results.json) · [`evidence/training_summary.json`](evidence/training_summary.json) · [`evidence/vlm_audit_report.json`](evidence/vlm_audit_report.json)

---

## Repository Structure

```text
tanitroad/
  schema.py                 # Unified typed output contract across Algo, AI & Hybrid
  tanit_bridge/             # TanitMapping blend_v2 grid, ego-stabilized buffer, empirical degradation channel
  math_strf/                # Cubic B-splines, Polyakov-Willmore action, 2D TQFT cobordism/Betti/Braid, U(1) gauge & Chan-Paton
  algo/                     # System A: TanitAlgo-STRF
  ai/                       # System B: TanitAI-StringFormer + Hungarian/Polyakov/TopoLogic/SSDA losses
  hybrid/                   # System C: TanitHybrid-STRF variational & factor-graph fusion
  trajectories/             # Frenet tube + Comfort, Racing (Heilmeier IQP), Drift (Pacejka), Safety, Eco
  data/                     # 4-city NAVSIM/nuPlan Arrow parser, procedural stress suite, real TanitMapping clip loader
  eval/                     # OpenLane-V2 DET_l / TOP_ll / OLS_Tanit + Imagination + Real-Clip + Trajectory physics metrics
  viz/                      # Cinema HUD multi-panel renderer & standalone interactive HTML5 studio
scripts/colab/              # End-to-end headless Google Colab GPU pipeline (dataset, training, eval, videos, explainer, paper)
paper/                      # Publication-grade LaTeX journal paper, TikZ architecture diagram, exact generated macros & PDF
evidence/                   # Measured Colab benchmark JSONs, renders, interactive HTML5 explorer & MP4 videos
tests/                      # Mathematical, topological & vehicle-dynamics property tests (6/6 passing)
```

---

## Reproducing End-to-End on Google Colab GPU

```bash
# 1. Run mathematical, topological & vehicle-dynamics property tests
pytest -q tests/test_strf_properties.py

# 2. Build 3-domain training & test suites (4-city nuPlan Arrow + procedural stress + real TanitMapping clips)
python scripts/colab/build_dataset.py

# 3. Train flagship TanitAI-StringFormer (10.08M) + 4 controlled ablations
python scripts/colab/train_all.py --only all

# 4. Run full benchmark evaluation + Platt validation calibration + real-clip transfer
python scripts/colab/eval_all.py

# 5. Render comparison boards, HTML5 explorer, 3 scenario/rollout videos, and 1080p narrated explainer
python scripts/colab/render_videos.py
python scripts/colab/render_explainer.py

# 6. Generate exact LaTeX result macros, vector figures, and compile paper/main.pdf
python scripts/colab/build_paper_figs.py
python scripts/colab/compile_paper.py
```
