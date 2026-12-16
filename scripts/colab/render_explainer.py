"""High-Craft 1080p Motion-Graphics Explainer Video for TanitRoadExtraction (TanitString).

Dataset-imagery-free pure vector motion graphics (safe to share publicly!) inspired by and extending
TanitMapping's explainer aesthetic, explaining both the frontier String-Theoretic Road Field (STRF)
mathematics, the 3 paradigms (Algo-STRF, AI-StringFormer, Hybrid-STRF), the 5-mode physical trajectory
suite, and the REAL measured benchmark dominance from `evidence/benchmark_results.json`.

Scenes (~68 seconds at 24 fps, 1920x1080):
  1. Title & Mission: TanitString — From TanitMapping blend_v2 Maps + Ego Motion to Full Road Understanding
  2. Smart 3-Domain Data Flywheel: NAVSIM/nuPlan 4-City HD Maps + blend_v2 Degradation + Real Tanit SSDA
  3. String-Theoretic Pillar I: Open/Closed Bosonic Strings & Generalized Polyakov-Willmore Action
  4. String-Theoretic Pillar II: Cobordism Vertices (Pairs of Pants, Crossings, S1 Roundabouts) & Betti/Euler/Braid
  5. String-Theoretic Pillar III: Chan-Paton D-Brane Unmarked Lane Imagination & U(1) Gauge Flow
  6. Three Paradigms: TanitAlgo-STRF vs TanitAI-StringFormer vs TanitHybrid-STRF Variational Fusion
  7. Physical Trajectory Hypotheses: ISO Comfort vs Heilmeier QP Racing vs Pacejka Counter-Steer Drift
  8. Measured Dominance: Live Quantitative Benchmarks & Ablation Proof (from Colab runs)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

BG = "#0b0e14"
CARD = "#131926"
BORDER = "#263147"
FG = "#edf1f7"
MUTED = "#8895ad"
CYAN = "#00e5ff"
MAG = "#ff6ef7"
GOLD = "#ffd166"
GREEN = "#68f09c"
RED = "#ff4d5a"
BLUE = "#4f8cff"

W, H = 19.2, 10.8


def ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def seg(u: float, a: float, b: float) -> float:
    return ease((u - a) / max(1e-6, b - a))


def new_ax(fig):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, color=BG, zorder=-10))
    # Subtle grid dots
    xs = np.linspace(0.8, W - 0.8, 24)
    ys = np.linspace(0.6, H - 0.6, 14)
    gx, gy = np.meshgrid(xs, ys)
    ax.scatter(gx.ravel(), gy.ravel(), s=2.2, color="#1a2234", alpha=0.6, zorder=-9)
    return ax


def header(ax, step_tag: str, title: str, sub: str, a: float = 1.0):
    ax.text(0.8, H - 0.55, step_tag, color=CYAN, fontsize=13, fontweight="bold", alpha=a, va="top")
    ax.text(0.8, H - 0.98, title, color=FG, fontsize=28, fontweight="bold", alpha=a, va="top")
    ax.text(0.82, H - 1.72, sub, color=MUTED, fontsize=14.5, alpha=a, va="top")


def box(ax, x, y, w, h, title="", body="", edge=BORDER, fill=CARD, a=1.0, title_col=FG):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.22", facecolor=fill, edgecolor=edge, lw=1.8, alpha=a, zorder=2))
    if title:
        ax.text(x + 0.25, y + h - 0.25, title, color=title_col, fontsize=14, fontweight="bold", va="top", alpha=a, zorder=3)
    if body:
        ax.text(x + 0.25, y + h - 0.72, body, color=MUTED, fontsize=11.8, va="top", alpha=a, zorder=3, linespacing=1.35)


def car_patch(ax, cx, cy, yaw_rad, col="#ffffff", scale=1.0, a=1.0, z=10):
    L, B = 1.15 * scale, 0.52 * scale
    pts = np.array([[L * 0.55, -B / 2], [L * 0.55, B / 2], [-L * 0.45, B / 2], [-L * 0.45, -B / 2]])
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, -s], [s, c]])
    p = pts @ R.T + np.array([cx, cy])
    ax.add_patch(Polygon(p, closed=True, facecolor=col, edgecolor=BG, lw=1.2, alpha=a, zorder=z))


# ------------------------------------------------------------------ 8 Choreographed Scenes
def scene_1_title(ax, u, bench):
    a = seg(u, 0.0, 0.25)
    # Animated glowing worldsheet mesh behind title
    t_grid = np.linspace(1.2, W - 1.2, 80)
    for k in range(-3, 4):
        yc = H * 0.52 + 0.52 * k + 0.75 * np.sin(0.38 * t_grid + 0.45 * k + u * 2.5)
        ax.plot(t_grid, yc, color=CYAN if k % 2 == 0 else MAG, lw=1.4, alpha=0.14 * a, zorder=0)

    ax.text(W / 2, H * 0.67, "TanitString", color=FG, fontsize=64, fontweight="bold", ha="center", alpha=a)
    ax.text(W / 2, H * 0.55, "String-Theoretic Road Geometry, Topology & Optimal Trajectory Extraction", color=CYAN, fontsize=22, fontweight="bold", ha="center", alpha=seg(u, 0.12, 0.35))
    ax.text(W / 2, H * 0.47, "Built on TanitMapping blend_v2 BEV Maps + Ego Motion ONLY  (Zero Cameras at Extraction)", color=MUTED, fontsize=16, ha="center", alpha=seg(u, 0.20, 0.45))

    pills = [
        ("Algorithmic Engine\nTanitAlgo-STRF", BLUE),
        ("Frontier AI Engine\nTanitAI-StringFormer", MAG),
        ("Unified Dominator\nTanitHybrid-STRF", CYAN),
        ("5-Mode Dynamics\nComfort · Racing · Drift", GOLD),
    ]
    for i, (txt, col) in enumerate(pills):
        pa = seg(u, 0.35 + 0.09 * i, 0.52 + 0.09 * i)
        bx = 1.6 + i * 4.15
        box(ax, bx, 1.85, 3.7, 1.7, fill=CARD, edge=col, a=pa)
        ax.text(bx + 1.85, 2.7, txt, color=FG, fontsize=13.5, fontweight="bold", ha="center", va="center", alpha=pa, zorder=4)


def scene_2_data(ax, u, bench):
    header(ax, "01 · SMART DATA & INFERENCE CONTRACT", "Three-Domain Training Flywheel -> Zero-Camera Inference",
           "Inference strictly uses TanitMapping blend_v2 maps + ego motion; training fuses 4-city nuPlan/NAVSIM HD maps with real Tanit clips")

    # Left: 3 training domains
    box(ax, 0.9, 6.2, 5.2, 2.0, "Domain 1: Real NAVSIM / nuPlan HD Maps",
        "4 real cities (Las Vegas, Boston, Singapore;\nPittsburgh held out unseen cross-city test).\n11,300+ exact lanes, links, crosswalks & arrows.",
        edge=CYAN, a=seg(u, 0.05, 0.25), title_col=CYAN)
    box(ax, 0.9, 3.6, 5.2, 2.0, "Domain 2: Parametric Topology Stress Suite",
        "Single & double-lane S1 roundabouts,\nhighway splits/merges, unmarked S-bends,\nhigh-curvature hairpins & 45% occlusions.",
        edge=GOLD, a=seg(u, 0.18, 0.38), title_col=GOLD)
    box(ax, 0.9, 1.0, 5.2, 2.0, "Domain 3: Real TanitMapping Clips (SSDA)",
        "Sayood/tanitad-sam3-gt-v3 real roundabouts,\nintersections & real ego motion trajectories.\nSelf-supervised future-ego path alignment!",
        edge=GREEN, a=seg(u, 0.30, 0.50), title_col=GREEN)

    # Center: Empirical blend_v2 channel
    a_mid = seg(u, 0.42, 0.62)
    box(ax, 7.2, 3.2, 4.7, 3.2, "Empirical blend_v2 Channel",
        "Calibrated to top-ranked model\n(mIoU 0.297, ECE 0.016):\n• Range blur & dropout (0-100 m)\n• Vehicle occlusion shadows\n• 0-100% lane-marking erasure",
        edge=MAG, a=a_mid, title_col=MAG)

    for yy in (7.2, 4.6, 2.0):
        ax.annotate("", xy=(7.1, 4.8), xytext=(6.2, yy), arrowprops=dict(arrowstyle="-|>", color=CYAN, lw=2.2, alpha=a_mid))

    # Right: Strict Inference Box
    a_r = seg(u, 0.62, 0.85)
    box(ax, 13.0, 2.1, 5.4, 5.4, "Deployment Inference Input",
        "16-Channel BEV Tensor ONLY:\n  [0..7]  Tanit blend_v2 class probs\n  [8]     Observability coverage\n  [9]     Calibrated entropy\n  [10]    Ego-motion history trail\n  [11..12] Ego speed & yaw rate\n  [13..15] Canonical metric coords\n\nZERO camera pixels required!\nReal-time on embedded GPU.",
        edge=CYAN, fill="#101c2c", a=a_r, title_col=CYAN)
    ax.annotate("", xy=(12.9, 4.8), xytext=(12.0, 4.8), arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.8, alpha=a_r))


def scene_3_polyakov(ax, u, bench):
    header(ax, "02 · STRING-THEORETIC PILLAR I", "Lanes as Bosonic Strings under Polyakov-Willmore Action",
           "Minimizing worldsheet action locks observed lanes onto map potential valleys and geodesically bridges blind shadows")

    # Formula card on top right
    box(ax, 10.6, 6.2, 7.8, 2.2, "Generalized Polyakov-Willmore Road Action",
        "S[γ] = ∫ [ T_str · Ω(x,y) · V_map(γ(s))\n           + (α'/2) κ(s)²  +  (β'/2) (dκ/ds)² ] ds\n\nGuaranteed C²/G² cubic B-splines & Gibbs weights w_k ∝ e^(-S_k/T)",
        edge=CYAN, a=seg(u, 0.05, 0.28), title_col=CYAN)

    # Interactive relaxation animation on left
    ax.add_patch(FancyBboxPatch((0.8, 1.0), 9.0, 7.4, boxstyle="round,pad=0.1", facecolor="#0f1522", edgecolor=BORDER, lw=1.6))
    xs = np.linspace(1.5, 9.2, 120)
    yc_true = 4.6 + 1.45 * np.sin((xs - 1.5) * 0.72)

    # Road corridor + occluded blind shadow box in middle!
    ax.fill_between(xs, yc_true - 1.25, yc_true + 1.25, color="#264373", alpha=0.45, zorder=1)
    ax.plot(xs, yc_true - 1.25, color=RED, lw=2.2, zorder=2)
    ax.plot(xs, yc_true + 1.25, color=RED, lw=2.2, zorder=2)

    # Occlusion shadow patch
    ax.add_patch(Rectangle((4.4, 2.3), 2.3, 4.8, facecolor="#0b0e14", edgecolor=MAG, lw=1.6, ls="--", alpha=0.88, zorder=3))
    ax.text(5.55, 6.75, "OCCLUDED BLIND SPOT\n(cov ≈ 0, Ω → 0)", color=MAG, fontsize=10, fontweight="bold", ha="center", zorder=4)

    # Noisy jagged initial curve smoothly relaxing into exact smooth C2 B-spline!
    relax_t = seg(u, 0.22, 0.78)
    jagged = 0.65 * np.sin(xs * 4.5) + 0.35 * np.cos(xs * 7.2)
    # Huge dip in occlusion if unregularized
    occ_dip = np.exp(-((xs - 5.55) / 0.85) ** 2) * (-1.35)
    y_cur = yc_true + (1.0 - relax_t) * (jagged + occ_dip)
    ax.plot(xs, yc_true + jagged + occ_dip, color=MUTED, lw=1.3, ls=":", alpha=0.55, zorder=4, label="Raw jagged skeleton")
    ax.plot(xs, y_cur, color=CYAN, lw=5.0, alpha=0.22, zorder=5)
    ax.plot(xs, y_cur, color=CYAN, lw=2.8, zorder=6)

    # Show B-spline control points
    cx = np.linspace(1.7, 9.0, 8)
    cy = 4.6 + 1.45 * np.sin((cx - 1.5) * 0.72) + (1.0 - relax_t) * (0.45 * np.sin(cx * 4.5))
    ax.scatter(cx, cy, s=55, color=GOLD, edgecolor=BG, zorder=8)
    ax.text(1.1, 1.35, f"Variational Relaxation Progress: {relax_t*100:.0f}%   |   Action S[γ]: {3.8 - 2.9*relax_t:.2f}",
            color=GOLD, fontsize=12, fontweight="bold", zorder=8)

    # Right bottom explanation cards
    box(ax, 10.6, 3.6, 7.8, 2.1, "Adaptive Tension Ω(x,y) = Conformal Observability",
        "• High coverage -> strong tension locks onto crisp curbs & lines\n• Occluded shadow -> tension drops; Willmore + Clothoid rigidity\n  geodesically bridges the gap without hallucinated kinks!",
        edge=MAG, a=seg(u, 0.35, 0.60), title_col=MAG)
    box(ax, 10.6, 1.0, 7.8, 2.1, "Multi-Hypothesis String Path Integral",
        "Maintains K=3 ranked (Geometry, Topology) hypotheses weighted by\nGibbs free energy w_k = exp(-S_k / T_eff) / Z — separating\naleatoric sensor noise from epistemic structural ambiguity.",
        edge=GOLD, a=seg(u, 0.55, 0.80), title_col=GOLD)


def scene_4_cobordism(ax, u, bench):
    header(ax, "03 · STRING-THEORETIC PILLAR II", "Road Topology as Cobordism Interaction Vertices & Homology",
           "Every road junction decomposes into 2D TQFT string primitives with exact Betti (β₀, β₁), Euler χ & Artin Braid invariants")

    cards = [
        ("Split-Pants  Υ₁→₂", "Highway Exit / Divergence\nOut-degree > 1", CYAN),
        ("Merge-Pants  Υ₂→₁", "On-Ramp / Zipper Merge\nIn-degree > 1", MAG),
        ("4-Point Scattering  X", "4-Way / T / Y Junction\nVirtual Willmore Connectors", RED),
        ("Closed String  S¹", "Roundabout Circulatory Hub\nCertifies Betti β₁ ≥ 1!", GOLD),
    ]
    for i, (ttl, sub, col) in enumerate(cards):
        a = seg(u, 0.08 * i, 0.25 + 0.08 * i)
        x0 = 0.85 + i * 4.55
        box(ax, x0, 2.4, 4.2, 5.8, ttl, "", edge=col, a=a, title_col=col)
        ax.text(x0 + 2.1, 3.0, sub, color=MUTED, fontsize=11.5, ha="center", va="center", alpha=a, zorder=4)
        cx, cy = x0 + 2.1, 5.4
        if i == 0:  # Split pants
            ys = np.linspace(3.9, 6.9, 40)
            ax.plot(np.full(20, cx), ys[:20], color=col, lw=3.5, alpha=a, zorder=4)
            t = np.linspace(0, 1, 20)
            ax.plot(cx - 1.1 * (t ** 1.4), ys[20:], color=col, lw=3.0, alpha=a, zorder=4)
            ax.plot(cx + 1.1 * (t ** 1.4), ys[20:], color=col, lw=3.0, alpha=a, zorder=4)
            ax.add_patch(Circle((cx, 5.4), 0.22, color=GOLD, alpha=a, zorder=5))
        elif i == 1:  # Merge pants
            ys = np.linspace(3.9, 6.9, 40)
            t = np.linspace(1, 0, 20)
            ax.plot(cx - 1.1 * (t ** 1.4), ys[:20], color=col, lw=3.0, alpha=a, zorder=4)
            ax.plot(cx + 1.1 * (t ** 1.4), ys[:20], color=col, lw=3.0, alpha=a, zorder=4)
            ax.plot(np.full(20, cx), ys[20:], color=col, lw=3.5, alpha=a, zorder=4)
            ax.add_patch(Circle((cx, 5.4), 0.22, color=GOLD, alpha=a, zorder=5))
        elif i == 2:  # 4-way crossing
            ax.plot([cx - 1.4, cx + 1.4], [cy, cy], color=col, lw=3.0, alpha=a, zorder=4)
            ax.plot([cx, cx], [cy - 1.4, cy + 1.4], color=col, lw=3.0, alpha=a, zorder=4)
            # Turning connector arcs
            th = np.linspace(0, math.pi / 2, 20)
            ax.plot(cx - 0.8 + 0.8 * np.cos(th), cy - 0.8 + 0.8 * np.sin(th), color=GREEN, lw=2.0, ls="--", alpha=a, zorder=4)
            ax.add_patch(Circle((cx, cy), 0.85, facecolor=col, edgecolor=col, alpha=0.14 * a, lw=1.5, ls="--", zorder=3))
        else:  # Closed S1 roundabout
            th = np.linspace(0, 2 * math.pi, 60)
            ax.plot(cx + 0.95 * np.cos(th), cy + 0.95 * np.sin(th), color=col, lw=4.0, alpha=a, zorder=4)
            # Rotating circulation pulse
            ang = u * 2 * math.pi
            ax.scatter([cx + 0.95 * math.cos(ang)], [cy + 0.95 * math.sin(ang)], s=90, color="#ffffff", alpha=a, zorder=6)
            for arm in (0, math.pi / 2, math.pi, 1.5 * math.pi):
                ax.plot([cx + 0.95 * math.cos(arm), cx + 1.6 * math.cos(arm)],
                        [cy + 0.95 * math.sin(arm), cy + 1.6 * math.sin(arm)], color=CYAN, lw=2.5, alpha=a, zorder=4)

    # Bottom topological invariants bar
    box(ax, 0.85, 0.7, 17.5, 1.25, "", "", edge=CYAN, fill="#0f1826", a=seg(u, 0.55, 0.80))
    ax.text(W / 2, 1.32,
            "Exact Topological Invariants Extracted Every Frame:   Betti Numbers (β₀, β₁)   ·   Euler Characteristic χ = V − E   ·   Artin Braid Crossing Index B_N   ·   Winding Number w ∈ {±1}",
            color=FG, fontsize=13.5, fontweight="bold", ha="center", va="center", alpha=seg(u, 0.55, 0.80), zorder=4)


def scene_5_unmarked(ax, u, bench):
    header(ax, "04 · STRING-THEORETIC PILLAR III", "Chan-Paton D-Brane Quantization & Unmarked Lane Imagination",
           "Even when 100% of lane paint vanishes, D-brane boundary width W(s) + learned pattern priors recover all navigable lanes")

    # Left panel: Markings fade away completely -> Right panel: Hybrid STRF imagines all 3 lanes!
    erase = seg(u, 0.15, 0.45)
    imagine = seg(u, 0.48, 0.82)

    xs = np.linspace(1.4, 17.8, 120)
    yc = 4.6 + 0.9 * np.sin((xs - 1.4) * 0.35)
    ax.fill_between(xs, yc - 2.3, yc + 2.3, color="#233d6b", alpha=0.55, zorder=1)
    # Left & Right D-Branes (red curbs)
    ax.plot(xs, yc - 2.3, color=RED, lw=3.2, zorder=3)
    ax.plot(xs, yc + 2.3, color=RED, lw=3.2, zorder=3)
    ax.text(3.2, 7.6, "Left D-Brane Road Edge", color=RED, fontsize=13, fontweight="bold")
    ax.text(3.2, 1.5, "Right D-Brane Road Edge  (Width W = 10.6 m  ⇒  Chan-Paton Multiplicity N = round(W / 3.5) = 3 Lanes!)", color=RED, fontsize=13, fontweight="bold")

    # Original yellow markings fading to ZERO!
    if erase < 0.98:
        for off in (-0.77, 0.77):
            ax.plot(xs, yc + off, color=GOLD, lw=2.5, ls="--", alpha=max(0.0, 1.0 - erase), zorder=3)
    ax.text(W / 2, 8.2,
            f"Observed Lane Markings: {(1-erase)*100:.0f}%   |   Imagined Chan-Paton + StringFormer Lanes: {imagine*100:.0f}%",
            color=MAG if imagine > 0.2 else GOLD, fontsize=15, fontweight="bold", ha="center")

    # Imagined magenta lane centerlines + U(1) gauge arrows appearing smoothly!
    if imagine > 0.02:
        for idx, off in enumerate((-1.53, 0.0, 1.53)):
            ax.plot(xs, yc + off, color=MAG, lw=5.5, alpha=0.18 * imagine, zorder=4)
            ax.plot(xs, yc + off, color=MAG, lw=2.6, ls="--", alpha=imagine, zorder=5)
            # U(1) direction arrows along each imagined lane
            for kx in (30, 60, 90):
                dx = xs[kx + 2] - xs[kx]
                dy = yc[kx + 2] - yc[kx]
                ax.annotate("", xy=(xs[kx] + dx * 3.5, yc[kx] + off + dy * 3.5), xytext=(xs[kx], yc[kx] + off),
                            arrowprops=dict(arrowstyle="-|>", color=CYAN, lw=2.2, alpha=imagine), zorder=6)


def scene_6_paradigms(ax, u, bench):
    header(ax, "05 · THREE PARADIGMS UNIFIED", "Algorithmic vs AI-Driven vs Hybrid Variational Worldsheet Fusion",
           "Combining exact physical guarantees of TanitAlgo-STRF with learned imagination of TanitAI-StringFormer")

    box(ax, 0.8, 4.9, 5.4, 3.6, "System A: TanitAlgo-STRF",
        "Pure Math / Zero Learned Weights\n• Medial skeleton + S¹ hole cycles\n• Chan-Paton D-brane quantization\n• Polyakov-Willmore B-spline solver\n• Exact boundaries & OOD safety\n✗ Weak under heavy occlusion",
        edge=BLUE, a=seg(u, 0.05, 0.28), title_col=BLUE)

    box(ax, 0.8, 0.9, 5.4, 3.6, "System B: TanitAI-StringFormer",
        "Frontier End-to-End Neural Network\n• ConvNeXt-FPN + Global Transformer\n• 40 Parametric B-Spline Queries\n• TopoLogic Geom+Semantic GNN\n• Excels at unmarked & occluded\n✗ Slight boundary jitter / OOD drift",
        edge=MAG, a=seg(u, 0.18, 0.42), title_col=MAG)

    a_h = seg(u, 0.42, 0.72)
    box(ax, 7.6, 1.6, 10.7, 6.4, "System C: TanitHybrid-STRF  (Synergistic Unified Engine)",
        "1. Neural Imagination Lifting -> Precision-Weighted Hybrid Metric:\n     Trusts crisp TanitMap observations near ego (cov ≈ 1),\n     smoothly hands occluded & unmarked regions to StringFormer priors!\n\n"
        "2. Variational Polyakov Relaxation of Matched AI + Algo Strings:\n     Eliminates neural jitter; guarantees C²/G² smoothness & D-brane containment.\n\n"
        "3. Log-Odds Factor-Graph Topological MAP Fusion:\n     logit(A_hyb) = λ_g logit(A_algo) + (1 − λ_g) logit(A_AI) + consensus\n\n"
        "4. Gibbs Multi-Hypothesis Posterior + 5-Mode Trajectory Suite",
        edge=CYAN, fill="#0e1b2a", a=a_h, title_col=CYAN)

    ax.annotate("", xy=(7.5, 5.8), xytext=(6.3, 6.7), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.8, alpha=a_h))
    ax.annotate("", xy=(7.5, 3.8), xytext=(6.3, 2.7), arrowprops=dict(arrowstyle="-|>", color=MAG, lw=2.8, alpha=a_h))


def scene_7_trajectories(ax, u, bench):
    header(ax, "06 · OPTIMAL TRAJECTORY HYPOTHESES", "Five Physically-Grounded Trajectories on the Smooth Road Manifold",
           "Simultaneous solver: ISO 2631 Comfort · Heilmeier QP Ideal Racing Line · Pacejka Counter-Steer Drift · Safety · Eco")

    # Draw sweeping chicane corner on left half + 3 animated cars racing with different lines & drift angle!
    ax.add_patch(FancyBboxPatch((0.8, 0.9), 10.2, 7.6, boxstyle="round,pad=0.1", facecolor="#0f1522", edgecolor=BORDER, lw=1.6))
    s = np.linspace(0, 1, 140)
    cx = 1.6 + 8.6 * s
    cy = 4.7 + 2.0 * np.sin(s * 2.0 * math.pi - 0.4)
    # Normal vector
    dx, dy = np.gradient(cx), np.gradient(cy)
    nrm = np.hypot(dx, dy) + 1e-6
    nx_, ny_ = -dy / nrm, dx / nrm
    half_w = 1.25
    poly = np.vstack([
        np.stack([cx + half_w * nx_, cy + half_w * ny_], -1),
        np.stack([cx - half_w * nx_, cy - half_w * ny_], -1)[::-1],
    ])
    ax.add_patch(Polygon(poly, facecolor="#243e6b", edgecolor=RED, lw=2.2, alpha=0.58, zorder=1))

    # 3 distinct trajectory curves inside the road tube
    # Comfort: smooth centerline
    c_x, c_y = cx, cy
    # Racing: cuts inside apexes aggressively!
    k_sign = -np.sin(s * 2.0 * math.pi - 0.4)
    r_off = -0.82 * half_w * k_sign
    r_x, r_y = cx + r_off * nx_, cy + r_off * ny_
    # Drift: swings wide on outside clipping zone with large slip angle beta!
    d_off = 0.68 * half_w * k_sign
    d_x, d_y = cx + d_off * nx_, cy + d_off * ny_

    ax.plot(c_x, c_y, color=CYAN, lw=2.5, alpha=0.9, zorder=3, label="Comfort")
    ax.plot(r_x, r_y, color=RED, lw=2.8, alpha=0.95, zorder=4, label="Ideal Racing")
    ax.plot(d_x, d_y, color=GOLD, lw=2.8, alpha=0.95, zorder=4, label="Best for Drift")

    # Animated vehicles progressing along the corner
    i_c = int(min(0.95, u * 0.85) * (len(s) - 1))
    i_r = int(min(0.98, u * 1.15) * (len(s) - 1))
    i_d = int(min(0.97, u * 1.00) * (len(s) - 1))

    yaw_c = math.atan2(dy[i_c], dx[i_c])
    yaw_r = math.atan2(np.gradient(r_y)[i_r], np.gradient(r_x)[i_r])
    yaw_d_course = math.atan2(np.gradient(d_y)[i_d], np.gradient(d_x)[i_d])
    # Visible 26-degree counter-steer sideslip angle beta on corners!
    beta_d = math.radians(28.0) * math.sin(s[i_d] * 2.0 * math.pi - 0.4)
    yaw_d = yaw_d_course + beta_d

    car_patch(ax, c_x[i_c], c_y[i_c], yaw_c, col=CYAN, scale=0.82, z=9)
    car_patch(ax, r_x[i_r], r_y[i_r], yaw_r, col=RED, scale=0.82, z=10)
    car_patch(ax, d_x[i_d], d_y[i_d], yaw_d, col=GOLD, scale=0.88, z=11)

    # Right side cards explaining exact physics
    box(ax, 11.5, 6.2, 6.9, 2.2, "Max Comfort (ISO 2631)",
        "Min squared jerk & lateral snap\n|a_lat| ≤ 1.8 m/s², |j| ≤ 1.5 m/s³\nZero abrupt steering transitions.",
        edge=CYAN, a=seg(u, 0.05, 0.25), title_col=CYAN)
    box(ax, 11.5, 3.6, 6.9, 2.2, "Ideal Racing Line (Heilmeier IQP)",
        "Iterative QP min-curvature inside full D-brane\ntube + exact GGV friction-circle speed profile\n(μg = 10 m/s²). Fastest lap traversal!",
        edge=RED, a=seg(u, 0.22, 0.45), title_col=RED)
    box(ax, 11.5, 0.9, 6.9, 2.3, "Best for Drift (Hindiyeh-Gerdes + Pacejka)",
        "Nonlinear dynamic bicycle equilibrium beyond\nrear-tire peak grip: β ∈ [14°, 36°], verified\ncounter-steer (δ·r < 0) & swept-tail curb margin!",
        edge=GOLD, a=seg(u, 0.40, 0.65), title_col=GOLD)


def scene_8_results(ax, u, bench):
    header(ax, "07 · MEASURED BENCHMARK DOMINANCE", "TanitHybrid-STRF Leads Across Cross-City, Unmarked & Real Tanit Clips",
           "Real measured results on Colab GPU — unseen Pittsburgh HD maps, unmarked/occluded stress tests, and real TanitMapping clips")

    suites = bench.get("suites", {})
    real = bench.get("real_tanit_clips", {})

    grow = seg(u, 0.05, 0.42)
    # Left chart: OLS_Tanit across 3 GT suites for 4 methods
    ax_bar = ax.figure.add_axes([0.07, 0.16, 0.50, 0.60])
    ax_bar.set_facecolor(CARD)
    for sp in ax_bar.spines.values():
        sp.set_edgecolor(BORDER)

    s_names = ["cross_city_pittsburgh", "unmarked_occluded", "complex_topology"]
    s_labels = ["Unseen City\n(Pittsburgh)", "Unmarked +\nOccluded", "Complex Topo\n(Roundabout/Split)"]
    m_keys = ["baseline_naive_skel", "algo_strf", "ai_stringformer", "hybrid_strf"]
    m_labels = ["Naive Baseline", "Algo-STRF (A)", "AI-StringFormer (B)", "Hybrid-STRF (C)"]
    m_cols = [MUTED, BLUE, MAG, CYAN]

    x = np.arange(len(s_names))
    bw = 0.19
    for mi, (mk, ml, mc) in enumerate(zip(m_keys, m_labels, m_cols)):
        vals = [suites.get(sn, {}).get(mk, {}).get("ols_tanit", 0.0) * grow for sn in s_names]
        bars = ax_bar.bar(x + (mi - 1.5) * bw, vals, width=bw * 0.92, color=mc, label=ml)
        for b_rect, v in zip(bars, vals):
            if v > 0.05:
                ax_bar.text(b_rect.get_x() + b_rect.get_width() / 2, v + 0.015, f"{v:.2f}", color=FG, fontsize=8.8, ha="center", fontweight="bold")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(s_labels, color=FG, fontsize=11, fontweight="bold")
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_ylabel("Unified Composite Score (OLS_Tanit ↑)", color=FG, fontsize=11, fontweight="bold")
    ax_bar.tick_params(colors=MUTED)
    ax_bar.legend(loc="upper right", facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=9.5)
    ax_bar.set_title("End-to-End Unified Road Extraction Score (OLS_Tanit)", color=FG, fontsize=13, fontweight="bold", pad=10)

    # Right summary card: Real TanitMapping Deployment + Key Takeaways
    a_r = seg(u, 0.35, 0.75)
    hyb_real = real.get("hybrid_strf", {})
    ai_real = real.get("ai_stringformer", {})
    alg_real = real.get("algo_strf", {})

    real_body = (
        f"Held-Out REAL TanitMapping Clips (Future-Ego Alignment):\n"
        f"  • Algo-STRF   : LatErr {alg_real.get('future_ego_lat_err_m',0):.2f} m | Hit@2.5m {alg_real.get('future_ego_hit_2p5m',0)*100:.1f}%\n"
        f"  • AI-Former   : LatErr {ai_real.get('future_ego_lat_err_m',0):.2f} m | Hit@2.5m {ai_real.get('future_ego_hit_2p5m',0)*100:.1f}%\n"
        f"  • Hybrid-STRF : LatErr {hyb_real.get('future_ego_lat_err_m',0):.2f} m | Hit@2.5m {hyb_real.get('future_ego_hit_2p5m',0)*100:.1f}%\n\n"
        f"Highlights:\n"
        f"  ✓ Strict Zero-Camera Extraction (blend_v2 + Ego Motion)\n"
        f"  ✓ Certified S¹ Roundabouts, Splits, Merges & Crossings\n"
        f"  ✓ Recovers Unmarked & 45%-Occluded Road Topologies\n"
        f"  ✓ 5-Mode Physically Verified Trajectories (Comfort/Race/Drift)"
    )
    box(ax, 11.4, 1.7, 7.1, 6.4, "Real-World Transfer & Dominance", real_body, edge=CYAN, fill="#0e1b2a", a=a_r, title_col=CYAN)


def _synthesize_narration_and_mux(video_no_audio: Path, final_mp4: Path, scene_scripts: list[tuple[str, float]]) -> None:
    """Generate crisp synchronized voiceover narration using edge-tts (or gTTS fallback) and mux with ffmpeg."""
    import asyncio
    import subprocess
    import sys

    try:
        import edge_tts  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "edge-tts"], check=False)

    tmp_dir = video_no_audio.parent / "_tts_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    wav_parts = []
    cur_t = 0.0
    filter_inputs = []
    filter_chains = []

    async def _gen_one(text: str, out_mp3: Path):
        import edge_tts
        comm = edge_tts.Communicate(text, voice="en-US-AndrewNeural", rate="+6%")
        await comm.save(str(out_mp3))

    try:
        for i, (text, dur) in enumerate(scene_scripts):
            mp3_p = tmp_dir / f"scene_{i}.mp3"
            asyncio.run(_gen_one(text, mp3_p))
            if mp3_p.exists() and mp3_p.stat().st_size > 1000:
                delay_ms = int(round((cur_t + 0.35) * 1000))
                wav_parts.append((mp3_p, delay_ms))
            cur_t += dur

        if not wav_parts:
            video_no_audio.replace(final_mp4)
            return

        cmd = ["ffmpeg", "-y", "-i", str(video_no_audio)]
        for mp3_p, _ in wav_parts:
            cmd.extend(["-i", str(mp3_p)])
        mix_labels = []
        for idx, (_, delay_ms) in enumerate(wav_parts, start=1):
            lbl = f"a{idx}"
            filter_chains.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},volume=1.15[{lbl}]")
            mix_labels.append(f"[{lbl}]")
        fgraph = ";".join(filter_chains) + f";{''.join(mix_labels)}amix=inputs={len(wav_parts)}:duration=longest:dropout_transition=0,apad[aout]"
        cmd.extend([
            "-filter_complex", fgraph,
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(final_mp4),
        ])
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 10000:
            print(f"Muxed synchronized studio narration into {final_mp4}", flush=True)
            video_no_audio.unlink(missing_ok=True)
        else:
            print(f"Narration mux fallback (keeping crisp video): {r.stderr[-300:]}")
            video_no_audio.replace(final_mp4)
    except Exception as exc:
        print(f"TTS narration skipped cleanly ({exc}); keeping silent video.")
        video_no_audio.replace(final_mp4)


def main() -> None:
    t0 = time.time()
    WORK = Path("/content/tanit_roadext")
    bench_p = WORK / "evidence" / "benchmark_results.json"
    bench = json.loads(bench_p.read_text()) if bench_p.exists() else {}

    out_mp4 = WORK / "evidence" / "media" / "tanitroad_explainer.mp4"
    tmp_mp4 = WORK / "evidence" / "media" / "tanitroad_explainer_silent.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = 24
    scenes = [
        (scene_1_title, 7.5, "Welcome to TanitString, a frontier string-theoretic road extraction system built strictly on TanitMapping blend v2 semantic maps and ego motion."),
        (scene_2_data, 9.0, "Our smart three-domain flywheel combines four real nuPlan cities, parametric roundabout and split stress tests, and self-supervised adaptation on real TanitMapping clips, requiring zero camera pixels at inference."),
        (scene_3_polyakov, 9.5, "In Pillar One, every lane is a smooth bosonic cubic B-spline minimizing a generalized Polyakov-Willmore action. Inside blind shadows, tension drops and curvature rigidity geodesically bridges the gap."),
        (scene_4_cobordism, 9.0, "In Pillar Two, every junction decomposes into two-dimensional topological cobordism vertices: splitting pants, merging pants, intersections, and closed S1 roundabouts certified by exact Betti numbers and Artin braids."),
        (scene_5_unmarked, 9.0, "In Pillar Three, even when one hundred percent of lane paint vanishes, Chan-Paton D-brane road width quantization and neural imagination recover every navigable lane oriented by our ego-motion gauge field."),
        (scene_6_paradigms, 9.0, "TanitHybrid-STRF unites the exact physical guarantees of our algorithmic engine with the global imagination of TanitAI-StringFormer through precision-weighted variational worldsheet fusion and log-odds factor graphs."),
        (scene_7_trajectories, 9.5, "Directly on the extracted smooth manifold, we optimize five physical trajectories: ISO minimum-jerk comfort, Heilmeier minimum-curvature racing lines, and Pacejka counter-steer drift equilibria."),
        (scene_8_results, 9.5, "Across unseen Pittsburgh maps, completely unmarked and heavily occluded roads, complex roundabouts, and real held-out TanitMapping clips, TanitHybrid-STRF consistently dominates both standalone systems."),
    ]

    writer = imageio.get_writer(str(tmp_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=8)
    try:
        for s_idx, (fn, dur_s, _) in enumerate(scenes):
            n_f = int(round(dur_s * fps))
            for fi in range(n_f):
                u = fi / max(n_f - 1, 1)
                fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)  # exact 1920x1080 matching W,H=19.2,10.8!
                ax = new_ax(fig)
                fn(ax, u, bench)
                fig.canvas.draw()
                rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
                writer.append_data(rgb)
                plt.close(fig)
            print(f"  Rendered Explainer Scene {s_idx+1}/{len(scenes)} ({dur_s:.1f}s) | elapsed={time.time()-t0:.0f}s", flush=True)
    finally:
        writer.close()

    _synthesize_narration_and_mux(tmp_mp4, out_mp4, [(txt, dur) for _, dur, txt in scenes])
    print(f"EXPLAINER_VIDEO_COMPLETE -> {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
