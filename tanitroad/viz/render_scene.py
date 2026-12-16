"""Ultra-Sophisticated Multi-Version Visualization Engine for TanitRoadExtraction (TanitString).

Renders cinema-grade dark-mode automotive HUD visualizations:
  1. `render_paradigm_comparison`: 4-panel head-to-head comparison of
       [TanitMap blend_v2 Input + Ego Motion] | [System A: Algo-STRF] | [System B: AI-StringFormer] | [System C: Hybrid-STRF]
  2. `render_strf_diagnostic_board`: 4-panel deep String-Theoretic & Trajectory showcase:
       [1. Input + Imagination/Uncertainty] | [2. Polyakov Potential + U(1) Gauge Quivers] |
       [3. Strings + Cobordism Vertices + Nav Graph + Hypotheses] | [4. 5-Mode Trajectory Suite (Comfort/Racing/Drift/Safety/Eco) + Telemetry]
  3. `render_bev_panel`: Reusable crisp BEV canvas drawer (driver-up orientation: +x UP, +y LEFT!)
     including rotated chassis silhouettes showing true sideslip heading vs velocity course during DRIFT!
"""
from __future__ import annotations

import math
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from ..math_strf.polyakov_action import build_road_metric_field
from ..schema import (
    InteractionVertexKind,
    NavLinkKind,
    RoadExtractionOutput,
    StringKind,
    TrajectoryHypothesis,
)
from ..tanit_bridge.blend_v2_adapter import TanitMapFrame
from ..tanit_bridge.grid import colorize_probs

# Cinema automotive HUD color palette
BG = "#0b0e14"
PANEL = "#121722"
BORDER = "#242c3d"
FG = "#edf1f7"
MUTED = "#8a96ad"

COL_OBS = "#00e5ff"       # Cyan: directly observed centerline string
COL_IMAG = "#ff6ef7"      # Magenta glow: imagined/augmented unmarked lane string
COL_RING = "#ffd166"      # Gold: closed S^1 roundabout string
COL_BOUND = "#ff4d5a"     # Crimson: D-brane road boundary
COL_CW = "#2ce5d0"        # Teal: crosswalk
COL_LINK = "#68f09c"      # Mint: longitudinal navigation links
COL_LAT = "#90a4ff"       # Periwinkle: lateral lane change
COL_ARR = "#fff066"       # Bright yellow: road arrows

TRAJ_COLORS = {
    "comfort": "#38e8ff",
    "racing": "#ff3b6b",
    "drift": "#ffb703",
    "safety": "#52e388",
    "eco": "#a8ff60",
}

VERTEX_COLORS = {
    InteractionVertexKind.ROUNDABOUT_RING: "#ffd166",
    InteractionVertexKind.SPLIT_PANTS: "#ff9f1c",
    InteractionVertexKind.MERGE_PANTS: "#c77dff",
    InteractionVertexKind.FOUR_WAY_INTERSECTION: "#ff595e",
    InteractionVertexKind.T_INTERSECTION: "#ff758f",
    InteractionVertexKind.Y_JUNCTION: "#f4a261",
}


def _ego_to_plot(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Driver-up view: plot_x = -y_ego (so +y left appears on the LEFT), plot_y = x_ego (+x UP!)."""
    xy = np.asarray(xy)
    return -xy[..., 1], xy[..., 0]


def _draw_car_box(ax, x_ego: float, y_ego: float, heading_rad: float, color: str = "#ffffff", alpha: float = 0.95, scale: float = 1.0, zorder: int = 20):
    """Draw an accurately oriented vehicle chassis polygon (4.6m x 1.9m) in driver-up BEV coordinates."""
    L, W = 4.6 * scale, 1.9 * scale
    corners_body = np.array([
        [L * 0.60, -W * 0.5],
        [L * 0.60, W * 0.5],
        [-L * 0.40, W * 0.5],
        [-L * 0.40, -W * 0.5],
    ])
    c, s = math.cos(heading_rad), math.sin(heading_rad)
    R = np.array([[c, -s], [s, c]])
    world = corners_body @ R.T + np.array([x_ego, y_ego])
    px, py = _ego_to_plot(world)
    ax.add_patch(Polygon(np.stack([px, py], axis=-1), closed=True, facecolor=color, edgecolor="#0b0e14", lw=1.0, alpha=alpha, zorder=zorder))
    # Windshield stripe near nose
    ws_body = np.array([[L * 0.35, -W * 0.38], [L * 0.35, W * 0.38], [L * 0.12, W * 0.38], [L * 0.12, -W * 0.38]])
    ws = ws_body @ R.T + np.array([x_ego, y_ego])
    wpx, wpy = _ego_to_plot(ws)
    ax.add_patch(Polygon(np.stack([wpx, wpy], axis=-1), closed=True, facecolor="#1a2234", edgecolor="none", alpha=alpha, zorder=zorder + 1))


def render_bev_panel(
    ax,
    frame: TanitMapFrame,
    out: RoadExtractionOutput | None = None,
    title: str = "",
    subtitle: str = "",
    show_background_probs: bool = True,
    show_strings: bool = True,
    show_links: bool = True,
    show_vertices: bool = True,
    show_arrows: bool = True,
    show_gauge: bool = False,
    show_potential: bool = False,
    show_trajectories: bool = False,
    show_alt_hypotheses: bool = False,
    future_ego_xy: np.ndarray | None = None,
) -> None:
    """Draw one rich BEV extraction panel in driver-up coordinates (x in [-28, 100] m, y in [-32, 32] m)."""
    grid = frame.grid
    ax.set_facecolor(BG)
    # extent = [left, right, bottom, top] -> plot_x = -y_ego in [-32, 32], plot_y = x_ego in [-28, 100]
    extent = [-grid.y_half, grid.y_half, grid.x_min, grid.x_max]

    if show_potential:
        metric = build_road_metric_field(
            frame.probs,
            frame.coverage,
            grid,
            ai_drivable_boost=(out.dense_drivable_completed if out is not None else None),
            ai_centerline_boost=(out.dense_centerline_field if out is not None else None),
        )
        # Driver-up flip: row 0 is x_min (bottom), col 0 is y=-y_half (right -> flip cols!)
        pot_disp = metric.centerline_potential[:, ::-1]
        ax.imshow(pot_disp, origin="lower", extent=extent, cmap="magma_r", vmin=-0.5, vmax=3.5, alpha=0.92, zorder=0)
    elif show_background_probs:
        rgb = colorize_probs(frame.probs, frame.coverage)
        # colorize_probs already rotates 180 deg (forward=top, left=left) -> origin='upper'
        ax.imshow(rgb, origin="upper", extent=extent, alpha=0.52 if (show_strings or show_trajectories) else 0.92, zorder=0)

    # Subtle metric range rings every 20 m
    for r in (20, 40, 60, 80):
        th = np.linspace(-math.pi * 0.45, math.pi * 0.45, 60)
        ax.plot(r * np.sin(th), r * np.cos(th), color="#33415c", lw=0.6, ls=":", alpha=0.55, zorder=1)
        ax.text(r * math.sin(0.32), r * math.cos(0.32), f"{r}m", color="#5d6b85", fontsize=6.5, zorder=1)

    # Ego history trail
    if frame.ego_history_xy is not None and len(frame.ego_history_xy) >= 2:
        hx, hy = _ego_to_plot(frame.ego_history_xy)
        ax.plot(hx, hy, color="#8ecae6", lw=2.0, ls="-", alpha=0.75, zorder=6)

    # Optional real future ego ground-truth trajectory (on real Tanit clips!)
    if future_ego_xy is not None and len(future_ego_xy) >= 2:
        fx, fy = _ego_to_plot(future_ego_xy)
        ax.plot(fx, fy, color="#ffffff", lw=2.4, ls="--", alpha=0.9, zorder=15, label="Real Future Ego")

    # Optional U(1) Driving-Direction Gauge Field Quivers
    if show_gauge and out is not None and out.dense_gauge_field is not None:
        g = out.dense_gauge_field
        X, Y = grid.centers_xy()
        step = 10
        xs, ys = X[::step, ::step], Y[::step, ::step]
        gx, gy = g[0, ::step, ::step], g[1, ::step, ::step]
        drv = out.dense_drivable_completed[::step, ::step] if out.dense_drivable_completed is not None else frame.probs[1, ::step, ::step]
        m = drv > 0.25
        if m.any():
            # plot_x = -y, plot_y = x -> quiver (u=-gy, v=gx)
            ax.quiver(-ys[m], xs[m], -gy[m], gx[m], color="#4cc9f0", scale=26, width=0.004, alpha=0.75, zorder=4)

    if out is not None:
        hyp = out.map_hypothesis

        # Optional secondary hypotheses (ghosted to visualize String Path Integral uncertainty!)
        if show_alt_hypotheses and len(out.hypotheses) > 1:
            for alt in out.hypotheses[1:]:
                for st in alt.strings:
                    if st.kind in (StringKind.CENTERLINE_OBSERVED, StringKind.CENTERLINE_IMAGINED, StringKind.ROUNDABOUT_RING):
                        px, py = _ego_to_plot(st.samples)
                        ax.plot(px, py, color="#a0b0d0", lw=1.0, ls=":", alpha=0.28, zorder=4)

        # Extracted smooth B-spline road strings
        if show_strings:
            for st in hyp.strings:
                pts = np.vstack([st.samples, st.samples[:1]]) if st.is_closed else st.samples
                px, py = _ego_to_plot(pts)
                if st.kind in (StringKind.BOUNDARY_LEFT, StringKind.BOUNDARY_RIGHT):
                    ax.plot(px, py, color=COL_BOUND, lw=1.6, alpha=0.85, zorder=7)
                elif st.kind == StringKind.CROSSWALK:
                    ax.plot(px, py, color=COL_CW, lw=5.5, alpha=0.65, solid_capstyle="butt", zorder=7)
                elif st.kind == StringKind.ROUNDABOUT_RING:
                    ax.plot(px, py, color=COL_RING, lw=4.5, alpha=0.25, zorder=8)
                    ax.plot(px, py, color=COL_RING, lw=2.3, alpha=0.98, zorder=9)
                elif st.kind == StringKind.CENTERLINE_IMAGINED:
                    ax.plot(px, py, color=COL_IMAG, lw=4.0, alpha=0.22, zorder=8)
                    ax.plot(px, py, color=COL_IMAG, lw=1.9, ls="--", alpha=0.95, zorder=9)
                else:
                    ax.plot(px, py, color=COL_OBS, lw=3.8, alpha=0.20, zorder=8)
                    ax.plot(px, py, color=COL_OBS, lw=1.9, alpha=0.95, zorder=9)
                # Tiny midpoint direction chevron on lane centerlines
                if st.kind in (StringKind.CENTERLINE_OBSERVED, StringKind.CENTERLINE_IMAGINED, StringKind.ROUNDABOUT_RING):
                    mi = len(st.samples) // 2
                    p0 = st.samples[mi]
                    p1 = p0 + 2.4 * st.tangents[mi]
                    x0, y0 = _ego_to_plot(p0)
                    x1, y1 = _ego_to_plot(p1)
                    ax.annotate(
                        "", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color="#ffffff", lw=0.9, mutation_scale=7),
                        zorder=10,
                    )

        # Navigation Links (Successors, Splits, Merges, Turns, Roundabout Couplings, Lane Changes)
        if show_links:
            by_id = {s.string_id: s for s in hyp.strings}
            for lk in hyp.nav_links:
                if lk.src_id not in by_id or lk.dst_id not in by_id:
                    continue
                si, sj = by_id[lk.src_id], by_id[lk.dst_id]
                if lk.kind in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE):
                    p0 = si.samples[len(si.samples) // 2]
                    p1 = sj.samples[len(sj.samples) // 2]
                    x0, y0 = _ego_to_plot(p0)
                    x1, y1 = _ego_to_plot(p1)
                    ax.plot([x0, x1], [y0, y1], color=COL_LAT, lw=0.9, ls=":", alpha=0.55, zorder=10)
                elif lk.connector_points is not None and len(lk.connector_points) >= 2:
                    px, py = _ego_to_plot(lk.connector_points)
                    ax.plot(px, py, color=COL_LINK, lw=1.5, alpha=0.78, zorder=11)
                else:
                    x0, y0 = _ego_to_plot(si.samples[-1])
                    x1, y1 = _ego_to_plot(sj.samples[0])
                    ax.plot([x0, x1], [y0, y1], color=COL_LINK, lw=1.2, alpha=0.65, zorder=11)

        # Cobordism String-Interaction Vertices
        if show_vertices:
            for v in hyp.vertices:
                if v.kind == InteractionVertexKind.CYLINDER:
                    continue
                vc = VERTEX_COLORS.get(v.kind, "#ff9f1c")
                vx, vy = _ego_to_plot(v.center)
                ax.add_patch(Circle((vx, vy), radius=min(v.radius, 14.0), facecolor=vc, edgecolor=vc, alpha=0.12, lw=1.4, ls="--", zorder=12))
                short = {
                    InteractionVertexKind.ROUNDABOUT_RING: "S1 ROUNDABOUT",
                    InteractionVertexKind.SPLIT_PANTS: "SPLIT PANTS",
                    InteractionVertexKind.MERGE_PANTS: "MERGE PANTS",
                    InteractionVertexKind.FOUR_WAY_INTERSECTION: "4-WAY X",
                    InteractionVertexKind.T_INTERSECTION: "T-JUNCTION",
                    InteractionVertexKind.Y_JUNCTION: "Y-FORK",
                }.get(v.kind, v.kind.value.upper())
                ax.text(
                    vx, vy + min(v.radius, 10.0) + 1.5, f"{short} ({v.confidence:.2f})",
                    color=vc, fontsize=6.5, fontweight="bold", ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#0b0e14", edgecolor=vc, alpha=0.82, lw=0.7),
                    zorder=16,
                )

        # Road Arrows
        if show_arrows:
            for ar in hyp.arrows:
                p0 = ar.position - 1.2 * ar.direction
                p1 = ar.position + 1.8 * ar.direction
                x0, y0 = _ego_to_plot(p0)
                x1, y1 = _ego_to_plot(p1)
                col = "#c9d4ea" if ar.is_augmented else COL_ARR
                ax.annotate(
                    "", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=10),
                    zorder=14,
                )

        # 5-Mode Optimal Trajectories (with Drift rotated car ghosts!)
        if show_trajectories and hyp.trajectories:
            for mode in ("safety", "eco", "comfort", "racing", "drift"):
                traj = hyp.trajectories.get(mode)
                if traj is None or len(traj.points) < 2:
                    continue
                px, py = _ego_to_plot(traj.points)
                col = TRAJ_COLORS[mode]
                lw = 2.8 if mode in ("racing", "drift", "comfort") else 1.5
                ls = "--" if mode == "eco" else ("-." if mode == "safety" else "-")
                ax.plot(px, py, color=col, lw=lw + 2.2, alpha=0.18, zorder=16)
                ax.plot(px, py, color=col, lw=lw, ls=ls, alpha=0.95, zorder=17, label=mode.upper())
                # For DRIFT mode, draw chassis silhouettes at high-slip corners so sideslip beta is visibly crystal-clear!
                if mode == "drift":
                    slip_deg = np.abs(np.degrees(traj.slip_angles))
                    high_slip = np.where(slip_deg > 8.0)[0]
                    pick = high_slip[::max(1, len(high_slip) // 4)][:4] if len(high_slip) > 0 else [len(traj.points) // 3, 2 * len(traj.points) // 3]
                    for idx_c in pick:
                        _draw_car_box(
                            ax,
                            float(traj.points[idx_c, 0]),
                            float(traj.points[idx_c, 1]),
                            float(traj.headings[idx_c]),
                            color=TRAJ_COLORS["drift"],
                            alpha=0.65,
                            scale=0.85,
                            zorder=18,
                        )

    # Ego vehicle marker at (0, 0) heading +x (0 rad)
    _draw_car_box(ax, 0.0, 0.0, 0.0, color="#ffffff", alpha=0.96, scale=1.0, zorder=22)

    ax.set_xlim(-grid.y_half, grid.y_half)
    ax.set_ylim(grid.x_min, grid.x_max)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(1.1)

    if title:
        ax.set_title(title, color=FG, fontsize=10.5, fontweight="bold", pad=6)
    if subtitle:
        ax.text(
            0.02, 0.015, subtitle, transform=ax.transAxes, color="#d0daf0", fontsize=7.2,
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0b0e14", edgecolor=BORDER, alpha=0.88, lw=0.7),
            zorder=25,
        )


def render_paradigm_comparison(
    frame: TanitMapFrame,
    out_algo: RoadExtractionOutput,
    out_ai: RoadExtractionOutput,
    out_hybrid: RoadExtractionOutput,
    scenario_title: str,
    save_path: str,
    future_ego_xy: np.ndarray | None = None,
) -> None:
    """Render a publication-grade 4-panel comparison across Input, Algo-STRF, AI-StringFormer, and Hybrid-STRF."""
    fig, axes = plt.subplots(1, 4, figsize=(19.2, 8.6), dpi=140, facecolor=BG)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.06, wspace=0.06)

    fig.suptitle(
        f"TanitString Road Extraction — {scenario_title}",
        color=FG, fontsize=16, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.915,
        "Inference Input: TanitMapping blend_v2 BEV Semantic Map + Ego Motion ONLY  |  Cyan: Observed Strings  ·  Magenta Dashed: Imagined Unmarked Lanes  ·  Gold: Closed S1 Roundabout  ·  Green: Nav Links",
        color=MUTED, fontsize=9.5, ha="center",
    )

    render_bev_panel(
        axes[0], frame, out=None,
        title="Input: TanitMap (blend_v2) + Ego Motion",
        subtitle=f"v={frame.velocity_mps:.1f} m/s  |  cov={frame.coverage.mean()*100:.0f}%",
        show_background_probs=True, show_strings=False, show_links=False, show_vertices=False, show_arrows=False,
        future_ego_xy=future_ego_xy,
    )
    for ax, out, name in [
        (axes[1], out_algo, "System A: TanitAlgo-STRF (Algorithmic)"),
        (axes[2], out_ai, "System B: TanitAI-StringFormer (Neural)"),
        (axes[3], out_hybrid, "System C: TanitHybrid-STRF (Unified)"),
    ]:
        h = out.map_hypothesis
        s = h.strf_summary
        sub = (
            f"Strings: {s.n_open_strings} open, {s.n_closed_strings} S1  |  Links: {len(h.nav_links)}\n"
            f"Betti=(b0:{s.betti_0}, b1:{s.betti_1})  chi={s.euler_characteristic}  Braid={s.braid_complexity}\n"
            f"Obs/Aug: {s.observable_fraction*100:.0f}%/{s.augmented_fraction*100:.0f}%  |  {out.latency_ms:.1f} ms"
        )
        render_bev_panel(
            ax, frame, out=out, title=name, subtitle=sub,
            show_strings=True, show_links=True, show_vertices=True, show_arrows=True,
            show_alt_hypotheses=True, future_ego_xy=future_ego_xy,
        )

    fig.savefig(save_path, facecolor=BG, dpi=140)
    plt.close(fig)


def render_strf_diagnostic_board(
    frame: TanitMapFrame,
    out_hybrid: RoadExtractionOutput,
    scenario_title: str,
    save_path: str,
) -> None:
    """Render a 4-panel String-Theoretic Diagnostic + 5-Mode Trajectory Suite Board (1920x1080)."""
    fig = plt.figure(figsize=(19.2, 10.8), dpi=120, facecolor=BG)
    gs = fig.add_gridspec(2, 4, height_ratios=[3.6, 1.3], left=0.025, right=0.98, top=0.89, bottom=0.06, wspace=0.08, hspace=0.18)

    fig.suptitle(f"TanitHybrid-STRF Deep String-Theoretic & Trajectory Suite — {scenario_title}", color=FG, fontsize=16, fontweight="bold", y=0.96)
    fig.text(
        0.5, 0.92,
        "Polyakov-Willmore Worldsheet Potential  ·  U(1) Gauge Flow  ·  Cobordism Vertices & Multi-Hypothesis Path Integral  ·  Comfort / Racing / Pacejka Drift / Safety / Eco",
        color=MUTED, fontsize=9.8, ha="center",
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[0, 3])

    render_bev_panel(
        ax1, frame, out=out_hybrid, title="1. TanitMap Input + Epistemic Imagination",
        subtitle="Completed drivable + occlusion uncertainty", show_background_probs=True,
        show_strings=False, show_links=False, show_vertices=False, show_arrows=False,
    )
    if out_hybrid.dense_epistemic_unc is not None:
        ext = [-frame.grid.y_half, frame.grid.y_half, frame.grid.x_min, frame.grid.x_max]
        ax1.imshow(out_hybrid.dense_epistemic_unc[:, ::-1], origin="lower", extent=ext, cmap="plasma", alpha=0.38, zorder=3)

    render_bev_panel(
        ax2, frame, out=out_hybrid, title="2. Polyakov Potential V_map + U(1) Gauge Field",
        subtitle="Riemannian valleys + flow arrows A(x,y)",
        show_potential=True, show_gauge=True, show_strings=False, show_links=False, show_vertices=False, show_arrows=False,
    )

    h = out_hybrid.map_hypothesis
    s = h.strf_summary
    render_bev_panel(
        ax3, frame, out=out_hybrid, title="3. String Worldsheet + Cobordism Topology",
        subtitle=f"Action S={h.worldsheet_action:.2f}  |  Betti=({s.betti_0},{s.betti_1})  |  Split:{s.n_split_pants} Merge:{s.n_merge_pants} Cross:{s.n_crossings}",
        show_strings=True, show_links=True, show_vertices=True, show_arrows=True, show_alt_hypotheses=True,
    )

    render_bev_panel(
        ax4, frame, out=out_hybrid, title="4. 5-Mode Optimal Trajectory Hypotheses",
        subtitle="Comfort (Cyan) · Racing (Red) · Drift (Gold+Chassis) · Safety · Eco",
        show_strings=True, show_links=False, show_vertices=False, show_arrows=False, show_trajectories=True,
    )
    ax4.legend(loc="upper right", fontsize=7.0, facecolor="#0b0e14", edgecolor=BORDER, labelcolor=FG)

    # Bottom row: Telemetry strips (Speed profile, Lateral Accel, Drift Slip Angle & Counter-steer, Gibbs Hypotheses)
    trajs = h.trajectories
    ax_v = fig.add_subplot(gs[1, 0])
    ax_a = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])
    ax_g = fig.add_subplot(gs[1, 3])

    for a_sub in (ax_v, ax_a, ax_d, ax_g):
        a_sub.set_facecolor(PANEL)
        a_sub.tick_params(colors=MUTED, labelsize=7.5)
        for sp in a_sub.spines.values():
            sp.set_edgecolor(BORDER)

    for mode in ("comfort", "racing", "drift", "safety", "eco"):
        tr = trajs.get(mode)
        if tr is None:
            continue
        s_arc = np.linspace(0, 1, len(tr.velocities)) * max(float(np.linalg.norm(np.diff(tr.points, axis=0), axis=-1).sum()), 1.0)
        ax_v.plot(s_arc, tr.velocities, color=TRAJ_COLORS[mode], lw=1.8, label=mode)
        ax_a.plot(s_arc, tr.lat_accel, color=TRAJ_COLORS[mode], lw=1.8, label=mode)
    ax_v.set_title("Speed Profile v(s) [m/s]", color=FG, fontsize=8.8, fontweight="bold")
    ax_a.set_title("Lateral Acceleration a_lat(s) [m/s²]", color=FG, fontsize=8.8, fontweight="bold")
    ax_a.axhline(1.8, color="#38e8ff", ls=":", lw=0.9, alpha=0.6)
    ax_a.axhline(-1.8, color="#38e8ff", ls=":", lw=0.9, alpha=0.6)

    if "drift" in trajs:
        tr = trajs["drift"]
        s_arc = np.linspace(0, 1, len(tr.slip_angles)) * max(float(np.linalg.norm(np.diff(tr.points, axis=0), axis=-1).sum()), 1.0)
        ax_d.plot(s_arc, np.degrees(tr.slip_angles), color="#ffb703", lw=2.0, label="Sideslip β [deg]")
        ax_d.plot(s_arc, np.degrees(tr.steering_angles), color="#ff595e", lw=1.7, ls="--", label="Counter-steer δ [deg]")
        ax_d.axhline(0, color=MUTED, lw=0.7)
        ax_d.legend(loc="upper right", fontsize=6.8, facecolor=BG, edgecolor=BORDER, labelcolor=FG)
    ax_d.set_title("Pacejka Drift Equilibrium (β vs Counter-Steer δ)", color=FG, fontsize=8.8, fontweight="bold")

    # Gibbs Multi-Hypothesis Posterior + Top Environment Tags
    labels = [f"H{hp.hypothesis_id}: {hp.description[:18]}" for hp in out_hybrid.hypotheses]
    weights = [hp.posterior_weight for hp in out_hybrid.hypotheses]
    y_pos = np.arange(len(labels))
    ax_g.barh(y_pos, weights, color=["#00e5ff", "#ff6ef7", "#ffd166"][: len(labels)], height=0.55)
    ax_g.set_yticks(y_pos)
    ax_g.set_yticklabels(labels, color=FG, fontsize=7.2)
    ax_g.set_xlim(0, 1.05)
    ax_g.invert_yaxis()
    ax_g.set_title("String Path Integral Gibbs Weights w_k", color=FG, fontsize=8.8, fontweight="bold")
    for i, w in enumerate(weights):
        ax_g.text(w + 0.02, i, f"{w*100:.1f}%", color=FG, fontsize=7.5, va="center")

    fig.savefig(save_path, facecolor=BG, dpi=120)
    plt.close(fig)
