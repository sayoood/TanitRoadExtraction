"""Rich High-Quality Scenario & Real-Tanit Rollout Video Renderer + Interactive HTML Builder (Colab)."""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Polygon

sys.path.insert(0, "/content/tanit_roadext/repo")

from tanitroad.ai.inference import TanitAIExtractor
from tanitroad.ai.model import StringFormerConfig, TanitStringFormer
from tanitroad.algo.extractor import TanitAlgoExtractor
from tanitroad.hybrid.extractor import TanitHybridExtractor
from tanitroad.viz.dashboard import build_interactive_dashboard
from tanitroad.viz.render_scene import (
    BG, BORDER, FG, MUTED, PANEL, TRAJ_COLORS,
    _draw_car_box, _ego_to_plot, render_bev_panel,
    render_paradigm_comparison, render_strf_diagnostic_board,
)

WORK = Path("/content/tanit_roadext")
EV_DIR = WORK / "evidence"
MEDIA_DIR = EV_DIR / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR = EV_DIR / "renders"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def _fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def _render_scenario_showcase_video(showcases: dict, out_mp4: Path, fps: int = 20) -> None:
    """Video 1: Multi-situation animated showcase cycling through Roundabout, 4-Way, Split, Merge, Unmarked, Hairpin."""
    order = [
        ("roundabout", "Situation 1: Multi-Lane Roundabout (Closed S1 String & Betti-1 Cycle)"),
        ("four_way", "Situation 2: 4-Way Urban Intersection (Crosswalks, Arrows & Turning Links)"),
        ("highway_split", "Situation 3: Highway Divergence (Split-Pants Cobordism Y_1->2 & Gore)"),
        ("highway_merge", "Situation 4: Highway Convergence (Merge-Pants Cobordism Y_2->1)"),
        ("unmarked_occluded", "Situation 5: Unmarked & Heavily Occluded S-Curve (Imagination Rescue)"),
        ("pittsburgh_real_hd", "Situation 6: Unseen Cross-City Real nuPlan HD Map (Pittsburgh Hazelwood)"),
    ]
    writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=8)
    try:
        for key, title in order:
            if key not in showcases:
                continue
            sc = showcases[key]
            fr = sc["frame"]
            out_a, out_n, out_h = sc["algo"], sc["ai"], sc["hybrid"]
            n_frames = fps * 3  # 3 seconds per scenario with progressive layer reveal + animated trajectory probe
            for fi in range(n_frames):
                u = fi / max(n_frames - 1, 1)
                fig, axes = plt.subplots(1, 4, figsize=(16.0, 7.6), dpi=100, facecolor=BG)
                fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.06, wspace=0.06)
                fig.suptitle(f"TanitString Multi-Version Comparison — {title}", color=FG, fontsize=13.5, fontweight="bold", y=0.95)
                stage_txt = (
                    "Stage 1: TanitMap blend_v2 + Observed Strings" if u < 0.30
                    else ("Stage 2: + Cobordism Vertices, Nav Links & Imagined Lanes" if u < 0.62
                          else "Stage 3: + 5-Mode Optimal Trajectories (Comfort / Racing / Drift)")
                )
                fig.text(0.5, 0.90, stage_txt, color="#00e5ff", fontsize=9.8, ha="center", fontweight="bold")

                show_links = u >= 0.28
                show_verts = u >= 0.35
                show_trajs = u >= 0.60

                render_bev_panel(axes[0], fr, None, title="Input: TanitMap (blend_v2)", subtitle=f"v={fr.velocity_mps:.1f} m/s", show_strings=False, show_links=False, show_vertices=False, show_arrows=False)
                for ax, out, lbl in [
                    (axes[1], out_a, "System A: Algo-STRF"),
                    (axes[2], out_n, "System B: AI-StringFormer"),
                    (axes[3], out_h, "System C: Hybrid-STRF"),
                ]:
                    h = out.map_hypothesis
                    s = h.strf_summary
                    render_bev_panel(
                        ax, fr, out, title=lbl,
                        subtitle=f"Open:{s.n_open_strings} S1:{s.n_closed_strings} Links:{len(h.nav_links)} | {out.latency_ms:.0f}ms",
                        show_strings=True, show_links=show_links, show_vertices=show_verts,
                        show_arrows=show_links, show_trajectories=show_trajs,
                    )
                    # Animate moving vehicle pulse along racing/comfort trajectory in Stage 3
                    if show_trajs and "racing" in h.trajectories:
                        tr = h.trajectories["racing"]
                        t_idx = int(((u - 0.60) / 0.40) * (len(tr.points) - 1))
                        t_idx = min(max(t_idx, 0), len(tr.points) - 1)
                        _draw_car_box(ax, float(tr.points[t_idx, 0]), float(tr.points[t_idx, 1]), float(tr.headings[t_idx]), color="#ff3b6b", alpha=0.9, scale=0.9, zorder=24)

                writer.append_data(_fig_to_rgb(fig))
                plt.close(fig)
    finally:
        writer.close()
    print(f"Saved Video 1 -> {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


def _render_trajectories_cinema_video(showcases: dict, out_mp4: Path, fps: int = 24) -> None:
    """Video 2: Simultaneous Animated Race: ISO Comfort vs Heilmeier Racing vs Pacejka Counter-Steer Drift!"""
    sc = showcases.get("drift_hairpin") or showcases.get("roundabout")
    if sc is None:
        return
    fr = sc["frame"]
    out_h = sc["hybrid"]
    trajs = out_h.map_hypothesis.trajectories
    if not all(k in trajs for k in ("comfort", "racing", "drift")):
        return

    t_max = max(float(trajs[k].timestamps[-1]) for k in ("comfort", "racing", "drift"))
    n_frames = int(fps * 7.5)
    writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=8)

    try:
        for fi in range(n_frames):
            sim_t = (fi / max(n_frames - 1, 1)) * t_max
            fig = plt.figure(figsize=(16.0, 9.0), dpi=100, facecolor=BG)
            gs = fig.add_gridspec(3, 3, width_ratios=[1.1, 1.1, 1.2], left=0.03, right=0.97, top=0.87, bottom=0.07, wspace=0.14, hspace=0.34)
            fig.suptitle("TanitHybrid-STRF — Multi-Objective Physical Trajectory Hypotheses (Live Dynamics)", color=FG, fontsize=14.5, fontweight="bold", y=0.95)
            fig.text(0.5, 0.905, f"Simultaneous Time t = {sim_t:4.2f} s  |  ISO 2631 Comfort (Cyan) vs Heilmeier QP Racing (Red) vs Pacejka Counter-Steer Drift (Gold)", color=MUTED, fontsize=9.8, ha="center")

            ax_main = fig.add_subplot(gs[:, :2])
            render_bev_panel(
                ax_main, fr, out_h,
                title="Extracted C2 Cubic B-Spline Manifold + Simultaneous Vehicle Dynamics",
                subtitle="Gold chassis rotates into counter-steer slip angle β while red racing car clips late apex",
                show_strings=True, show_links=False, show_vertices=False, show_arrows=False, show_trajectories=True,
            )

            # Interpolate each vehicle's exact physical pose at sim_t
            cur_stats = {}
            for mode in ("comfort", "racing", "drift"):
                tr = trajs[mode]
                ts = tr.timestamps
                idx = int(np.searchsorted(ts, min(sim_t, ts[-1])))
                idx = min(max(idx, 0), len(ts) - 1)
                _draw_car_box(
                    ax_main,
                    float(tr.points[idx, 0]),
                    float(tr.points[idx, 1]),
                    float(tr.headings[idx]),
                    color=TRAJ_COLORS[mode],
                    alpha=0.96,
                    scale=1.15,
                    zorder=25,
                )
                # Velocity course arrow for DRIFT so heading vs velocity angle beta pops visually!
                if mode == "drift" and abs(np.degrees(tr.slip_angles[idx])) > 5.0:
                    p0 = tr.points[idx]
                    chi = float(tr.path_tangents[idx])
                    p1 = p0 + 7.0 * np.array([math.cos(chi), math.sin(chi)])
                    x0, y0 = _ego_to_plot(p0)
                    x1, y1 = _ego_to_plot(p1)
                    ax_main.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#ffffff", lw=1.8), zorder=27)
                cur_stats[mode] = {
                    "v": float(tr.velocities[idx]),
                    "alat": float(tr.lat_accel[idx]),
                    "beta": float(np.degrees(tr.slip_angles[idx])),
                    "delta": float(np.degrees(tr.steering_angles[idx])),
                    "done": sim_t >= ts[-1],
                }

            # Right column live telemetry plots with moving cursor
            ax_v = fig.add_subplot(gs[0, 2])
            ax_a = fig.add_subplot(gs[1, 2])
            ax_b = fig.add_subplot(gs[2, 2])
            for ax_s in (ax_v, ax_a, ax_b):
                ax_s.set_facecolor(PANEL)
                ax_s.tick_params(colors=MUTED, labelsize=8)
                for sp in ax_s.spines.values():
                    sp.set_edgecolor(BORDER)
                ax_s.axvline(sim_t, color="#ffffff", lw=1.0, ls=":", alpha=0.8)

            for mode in ("comfort", "racing", "drift"):
                tr = trajs[mode]
                ax_v.plot(tr.timestamps, tr.velocities, color=TRAJ_COLORS[mode], lw=2.0, label=f"{mode.upper()} ({cur_stats[mode]['v']:.1f} m/s)")
                ax_a.plot(tr.timestamps, tr.lat_accel, color=TRAJ_COLORS[mode], lw=2.0, label=f"{mode.upper()} ({cur_stats[mode]['alat']:.1f} m/s²)")

            tr_d = trajs["drift"]
            ax_b.plot(tr_d.timestamps, np.degrees(tr_d.slip_angles), color="#ffb703", lw=2.2, label=f"Sideslip β = {cur_stats['drift']['beta']:+.1f}°")
            ax_b.plot(tr_d.timestamps, np.degrees(tr_d.steering_angles), color="#ff595e", lw=1.9, ls="--", label=f"Counter-steer δ = {cur_stats['drift']['delta']:+.1f}°")
            ax_b.axhline(0, color=MUTED, lw=0.7)

            ax_v.set_title("Speed v(t) [m/s]", color=FG, fontsize=9.5, fontweight="bold")
            ax_a.set_title("Lateral Acceleration a_lat(t) [m/s²]", color=FG, fontsize=9.5, fontweight="bold")
            ax_b.set_title("Pacejka Drift: Sideslip β vs Counter-Steer δ [deg]", color=FG, fontsize=9.5, fontweight="bold")
            for ax_s in (ax_v, ax_a, ax_b):
                ax_s.legend(loc="upper right", fontsize=7.5, facecolor=BG, edgecolor=BORDER, labelcolor=FG)

            writer.append_data(_fig_to_rgb(fig))
            plt.close(fig)
    finally:
        writer.close()
    print(f"Saved Video 2 -> {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


def _render_real_tanit_rollout_video(out_mp4: Path, fps: int = 8) -> None:
    """Video 3: Real-World Temporal Rollout on Real TanitMapping Clips (Roundabout + Intersection)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(str(WORK / "runs" / "stringformer_full.pt"), map_location="cpu", weights_only=False)
    model = TanitStringFormer(StringFormerConfig(**sd["cfg"]))
    model.load_state_dict(sd["ema"])
    ai_ext = TanitAIExtractor(model, device=device, plan_trajectories=True)
    algo_ext = TanitAlgoExtractor(n_hypotheses=2, plan_trajectories=True)
    hyb_ext = TanitHybridExtractor(ai_ext, algo_extractor=TanitAlgoExtractor(n_hypotheses=2, plan_trajectories=False), plan_trajectories=True)

    with open(WORK / "data" / "packed_dataset" / "real_tanit_clips.pkl", "rb") as f:
        real_clips = pickle.load(f)

    # Pick 1 real roundabout clip + 1 real intersection clip
    chosen = []
    for tag in ("roundabout", "intersection"):
        for c in real_clips:
            if tag in c["meta"]["tags"] and len(c["frames"]) >= 12:
                chosen.append((tag, c))
                break

    writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=8)
    try:
        for tag, clip in chosen:
            sha = clip["meta"]["sha12"]
            for idx, item in enumerate(clip["frames"][2:18]):
                fr = item["frame"]
                fut = item["future_ego_xy"]
                out_a = algo_ext.extract(fr)
                out_n = ai_ext.extract(fr)
                out_h = hyb_ext.extract(fr)

                fig, axes = plt.subplots(1, 4, figsize=(16.0, 7.6), dpi=100, facecolor=BG)
                fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.06, wspace=0.06)
                fig.suptitle(
                    f"REAL TanitMapping Deployment Rollout — {tag.upper()} (clip {sha}, t={fr.timestamp_s:.1f}s)",
                    color=FG, fontsize=13.5, fontweight="bold", y=0.95,
                )
                fig.text(
                    0.5, 0.90,
                    "Input: Real TanitMap BEV + Real Ego Motion ONLY  |  White Dashed Line = Actual Future Human Ego Path (Self-Supervised Ground Truth)",
                    color=MUTED, fontsize=9.2, ha="center",
                )
                render_bev_panel(axes[0], fr, None, title="Real TanitMap BEV + Ego Motion", subtitle=f"v={fr.velocity_mps:.1f} m/s", show_strings=False, show_links=False, show_vertices=False, show_arrows=False, future_ego_xy=fut)
                render_bev_panel(axes[1], fr, out_a, title="System A: Algo-STRF", subtitle=f"{out_a.latency_ms:.0f} ms", future_ego_xy=fut)
                render_bev_panel(axes[2], fr, out_n, title="System B: AI-StringFormer", subtitle=f"{out_n.latency_ms:.0f} ms", future_ego_xy=fut)
                render_bev_panel(axes[3], fr, out_h, title="System C: Hybrid-STRF (+Trajectories)", subtitle=f"{out_h.latency_ms:.0f} ms", show_trajectories=True, future_ego_xy=fut)
                writer.append_data(_fig_to_rgb(fig))
                plt.close(fig)
    finally:
        writer.close()
    print(f"Saved Video 3 -> {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


def main() -> None:
    t0 = time.time()
    with open(EV_DIR / "showcase_scenarios.pkl", "rb") as f:
        showcases = pickle.load(f)
    benchmarks = json.loads((EV_DIR / "benchmark_results.json").read_text())

    # 1. Static High-Res Multi-Version Renders & STRF Diagnostic Boards
    for name, sc in showcases.items():
        title = name.replace("_", " ").title()
        render_paradigm_comparison(
            sc["frame"], sc["algo"], sc["ai"], sc["hybrid"],
            scenario_title=title,
            save_path=str(IMG_DIR / f"compare_{name}.png"),
            future_ego_xy=sc.get("future_ego_xy"),
        )
        render_strf_diagnostic_board(
            sc["frame"], sc["hybrid"],
            scenario_title=title,
            save_path=str(IMG_DIR / f"strf_board_{name}.png"),
        )
    print(f"Saved {len(showcases)*2} high-res render boards -> {IMG_DIR}", flush=True)

    # 2. Interactive HTML5 Studio Dashboard
    dash_path = build_interactive_dashboard(showcases, benchmarks, EV_DIR / "tanitroad_explorer.html")
    print(f"Saved Interactive HTML5 Studio -> {dash_path} ({dash_path.stat().st_size/1e3:.0f} KB)", flush=True)

    # 3. Three Rich Rendered Videos
    _render_scenario_showcase_video(showcases, MEDIA_DIR / "tanitroad_scenarios_showcase.mp4", fps=20)
    _render_trajectories_cinema_video(showcases, MEDIA_DIR / "tanitroad_trajectories_cinema.mp4", fps=24)
    _render_real_tanit_rollout_video(MEDIA_DIR / "tanitroad_real_tanit_rollout.mp4", fps=8)

    print(f"ALL_VIDEOS_AND_VIZ_COMPLETE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
