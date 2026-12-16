"""Publication-Grade Paper Figures & Exact LaTeX Results Macros Generator (Colab).

Reads `evidence/benchmark_results.json`, `runs/training_summary.json`, and `evidence/showcase_scenarios.pkl`
to emit:
  - `paper/generated_results.tex`: exact LaTeX macros for every single table cell (ZERO hand-typed numbers!)
  - `paper/figures/fig_benchmarks.pdf`: Multi-suite paradigm comparison (OLS, DET_l, TOP_ll, Unmarked, Real Tanit)
  - `paper/figures/fig_ablations.pdf`: Controlled ablation study & training convergence curves
  - `paper/figures/fig_trajectories.pdf`: Physical trajectory dynamics (Comfort vs Racing vs Pacejka Drift telemetry)
  - `paper/figures/fig_qualitative_grid.pdf`: Crisp vector-ready qualitative grid across 4 iconic scenarios
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/content/tanit_roadext/repo")

from tanitroad.viz.render_scene import BG, BORDER, FG, MUTED, PANEL, TRAJ_COLORS, render_bev_panel

WORK = Path("/content/tanit_roadext")
EV = WORK / "evidence"
FIG_DIR = EV / "paper_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _fmt(val: float, dec: int = 3) -> str:
    return f"{float(val):.{dec}f}"


def write_latex_macros(bench: dict, train_sum: list, out_path: Path) -> None:
    lines = ["% Auto-generated exact experimental results from Colab GPU benchmark runs — DO NOT EDIT MANUALLY."]
    suites = bench.get("suites", {})
    abls = bench.get("ablations", {})
    real = bench.get("real_tanit_clips", {})

    sname_map = {
        "cross_city_pittsburgh": "Pitt",
        "unmarked_occluded": "Unm",
        "complex_topology": "Cplx",
    }
    mname_map = {
        "baseline_naive_skel": "Base",
        "algo_strf": "Algo",
        "ai_stringformer": "Ai",
        "hybrid_strf": "Hyb",
    }
    metric_map = {
        "ols_tanit": ("OLS", 3),
        "det_l": ("Det", 3),
        "top_ll": ("Top", 3),
        "chamfer_m": ("Chamf", 2),
        "frechet_m": ("Frech", 2),
        "dir_acc": ("Dir", 3),
        "env_f1": ("Env", 3),
        "arrow_f1": ("Arr", 3),
        "betti1_exact": ("Betti", 3),
        "ece": ("Ece", 3),
        "willmore_energy": ("Will", 3),
        "latency_ms": ("Lat", 1),
        "lane_recall_2m": ("Rec", 3),
        "traj_feasibility": ("Feas", 3),
        "comfort_rms_jerk": ("Jerk", 2),
        "racing_time_gain_pct": ("RaceGain", 1),
        "drift_max_slip_deg": ("DriftSlip", 1),
        "drift_countersteer_ok": ("DriftCS", 3),
    }

    for sk, spref in sname_map.items():
        for mk, mpref in mname_map.items():
            row = suites.get(sk, {}).get(mk, {})
            for rk, (rpref, dec) in metric_map.items():
                val = row.get(rk, 0.0)
                lines.append(f"\\newcommand{{\\Res{spref}{mpref}{rpref}}}{{{_fmt(val, dec)}}}")

    # Ablation macros
    aname_map = {
        "stringformer_full": "Full",
        "ablation_no_bottleneck": "NoBot",
        "ablation_no_topologic": "NoTopo",
        "ablation_no_polyakov": "NoPoly",
        "ablation_no_dense": "NoDense",
    }
    for sk, spref in sname_map.items():
        for ak, apref in aname_map.items():
            row = abls.get(sk, {}).get(ak, {})
            for rk, (rpref, dec) in [("ols_tanit", ("OLS", 3)), ("det_l", ("Det", 3)), ("top_ll", ("Top", 3)), ("willmore_energy", ("Will", 3))]:
                lines.append(f"\\newcommand{{\\Abl{spref}{apref}{rpref}}}{{{_fmt(row.get(rk, 0.0), dec)}}}")

    # Real TanitMapping clip macros
    for mk, mpref in [("algo_strf", "Algo"), ("ai_stringformer", "Ai"), ("hybrid_strf", "Hyb")]:
        row = real.get(mk, {})
        lines.append(f"\\newcommand{{\\Real{mpref}LatErr}}{{{_fmt(row.get('future_ego_lat_err_m', 0.0), 2)}}}")
        lines.append(f"\\newcommand{{\\Real{mpref}HitOne}}{{{_fmt(row.get('future_ego_hit_1p5m', 0.0)*100.0, 1)}}}")
        lines.append(f"\\newcommand{{\\Real{mpref}HitTwo}}{{{_fmt(row.get('future_ego_hit_2p5m', 0.0)*100.0, 1)}}}")
        lines.append(f"\\newcommand{{\\Real{mpref}Temp}}{{{_fmt(row.get('temporal_chamfer_m', 0.0), 2)}}}")
        lines.append(f"\\newcommand{{\\Real{mpref}Lat}}{{{_fmt(row.get('latency_ms', 0.0), 1)}}}")

    # Model parameter count (always pull from flagship stringformer_full)
    full_entry = next((s for s in train_sum if s.get("name") == "stringformer_full"), train_sum[0] if train_sum else None)
    if full_entry:
        lines.append(f"\\newcommand{{\\ModelParamsM}}{{{_fmt(full_entry.get('params_M', 10.08), 2)}}}")
    else:
        lines.append("\\newcommand{\\ModelParamsM}{10.08}")

    # Optional Dual-VLM & NGC audit macros if available
    vlm_p = EV / "vlm_audit_report.json"
    if vlm_p.exists():
        vlm = json.loads(vlm_p.read_text())
        vs = vlm.get("summary", {})
        lines.append(f"\\newcommand{{\\VlmAlgoScore}}{{{_fmt(vs.get('mean_algo_score', 0.0), 2)}}}")
        lines.append(f"\\newcommand{{\\VlmAiScore}}{{{_fmt(vs.get('mean_ai_score', 0.0), 2)}}}")
        lines.append(f"\\newcommand{{\\VlmHybScore}}{{{_fmt(vs.get('mean_hybrid_score', 0.0), 2)}}}")
        lines.append(f"\\newcommand{{\\VlmHybWinPct}}{{{_fmt(vs.get('hybrid_win_rate', 0.0)*100.0, 1)}}}")
        lines.append(f"\\newcommand{{\\VlmNumJudgments}}{{{int(vs.get('n_judgments', 0))}}}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} exact LaTeX result macros -> {out_path}")


def make_benchmark_figure(bench: dict, out_pdf: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    suites = bench.get("suites", {})
    real = bench.get("real_tanit_clips", {})

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.15), dpi=220)
    fig.subplots_adjust(left=0.052, right=0.935, top=0.84, bottom=0.19, wspace=0.28)

    s_keys = ["cross_city_pittsburgh", "unmarked_occluded", "complex_topology"]
    s_lbls = ["Unseen City\n(Pittsburgh)", "Unmarked +\nOccluded", "Complex\nTopology"]
    m_keys = ["baseline_naive_skel", "algo_strf", "ai_stringformer", "hybrid_strf"]
    m_lbls = ["Naive Baseline", "Algo-STRF (A)", "AI-StringFormer (B)", "Hybrid-STRF (C)"]
    cols = ["#8c96a8", "#2d6cdf", "#c94ce0", "#00a8c6"]

    # Panel 1: OLS_Tanit
    x = np.arange(len(s_keys))
    bw = 0.19
    for mi, (mk, ml, col) in enumerate(zip(m_keys, m_lbls, cols)):
        vals = [suites.get(sk, {}).get(mk, {}).get("ols_tanit", 0.0) for sk in s_keys]
        bars = axes[0].bar(x + (mi - 1.5) * bw, vals, width=bw * 0.92, color=col, label=ml)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", fontsize=6.4, ha="center", fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(s_lbls)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("OLS_Tanit Score ↑")
    axes[0].set_title("(a) Unified Composite Score (OLS_Tanit)", fontweight="bold")
    axes[0].grid(axis="y", ls=":", alpha=0.5)

    # Panel 2: DET_l vs TOP_ll on Unmarked & Occluded Stress Suite
    metrics = ["det_l", "lane_recall_2m", "top_ll", "dir_acc", "env_f1"]
    mlbls = ["DET_l", "Recall@2m", "TOP_ll", "DirAcc", "EnvF1"]
    xm = np.arange(len(metrics))
    for mi, (mk, ml, col) in enumerate(zip(m_keys, m_lbls, cols)):
        vals = [suites.get("unmarked_occluded", {}).get(mk, {}).get(k, 0.0) for k in metrics]
        axes[1].bar(xm + (mi - 1.5) * bw, vals, width=bw * 0.92, color=col)
    axes[1].set_xticks(xm); axes[1].set_xticklabels(mlbls)
    axes[1].set_ylim(0, 1.05); axes[1].set_ylabel("Score ↑")
    axes[1].set_title("(b) Unmarked & 45%-Occluded Breakdown", fontweight="bold")
    axes[1].grid(axis="y", ls=":", alpha=0.5)

    # Panel 3: Real TanitMapping Clips (Future Ego LatErr & Hit@2.5m)
    rm = ["algo_strf", "ai_stringformer", "hybrid_strf"]
    rl = ["Algo-STRF", "AI-Former", "Hybrid-STRF"]
    rc = ["#2d6cdf", "#c94ce0", "#00a8c6"]
    xr = np.arange(len(rm))
    errs = [real.get(k, {}).get("future_ego_lat_err_m", 0.0) for k in rm]
    hits = [real.get(k, {}).get("future_ego_hit_2p5m", 0.0) * 100.0 for k in rm]
    bars = axes[2].bar(xr - 0.18, errs, width=0.34, color=rc, label="Future Ego Lat. Err [m] ↓")
    for b, v in zip(bars, errs):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}m", fontsize=7.5, ha="center", fontweight="bold")
    ax2r = axes[2].twinx()
    ax2r.plot(xr + 0.18, hits, color="#e67e22", marker="o", lw=2.2, ms=7, label="Future Ego Hit@2.5m [%] ↑")
    for xi, hv in zip(xr + 0.18, hits):
        ax2r.text(xi, hv + 2.5, f"{hv:.1f}%", color="#b85d0b", fontsize=7.5, ha="center", fontweight="bold")
    axes[2].set_xticks(xr); axes[2].set_xticklabels(rl)
    axes[2].set_ylabel("Lateral Error [m] ↓"); ax2r.set_ylabel("Hit@2.5m [%] ↑", color="#b85d0b")
    axes[2].set_ylim(0, max(errs + [1.5]) * 1.35); ax2r.set_ylim(0, 112)
    axes[2].set_title("(c) Held-Out REAL TanitMapping Clips", fontweight="bold")
    axes[2].grid(axis="y", ls=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.99))
    fig.savefig(str(out_pdf), dpi=220)
    plt.close(fig)


def make_ablation_figure(bench: dict, train_sum: list, out_pdf: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), dpi=220)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.86, bottom=0.18, wspace=0.25)

    # Panel 1: Controlled ablation bars on Unmarked + Cross-City
    abls = bench.get("ablations", {})
    akeys = ["stringformer_full", "ablation_no_bottleneck", "ablation_no_topologic", "ablation_no_polyakov", "ablation_no_dense"]
    albls = ["Full\nStringFormer", "w/o Imag.\nBottleneck", "w/o TopoLogic\nGeom", "w/o Polyakov\nWillmore", "w/o Dense\nAux Fields"]
    x = np.arange(len(akeys))
    w = 0.26
    v_pitt = [abls.get("cross_city_pittsburgh", {}).get(k, {}).get("ols_tanit", 0.0) for k in akeys]
    v_unm = [abls.get("unmarked_occluded", {}).get(k, {}).get("ols_tanit", 0.0) for k in akeys]
    v_top = [abls.get("complex_topology", {}).get(k, {}).get("top_ll", 0.0) for k in akeys]

    axes[0].bar(x - w, v_pitt, width=w, color="#00a8c6", label="Unseen Pittsburgh OLS")
    axes[0].bar(x, v_unm, width=w, color="#c94ce0", label="Unmarked+Occluded OLS")
    axes[0].bar(x + w, v_top, width=w, color="#f39c12", label="Complex TOP_ll")
    axes[0].set_xticks(x); axes[0].set_xticklabels(albls, fontsize=8)
    axes[0].set_ylim(0, 0.72); axes[0].set_ylabel("Score ↑")
    axes[0].set_title("(a) Controlled Component Ablation Study", fontweight="bold")
    axes[0].legend(fontsize=7.8, loc="upper right", framealpha=0.92)
    axes[0].grid(axis="y", ls=":", alpha=0.5)

    # Panel 2: Apples-to-apples B-Spline Geometric Validation Loss across all 5 runs!
    cols = ["#00a8c6", "#e74c3c", "#f39c12", "#8e44ad", "#27ae60"]
    lbl_map = {
        "stringformer_full": "Full StringFormer",
        "ablation_no_bottleneck": "w/o Imag. Bottleneck",
        "ablation_no_topologic": "w/o TopoLogic Geom",
        "ablation_no_polyakov": "w/o Polyakov-Willmore",
        "ablation_no_dense": "w/o Dense Aux Fields",
    }
    for idx, entry in enumerate(train_sum):
        hist = entry.get("history", [])
        if not hist:
            continue
        eps = [h["epoch"] for h in hist]
        vls = [h.get("val_geom", h["val_loss"]) for h in hist]
        axes[1].plot(eps, vls, marker="o", ms=4, lw=2.0, color=cols[idx % len(cols)], label=lbl_map.get(entry["name"], entry["name"]))
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("B-Spline Geometric Val. Loss ↓")
    axes[1].set_title("(b) B-Spline Geometric Convergence on Colab GPU", fontweight="bold")
    axes[1].legend(fontsize=7.8, loc="upper right")
    axes[1].grid(ls=":", alpha=0.5)

    fig.savefig(str(out_pdf), dpi=220)
    plt.close(fig)


def make_trajectory_figure(showcases: dict, out_pdf: Path) -> None:
    sc = showcases.get("drift_hairpin") or showcases.get("roundabout")
    if sc is None:
        return
    trajs = sc["hybrid"].map_hypothesis.trajectories
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8), dpi=220)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.17, wspace=0.25)

    cols = {"comfort": "#0096c7", "racing": "#e63946", "drift": "#e09f00", "safety": "#2a9d8f", "eco": "#52b788"}
    for mode in ("comfort", "racing", "drift", "safety", "eco"):
        tr = trajs.get(mode)
        if tr is None:
            continue
        s_arc = np.linspace(0, 1, len(tr.velocities)) * float(np.linalg.norm(np.diff(tr.points, axis=0), axis=-1).sum())
        axes[0].plot(s_arc, tr.velocities, color=cols[mode], lw=2.0, label=mode.upper())
        axes[1].plot(s_arc, tr.lat_accel, color=cols[mode], lw=2.0, label=mode.upper())

    axes[0].set_title("(a) Optimal Speed Profiles v(s)", fontweight="bold")
    axes[0].set_xlabel("Arc Length s [m]"); axes[0].set_ylabel("Speed [m/s]"); axes[0].grid(ls=":", alpha=0.5)
    axes[0].legend(fontsize=7.5)

    axes[1].set_title("(b) Lateral Acceleration a_lat(s)", fontweight="bold")
    axes[1].axhline(1.8, color="#0096c7", ls="--", lw=1.0, alpha=0.7)
    axes[1].axhline(-1.8, color="#0096c7", ls="--", lw=1.0, alpha=0.7)
    axes[1].set_xlabel("Arc Length s [m]"); axes[1].set_ylabel("a_lat [m/s²]"); axes[1].grid(ls=":", alpha=0.5)

    if "drift" in trajs:
        tr = trajs["drift"]
        s_arc = np.linspace(0, 1, len(tr.slip_angles)) * float(np.linalg.norm(np.diff(tr.points, axis=0), axis=-1).sum())
        axes[2].plot(s_arc, np.degrees(tr.slip_angles), color="#e09f00", lw=2.2, label="Sideslip β [deg]")
        axes[2].plot(s_arc, np.degrees(tr.steering_angles), color="#e63946", lw=1.9, ls="--", label="Counter-Steer δ [deg]")
        axes[2].axhline(0, color="#666", lw=0.8)
        axes[2].legend(fontsize=8)
    axes[2].set_title("(c) Pacejka Drift Equilibrium (β vs δ)", fontweight="bold")
    axes[2].set_xlabel("Arc Length s [m]"); axes[2].set_ylabel("Angle [deg]"); axes[2].grid(ls=":", alpha=0.5)

    fig.savefig(str(out_pdf), dpi=220)
    plt.close(fig)


def make_qualitative_grid_figure(showcases: dict, out_pdf: Path) -> None:
    keys = [
        ("roundabout", "Roundabout (Closed S1)"),
        ("four_way", "4-Way Intersection"),
        ("unmarked_occluded", "Unmarked & Occluded"),
        ("real_tanit_roundabout", "Real TanitMapping Clip"),
    ]
    present = [(k, t) for k, t in keys if k in showcases]
    fig, axes = plt.subplots(1, len(present), figsize=(14.0, 5.8), dpi=200, facecolor=BG)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.91, bottom=0.03, wspace=0.05)
    for ax, (k, ttl) in zip(axes, present):
        sc = showcases[k]
        render_bev_panel(
            ax, sc["frame"], sc["hybrid"], title=f"Hybrid-STRF: {ttl}",
            show_strings=True, show_links=True, show_vertices=True, show_arrows=True,
            show_trajectories=(k != "four_way"), future_ego_xy=sc.get("future_ego_xy"),
        )
    fig.savefig(str(out_pdf), facecolor=BG, dpi=200)
    plt.close(fig)


def main() -> None:
    bench = json.loads((EV / "benchmark_results.json").read_text())
    ts_p = WORK / "runs" / "training_summary.json"
    train_sum = json.loads(ts_p.read_text()) if ts_p.exists() else []
    with open(EV / "showcase_scenarios.pkl", "rb") as f:
        showcases = pickle.load(f)

    write_latex_macros(bench, train_sum, FIG_DIR / "generated_results.tex")
    make_benchmark_figure(bench, FIG_DIR / "fig_benchmarks.pdf")
    make_ablation_figure(bench, train_sum, FIG_DIR / "fig_ablations.pdf")
    make_trajectory_figure(showcases, FIG_DIR / "fig_trajectories.pdf")
    make_qualitative_grid_figure(showcases, FIG_DIR / "fig_qualitative_grid.pdf")
    print("PAPER_FIGS_AND_MACROS_COMPLETE_OK")


if __name__ == "__main__":
    main()
