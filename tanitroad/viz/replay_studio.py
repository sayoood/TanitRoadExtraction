"""Interactive HTML5 Replay Studio exporter for TanitString real-time road extraction.

Exports per-frame vector extraction outputs + compact Front Camera / TanitMap JPEGs into a
zero-server, double-click HTML5 replay tool (`index.html` + `replay_data.js` + `frames/*.jpg`)
where every visual layer (lanes, oncoming flow, imagined lanes, D-brane curbs, dividers,
crosswalks, S1 roundabout rings, junction nodes, nav links, H1 hypotheses, all 5 trajectory
modes, camera AR ribbon, and TanitMap underlay) can be toggled ON/OFF live during playback
or paused frame-by-frame inspection.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..temporal_tracker import DISPLAY_GRID_02, TemporalFrameResult


def _q2(arr: np.ndarray, stride: int = 1) -> list[list[float]]:
    if arr is None or len(arr) == 0:
        return []
    sub = arr[::stride]
    if stride > 1 and len(arr) > 1 and (len(arr) - 1) % stride != 0:
        sub = np.vstack([sub, arr[-1:]])
    return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in sub]


def _extract_drv_polygons(drv_mask: np.ndarray) -> list[list[list[float]]]:
    cnts, _ = cv2.findContours(drv_mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[list[list[float]]] = []
    g = DISPLAY_GRID_02
    for cnt in cnts:
        if len(cnt) < 8:
            continue
        area_m2 = float(cv2.contourArea(cnt)) * (g.res ** 2)
        if area_m2 < 12.0:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=2.2, closed=True)[:, 0, :]
        xs = g.x_min + (approx[:, 1].astype(np.float64) + 0.5) * g.res
        ys = -g.y_half + (approx[:, 0].astype(np.float64) + 0.5) * g.res
        polys.append([[round(float(x), 2), round(float(y), 2)] for x, y in zip(xs, ys)])
    return polys


class ReplayStudioRecorder:
    """Streams live per-frame extraction state + camera/map thumbnails for the interactive HTML5 Replay Studio."""

    def __init__(self, out_dir: Path, cam_size: tuple[int, int] = (640, 360), map_size: tuple[int, int] = (240, 548)):
        self.out_dir = Path(out_dir)
        self.frames_dir = self.out_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.cam_size = cam_size
        self.map_size = map_size
        self.clips: list[dict[str, Any]] = []

    def start_clip(self, clip_idx: int, title: str, sha12: str) -> int:
        self.clips.append({
            "clip_idx": clip_idx,
            "title": title,
            "sha12": sha12,
            "fps": 10,
            "frames": [],
        })
        return len(self.clips) - 1

    def record_frame(
        self,
        clip_slot: int,
        frame_idx: int,
        cam_rgb_raw: np.ndarray,
        bev_tanitmap_rgb: np.ndarray,
        res: TemporalFrameResult,
        ego_ar_poly_norm: list[list[float]] | None,
        ego_ar_center_norm: list[list[float]] | None,
        speed_mps: float,
        yaw_rps: float,
        blend_ms: float,
        timestamp_s: float,
    ) -> None:
        clip_num = self.clips[clip_slot]["clip_idx"] + 1
        cam_rel = f"frames/c{clip_num}_f{frame_idx:03d}_cam.jpg"
        map_rel = f"frames/c{clip_num}_f{frame_idx:03d}_map.jpg"

        cam_small = cv2.resize(cam_rgb_raw, self.cam_size, interpolation=cv2.INTER_AREA)
        Image.fromarray(cam_small).save(self.out_dir / cam_rel, quality=80, optimize=True)
        map_small = cv2.resize(bev_tanitmap_rgb, self.map_size, interpolation=cv2.INTER_AREA)
        Image.fromarray(map_small).save(self.out_dir / map_rel, quality=84, optimize=True)

        trajs_out: dict[str, dict[str, Any]] = {}
        for mode in ("comfort", "racing", "drift", "safety", "eco"):
            tr = res.trajectories.get(mode)
            if tr is not None and len(tr.points) >= 3:
                pts = tr.points[tr.points[:, 0] >= -0.5]
                if len(pts) >= 2:
                    trajs_out[mode] = {
                        "pts": _q2(pts, stride=2),
                        "v_avg": round(float(tr.velocities.mean()), 1),
                        "v_max": round(float(tr.velocities.max()), 1),
                        "a_lat": round(float(np.max(np.abs(tr.lat_accel))), 2),
                        "jerk": round(math.sqrt(float(np.mean(tr.jerk ** 2))), 2),
                        "beta_deg": round(float(np.degrees(np.max(np.abs(tr.slip_angles)))), 1),
                        "feas": round(float(tr.feasibility_score * 100.0), 0),
                        "t_tot": round(float(tr.timestamps[-1]), 2),
                    }

        s = res.output.map_hypothesis.strf_summary
        rec = {
            "f": frame_idx,
            "t": round(float(timestamp_s), 2),
            "cam": cam_rel,
            "map": map_rel,
            "ar_poly": ego_ar_poly_norm or [],
            "ar_ctr": ego_ar_center_norm or [],
            "drv": _extract_drv_polygons(res.drivable_mask_02),
            "bounds": [_q2(b, stride=2) for b in res.boundaries_xy if len(b) >= 2],
            "divs": [_q2(d, stride=2) for d in res.lane_dividers_xy if len(d) >= 2],
            "cws": [
                [round(float(c.center_xy[0]), 2), round(float(c.center_xy[1]), 2), round(float(c.angle_rad), 3), round(float(c.length_m), 2), round(float(c.width_m), 2)]
                for c in res.crosswalks
            ],
            "lanes": [
                {
                    "pts": _q2(dl.string.samples, stride=2),
                    "dir": dl.direction_class,
                    "imag": bool(dl.is_imagined),
                    "w": round(float(dl.string.width), 2),
                    "conf": round(float(dl.string.confidence), 2),
                }
                for dl in res.lanes
            ],
            "rings": [
                {
                    "ctr": [round(float(rm["center"][0]), 2), round(float(rm["center"][1]), 2)],
                    "r": round(float(rm["radius"]), 2),
                    "pts": _q2(rm["pts"], stride=1),
                    "obs": [int(v) for v in rm["obs_mask"].tolist()],
                    "obs_r": round(float(rm["obs_ratio"]), 2),
                }
                for rm in res.s1_ring_meta
            ],
            "nodes": [
                {
                    "kind": nd.kind,
                    "xy": [round(float(nd.center_xy[0]), 2), round(float(nd.center_xy[1]), 2)],
                    "label": nd.label,
                    "conf": round(float(nd.confidence), 2),
                    "deg": int(nd.degree),
                }
                for nd in res.nodes
            ],
            "links": [
                {"pts": _q2(lk.connector_points, stride=2), "kind": str(lk.kind.value)}
                for lk in res.nav_links
                if lk.connector_points is not None and len(lk.connector_points) >= 2
            ],
            "h1": [
                _q2(st.samples[st.samples[:, 0] >= 32.0], stride=2)
                for st in res.h1_alt_lanes
                if (st.samples[:, 0] >= 32.0).sum() >= 3
            ],
            "trajs": trajs_out,
            "meta": {
                "env": res.env_top_label,
                "w": round(float(res.road_width_m), 1),
                "v": round(float(speed_mps), 1),
                "yaw": round(float(math.degrees(yaw_rps)), 1),
                "ms": round(float(blend_ms), 0),
                "fwd": int(res.n_same_dir),
                "onc": int(res.n_oncoming),
                "br": int(res.n_branches),
                "b0": int(s.betti_0),
                "b1": int(s.betti_1),
                "hyps": [[desc, round(float(prob * 100.0), 1)] for desc, prob, _ in res.hyp_labels[:3]],
            },
        }
        self.clips[clip_slot]["frames"].append(rec)

    def finalize(self) -> Path:
        data_js = self.out_dir / "replay_data.js"
        payload = json.dumps({"clips": self.clips}, separators=(",", ":"))
        data_js.write_text(f"window.TANIT_REPLAY_DATA = {payload};\n", encoding="utf-8")
        html_path = self.out_dir / "index.html"
        html_path.write_text(_REPLAY_STUDIO_HTML, encoding="utf-8")
        return html_path


_REPLAY_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>TanitString Interactive Replay Studio — Live Layer Controls</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #121620; --card: #171d2a; --border: #2c3850;
    --fg: #f2f5fa; --muted: #9aa8c0; --cyan: #00e5ff; --sky: #5cb8ff;
    --orange: #ff8a47; --mag: #ff6ef7; --gold: #ffcc4d; --amber: #f5a623;
    --green: #4af2a1; --red: #ff4e5c; --blue: #4a90ff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--fg);
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    height: 100vh; overflow: hidden; display: flex; flex-direction: column;
  }
  header {
    height: 46px; background: var(--card); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; padding: 0 16px;
    flex-shrink: 0;
  }
  .brand { font-weight: 700; font-size: 14px; letter-spacing: 0.3px; display: flex; align-items: center; gap: 10px; }
  .brand .pill { background: rgba(0,229,255,0.14); color: var(--cyan); border: 1px solid rgba(0,229,255,0.45); padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; }
  .clip-tabs { display: flex; gap: 6px; }
  .clip-btn {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
    transition: all .15s;
  }
  .clip-btn:hover { color: var(--fg); border-color: var(--cyan); }
  .clip-btn.active { background: rgba(0,229,255,0.16); color: var(--cyan); border-color: var(--cyan); }

  main {
    flex: 1; display: grid; grid-template-columns: 276px 1fr 270px 390px;
    gap: 10px; padding: 10px; min-height: 0;
  }
  .pane {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    display: flex; flex-direction: column; min-height: 0; overflow: hidden;
  }
  .pane-hdr {
    height: 30px; background: var(--card); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; padding: 0 10px;
    font-size: 11px; font-weight: 700; letter-spacing: 0.5px; color: var(--cyan); flex-shrink: 0;
  }
  .pane-hdr .sub { color: var(--muted); font-weight: 600; font-size: 10px; }

  /* Left Sidebar: Layer Controls & Graphical Legend */
  .sidebar-scroll { flex: 1; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 10px; }
  .presets { display: flex; flex-wrap: wrap; gap: 5px; }
  .preset-btn {
    background: var(--card); color: var(--fg); border: 1px solid var(--border);
    padding: 4px 8px; border-radius: 5px; font-size: 11px; cursor: pointer; font-weight: 600;
  }
  .preset-btn:hover { border-color: var(--cyan); color: var(--cyan); }
  .group { background: rgba(23,29,42,0.75); border: 1px solid #253048; border-radius: 7px; padding: 8px; }
  .group-title { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.7px; color: var(--gold); margin-bottom: 6px; display: flex; justify-content: space-between; }
  .toggle-row {
    display: flex; align-items: center; gap: 7px; padding: 3.5px 4px; border-radius: 4px;
    cursor: pointer; user-select: none; font-size: 11.5px; color: var(--fg);
  }
  .toggle-row:hover { background: rgba(255,255,255,0.04); }
  .toggle-row input { accent-color: var(--cyan); cursor: pointer; width: 13px; height: 13px; }
  .icon-svg { width: 28px; height: 14px; flex-shrink: 0; }
  .slider-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 11px; color: var(--muted); margin-top: 4px; }
  .slider-row input[type=range] { flex: 1; accent-color: var(--cyan); }

  /* Center Column: Front Camera + Telemetry HUD */
  .center-col { display: flex; flex-direction: column; gap: 10px; min-height: 0; }
  .cam-wrap { position: relative; width: 100%; aspect-ratio: 16/9; background: #000; overflow: hidden; }
  .cam-wrap canvas { width: 100%; height: 100%; display: block; }
  .hud-body { flex: 1; padding: 10px 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }
  .hud-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .hyp-bar-row { display: grid; grid-template-columns: 165px 1fr 42px; align-items: center; gap: 8px; font-size: 11.5px; margin-bottom: 5px; }
  .bar-track { height: 11px; background: #0c1018; border: 1px solid var(--border); border-radius: 3px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 2px; transition: width .12s; }
  .env-badge {
    display: inline-block; padding: 4px 10px; border-radius: 5px; font-weight: 700; font-size: 12px;
    background: rgba(255,204,77,0.12); border: 1px solid var(--gold); color: var(--gold); margin-bottom: 6px;
  }
  .kv-row { display: flex; justify-content: space-between; font-size: 11.5px; padding: 2px 0; }
  .kv-row span:first-child { color: var(--muted); }
  .traj-cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .tcard { background: var(--card); border: 1px solid var(--border); border-radius: 6px; padding: 7px 9px; font-size: 10.5px; }
  .tcard .tt { font-weight: 700; margin-bottom: 3px; font-size: 11px; }
  .tcard .tv { color: var(--fg); line-height: 1.4; }
  .tcard .ts { color: var(--muted); }

  /* BEV TanitMap & Interactive HD Canvas */
  .bev-box { flex: 1; position: relative; background: #0d121c; display: flex; align-items: center; justify-content: center; overflow: hidden; min-height: 0; }
  .bev-box img { width: 100%; height: 100%; object-fit: contain; display: block; }
  #hdCanvas { width: 100%; height: 100%; display: block; cursor: grab; }
  #hdCanvas:active { cursor: grabbing; }
  .zoom-tools { display: flex; gap: 4px; }
  .zbtn { background: var(--panel); color: var(--fg); border: 1px solid var(--border); border-radius: 4px; padding: 1px 7px; font-size: 11px; cursor: pointer; }
  .zbtn:hover { border-color: var(--cyan); color: var(--cyan); }
  #hoverTip {
    position: absolute; pointer-events: none; display: none;
    background: rgba(11,14,20,0.92); border: 1px solid var(--cyan); color: var(--fg);
    padding: 5px 8px; border-radius: 5px; font-size: 11px; z-index: 20; white-space: nowrap;
  }

  /* Bottom Playback Bar */
  footer {
    height: 62px; background: var(--card); border-top: 1px solid var(--border);
    display: flex; align-items: center; gap: 12px; padding: 0 16px; flex-shrink: 0;
  }
  .play-btn {
    background: var(--cyan); color: #081018; border: none; border-radius: 6px;
    padding: 7px 14px; font-weight: 800; font-size: 12px; cursor: pointer; min-width: 78px;
  }
  .step-btn {
    background: var(--panel); color: var(--fg); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer; font-weight: 700;
  }
  .step-btn:hover { border-color: var(--cyan); color: var(--cyan); }
  .scrubber-wrap { flex: 1; display: flex; flex-direction: column; gap: 4px; }
  .event-strip { height: 7px; display: flex; gap: 1px; align-items: center; }
  .ev-tick { flex: 1; height: 100%; border-radius: 1px; background: #1e2738; }
  .ev-tick.rbt { background: var(--gold); }
  .ev-tick.split { background: var(--cyan); }
  .ev-tick.inter { background: var(--amber); }
  #scrubber { width: 100%; accent-color: var(--cyan); cursor: pointer; }
  .time-readout { font-family: ui-monospace, monospace; font-size: 12px; color: var(--cyan); min-width: 115px; text-align: right; }
  select.speed-sel { background: var(--panel); color: var(--fg); border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>TanitString Interactive Replay Studio</span>
    <span class="pill">LIVE LAYER TOGGLES</span>
  </div>
  <div class="clip-tabs" id="clipTabs"></div>
</header>

<main>
  <!-- 1. Left Sidebar: Layer Switchboard + Graphical Legend -->
  <section class="pane">
    <div class="pane-hdr"><span>LAYERS &amp; GRAPHICAL LEGEND</span><span class="sub">Toggle ON/OFF</span></div>
    <div class="sidebar-scroll">
      <div class="presets">
        <button class="preset-btn" onclick="applyPreset('all')">All On</button>
        <button class="preset-btn" onclick="applyPreset('clean')">Clean HD</button>
        <button class="preset-btn" onclick="applyPreset('topo')">Topology Only</button>
        <button class="preset-btn" onclick="applyPreset('traj')">5-Mode Trajs</button>
        <button class="preset-btn" onclick="applyPreset('overlay')">Map Overlay</button>
      </div>

      <div class="group">
        <div class="group-title"><span>Road Surface &amp; Markings</span></div>
        <label class="toggle-row"><input type="checkbox" data-layer="drv" checked />
          <svg class="icon-svg"><rect x="2" y="2" width="24" height="10" rx="2" fill="#182334" stroke="#364c6e"/></svg>Drivable Corridor</label>
        <label class="toggle-row"><input type="checkbox" data-layer="bounds" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#ff4e5c" stroke-width="2.5"/></svg>Road Edge D-Branes</label>
        <label class="toggle-row"><input type="checkbox" data-layer="divs" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#c8d4e6" stroke-width="2" stroke-dasharray="5,4"/></svg>Observed Dividers</label>
        <label class="toggle-row"><input type="checkbox" data-layer="cws" checked />
          <svg class="icon-svg"><rect x="3" y="3" width="4" height="8" fill="#e4ecf8"/><rect x="11" y="3" width="4" height="8" fill="#e4ecf8"/><rect x="19" y="3" width="4" height="8" fill="#e4ecf8"/></svg>Zebra Crosswalks</label>
        <label class="toggle-row"><input type="checkbox" data-layer="grid" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#3a4c6a" stroke-width="1" stroke-dasharray="2,2"/></svg>Metric Grid (20m)</label>
        <div class="slider-row"><span>Map Underlay</span><input type="range" id="underlayAlpha" min="0" max="100" value="0" /><span id="underlayPct">0%</span></div>
      </div>

      <div class="group">
        <div class="group-title"><span>Directional Lanes &amp; Imagination</span></div>
        <label class="toggle-row"><input type="checkbox" data-layer="egoLane" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#00e5ff" stroke-width="3"/><polyline points="12,3 17,7 12,11" fill="none" stroke="#fff" stroke-width="1.5"/></svg>Ego Lane (Fwd)</label>
        <label class="toggle-row"><input type="checkbox" data-layer="sameLanes" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#5cb8ff" stroke-width="2.2"/><polyline points="12,3 17,7 12,11" fill="none" stroke="#c8ecff" stroke-width="1.4"/></svg>Same-Dir / Branch</label>
        <label class="toggle-row"><input type="checkbox" data-layer="oncLanes" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#ff8a47" stroke-width="2.2"/><polyline points="16,3 11,7 16,11" fill="none" stroke="#ffe0cc" stroke-width="1.4"/></svg>Oncoming Flow</label>
        <label class="toggle-row"><input type="checkbox" data-layer="imagLanes" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#ff6ef7" stroke-width="2.2" stroke-dasharray="5,3"/></svg>Imagined / Unmarked</label>
        <label class="toggle-row"><input type="checkbox" data-layer="chevrons" checked />
          <svg class="icon-svg"><polyline points="7,10 14,4 21,10" fill="none" stroke="#e0f7ff" stroke-width="1.8"/></svg>Flow Chevrons (^ / v)</label>
      </div>

      <div class="group">
        <div class="group-title"><span>Topology, Roundabouts &amp; Nodes</span></div>
        <label class="toggle-row"><input type="checkbox" data-layer="ringsObs" checked />
          <svg class="icon-svg"><circle cx="14" cy="7" r="5" fill="none" stroke="#ffcc4d" stroke-width="2.5"/></svg>S¹ Roundabout (Obs)</label>
        <label class="toggle-row"><input type="checkbox" data-layer="ringsImag" checked />
          <svg class="icon-svg"><circle cx="14" cy="7" r="5" fill="none" stroke="#ffcc4d" stroke-width="2" stroke-dasharray="3,2"/></svg>S¹ Ring (Imagined)</label>
        <label class="toggle-row"><input type="checkbox" data-layer="nodes" checked />
          <svg class="icon-svg"><circle cx="14" cy="7" r="5.5" fill="none" stroke="#00e5ff" stroke-width="2"/><circle cx="14" cy="7" r="2.2" fill="#fff"/></svg>Junction / Rbt Nodes</label>
        <label class="toggle-row"><input type="checkbox" data-layer="nodeLabels" checked />
          <svg class="icon-svg"><rect x="2" y="2" width="24" height="10" rx="2" fill="#0d121c" stroke="#f5a623"/><line x1="6" y1="7" x2="22" y2="7" stroke="#f5a623" stroke-width="1.5"/></svg>Node Callout Badges</label>
        <label class="toggle-row"><input type="checkbox" data-layer="links" checked />
          <svg class="icon-svg"><path d="M3,11 Q14,1 25,11" fill="none" stroke="#4af2a1" stroke-width="2.2"/></svg>Navigation Links</label>
      </div>

      <div class="group">
        <div class="group-title"><span>Hypotheses &amp; 5-Mode Trajectories</span></div>
        <label class="toggle-row"><input type="checkbox" data-layer="h1" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#f5a623" stroke-width="2" stroke-dasharray="4,4"/></svg>H1 Alt Hypothesis</label>
        <label class="toggle-row"><input type="checkbox" data-layer="trComfort" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#4af2a1" stroke-width="3"/></svg>Max Comfort (ISO 2631)</label>
        <label class="toggle-row"><input type="checkbox" data-layer="trRacing" checked />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#ff6e60" stroke-width="2.4"/></svg>Ideal Racing (QP)</label>
        <label class="toggle-row"><input type="checkbox" data-layer="trDrift" />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#ffcc4d" stroke-width="2.2"/></svg>Pacejka Drift</label>
        <label class="toggle-row"><input type="checkbox" data-layer="trSafety" />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#2dd4bf" stroke-width="2"/></svg>Safety Optimal</label>
        <label class="toggle-row"><input type="checkbox" data-layer="trEco" />
          <svg class="icon-svg"><line x1="2" y1="7" x2="26" y2="7" stroke="#a3e635" stroke-width="2"/></svg>Eco Minimum-Energy</label>
        <label class="toggle-row"><input type="checkbox" data-layer="camAR" checked />
          <svg class="icon-svg"><polygon points="4,12 10,2 18,2 24,12" fill="rgba(0,229,255,0.45)" stroke="#00e5ff"/></svg>Front-Cam Ego AR Ribbon</label>
      </div>
    </div>
  </section>

  <!-- 2. Center Column: Front Camera + Live Telemetry Console -->
  <div class="center-col">
    <section class="pane" style="flex:0 0 auto;">
      <div class="pane-hdr"><span>1. LIVE FRONT CAMERA (1080p + TOGGLEABLE AR)</span><span class="sub" id="camTitle">Clip 1</span></div>
      <div class="cam-wrap"><canvas id="camCanvas" width="640" height="360"></canvas></div>
    </section>

    <section class="pane" style="flex:1;">
      <div class="pane-hdr"><span>EXTRACTED INTELLIGENCE, GIBBS HYPOTHESES &amp; TRAJECTORIES</span><span class="sub" id="fpsInfo">10 Hz</span></div>
      <div class="hud-body">
        <div class="hud-grid">
          <div>
            <div style="font-size:10.5px;font-weight:700;color:var(--cyan);margin-bottom:6px;">MOST PLAUSIBLE HYPOTHESES (Gibbs)</div>
            <div id="hypContainer"></div>
          </div>
          <div>
            <div class="env-badge" id="envBadge">CORRIDOR</div>
            <div class="kv-row"><span>Road Width / Directions</span><strong id="kvDir" style="color:var(--cyan)">-</strong></div>
            <div class="kv-row"><span>Nodes &amp; Topology</span><strong id="kvNodes" style="color:var(--green)">-</strong></div>
            <div class="kv-row"><span>Ego Kinematics / Map</span><strong id="kvEgo" style="color:var(--fg)">-</strong></div>
          </div>
        </div>
        <div class="traj-cards" id="trajCards"></div>
      </div>
    </section>
  </div>

  <!-- 3. Authentic TanitMap (blend_v2) -->
  <section class="pane">
    <div class="pane-hdr"><span style="color:var(--blue)">2. TANITMAP (blend_v2)</span><span class="sub">0.1m + Mem</span></div>
    <div class="bev-box"><img id="mapImg" alt="TanitMap" /></div>
  </section>

  <!-- 4. Interactive Zoomable Vector HD Road Canvas -->
  <section class="pane">
    <div class="pane-hdr">
      <span>3. EXTRACTED HD ROADS</span>
      <div class="zoom-tools">
        <button class="zbtn" onclick="zoomBy(1.25)">+</button>
        <button class="zbtn" onclick="zoomBy(0.8)">-</button>
        <button class="zbtn" onclick="resetView()">Reset</button>
      </div>
    </div>
    <div class="bev-box">
      <canvas id="hdCanvas"></canvas>
      <div id="hoverTip"></div>
    </div>
  </section>
</main>

<footer>
  <button class="play-btn" id="playBtn" onclick="togglePlay()">Pause</button>
  <button class="step-btn" onclick="stepFrame(-1)" title="Previous frame (Left Arrow)">&lt;</button>
  <button class="step-btn" onclick="stepFrame(1)" title="Next frame (Right Arrow)">&gt;</button>
  <div class="scrubber-wrap">
    <div class="event-strip" id="eventStrip" title="Gold = S1 Roundabout, Cyan = Split/Exit, Amber = Intersection"></div>
    <input type="range" id="scrubber" min="0" max="109" value="0" />
  </div>
  <select class="speed-sel" id="speedSel">
    <option value="0.25">0.25x</option>
    <option value="0.5">0.5x</option>
    <option value="1" selected>1.0x</option>
    <option value="2">2.0x</option>
  </select>
  <div class="time-readout" id="timeReadout">f=000 | 0.0s</div>
</footer>

<script src="replay_data.js"></script>
<script>
const DATA = window.TANIT_REPLAY_DATA || { clips: [] };
let curClip = 0, curFrame = 0, playing = true, timer = null;
let zoom = 1.0, panX = 0, panY = 0, dragging = false, dragStart = null;
let underlayAlpha = 0.0;
const imgCache = new Map();

const layers = {};
document.querySelectorAll('input[data-layer]').forEach(el => {
  layers[el.dataset.layer] = el.checked;
  el.addEventListener('change', () => { layers[el.dataset.layer] = el.checked; render(); });
});
const underlayEl = document.getElementById('underlayAlpha');
underlayEl.addEventListener('input', () => {
  underlayAlpha = Number(underlayEl.value) / 100.0;
  document.getElementById('underlayPct').textContent = underlayEl.value + '%';
  render();
});

function setLayerState(map) {
  document.querySelectorAll('input[data-layer]').forEach(el => {
    if (el.dataset.layer in map) { el.checked = !!map[el.dataset.layer]; layers[el.dataset.layer] = el.checked; }
  });
}
function applyPreset(name) {
  if (name === 'all') {
    const all = {}; Object.keys(layers).forEach(k => all[k] = true);
    all.trDrift = false; all.trSafety = false; all.trEco = false;
    setLayerState(all); underlayEl.value = 0; underlayEl.dispatchEvent(new Event('input'));
  } else if (name === 'clean') {
    setLayerState({ drv:1, bounds:1, divs:1, cws:1, grid:1, egoLane:1, sameLanes:1, oncLanes:1, imagLanes:0, chevrons:1, ringsObs:1, ringsImag:1, nodes:1, nodeLabels:1, links:0, h1:0, trComfort:1, trRacing:0, trDrift:0, trSafety:0, trEco:0, camAR:1 });
  } else if (name === 'topo') {
    setLayerState({ drv:1, bounds:1, divs:0, cws:0, grid:1, egoLane:1, sameLanes:1, oncLanes:1, imagLanes:1, chevrons:1, ringsObs:1, ringsImag:1, nodes:1, nodeLabels:1, links:1, h1:0, trComfort:0, trRacing:0, trDrift:0, trSafety:0, trEco:0, camAR:0 });
  } else if (name === 'traj') {
    setLayerState({ drv:1, bounds:1, divs:1, cws:0, grid:1, egoLane:1, sameLanes:0, oncLanes:0, imagLanes:0, chevrons:0, ringsObs:1, ringsImag:1, nodes:0, nodeLabels:0, links:0, h1:0, trComfort:1, trRacing:1, trDrift:1, trSafety:1, trEco:1, camAR:1 });
  } else if (name === 'overlay') {
    setLayerState({ drv:0, bounds:1, divs:1, cws:1, grid:1, egoLane:1, sameLanes:1, oncLanes:1, imagLanes:1, chevrons:1, ringsObs:1, ringsImag:1, nodes:1, nodeLabels:1, links:1, h1:0, trComfort:1, trRacing:0, trDrift:0, trSafety:0, trEco:0, camAR:1 });
    underlayEl.value = 65; underlayEl.dispatchEvent(new Event('input'));
  }
  render();
}

function getImg(src) {
  if (!imgCache.has(src)) {
    const im = new Image(); im.src = src; im.onload = () => render(); imgCache.set(src, im);
  }
  return imgCache.get(src);
}

// Build clip selector tabs
const tabsEl = document.getElementById('clipTabs');
DATA.clips.forEach((c, idx) => {
  const b = document.createElement('button');
  b.className = 'clip-btn' + (idx === 0 ? ' active' : '');
  b.textContent = `Clip ${idx+1}: ${c.title}`;
  b.onclick = () => selectClip(idx);
  tabsEl.appendChild(b);
});

function selectClip(idx) {
  curClip = idx; curFrame = 0;
  document.querySelectorAll('.clip-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
  const clip = DATA.clips[curClip];
  const sc = document.getElementById('scrubber');
  sc.max = Math.max(0, clip.frames.length - 1); sc.value = 0;
  // Build color-coded timeline event strip
  const strip = document.getElementById('eventStrip');
  strip.innerHTML = '';
  clip.frames.forEach((fr, fi) => {
    const t = document.createElement('div');
    let cls = 'ev-tick';
    if (fr.rings && fr.rings.length > 0) cls += ' rbt';
    else if (fr.nodes && fr.nodes.some(n => n.kind === 'split')) cls += ' split';
    else if (fr.nodes && fr.nodes.some(n => n.kind === 'intersection' || n.kind === 't_junction')) cls += ' inter';
    t.className = cls;
    t.title = `Frame ${fi} (${fr.t}s): ${fr.meta.env}`;
    t.onclick = () => { curFrame = fi; sc.value = fi; render(); };
    strip.appendChild(t);
  });
  render();
}

const scrubber = document.getElementById('scrubber');
scrubber.addEventListener('input', () => { curFrame = Number(scrubber.value); render(); });
document.getElementById('speedSel').addEventListener('change', () => { if (playing) startLoop(); });

function togglePlay() {
  playing = !playing;
  document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play';
  if (playing) startLoop(); else clearInterval(timer);
}
function stepFrame(d) {
  const clip = DATA.clips[curClip]; if (!clip) return;
  curFrame = (curFrame + d + clip.frames.length) % clip.frames.length;
  scrubber.value = curFrame; render();
}
function startLoop() {
  clearInterval(timer);
  const spd = Number(document.getElementById('speedSel').value) || 1;
  timer = setInterval(() => {
    if (!playing) return;
    const clip = DATA.clips[curClip]; if (!clip) return;
    curFrame = (curFrame + 1) % clip.frames.length;
    scrubber.value = curFrame; render();
  }, Math.max(30, Math.round(100 / spd)));
}
window.addEventListener('keydown', e => {
  if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
  else if (e.code === 'ArrowRight') { e.preventDefault(); playing = false; document.getElementById('playBtn').textContent = 'Play'; clearInterval(timer); stepFrame(1); }
  else if (e.code === 'ArrowLeft') { e.preventDefault(); playing = false; document.getElementById('playBtn').textContent = 'Play'; clearInterval(timer); stepFrame(-1); }
});

// Zoom & Pan on Panel 3 HD Canvas
const hdCanvas = document.getElementById('hdCanvas');
function zoomBy(f) { zoom = Math.min(4.5, Math.max(0.8, zoom * f)); render(); }
function resetView() { zoom = 1.0; panX = 0; panY = 0; render(); }
hdCanvas.addEventListener('wheel', e => { e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.15 : 0.87); });
hdCanvas.addEventListener('mousedown', e => { dragging = true; dragStart = [e.clientX - panX, e.clientY - panY]; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {
  if (dragging) { panX = e.clientX - dragStart[0]; panY = e.clientY - dragStart[1]; render(); return; }
  handleHover(e);
});
hdCanvas.addEventListener('mouseleave', () => { document.getElementById('hoverTip').style.display = 'none'; });

function xyToPx(x, y, W, H) {
  const bx = (20.0 - y) / 40.0 * W;
  const by = (100.0 - x) / 120.0 * H;
  return [(bx - W * 0.5) * zoom + W * 0.5 + panX, (by - H * 0.5) * zoom + H * 0.5 + panY];
}
function pxToXy(u, v, W, H) {
  const bx = (u - panX - W * 0.5) / zoom + W * 0.5;
  const by = (v - panY - H * 0.5) / zoom + H * 0.5;
  return [100.0 - by / H * 120.0, 20.0 - bx / W * 40.0];
}

function drawPolyline(ctx, pts, W, H, color, width, dash = [], closed = false) {
  if (!pts || pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.setLineDash(dash);
  ctx.beginPath();
  pts.forEach((p, i) => {
    const [u, v] = xyToPx(p[0], p[1], W, H);
    if (i === 0) ctx.moveTo(u, v); else ctx.lineTo(u, v);
  });
  if (closed) ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

function drawChevrons(ctx, pts, W, H, color, stepPx = 68, sz = 5) {
  if (!pts || pts.length < 2) return;
  const pxs = pts.map(p => xyToPx(p[0], p[1], W, H));
  let acc = stepPx * 0.5;
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.lineCap = 'round';
  for (let i = 1; i < pxs.length; i++) {
    const dx = pxs[i][0] - pxs[i-1][0], dy = pxs[i][1] - pxs[i-1][1];
    const seg = Math.hypot(dx, dy); if (seg < 1e-3) continue;
    acc += seg;
    if (acc >= stepPx) {
      acc = 0;
      const ux = dx / seg, uy = dy / seg, nx = -uy, ny = ux;
      const cx = pxs[i][0], cy = pxs[i][1];
      ctx.beginPath();
      ctx.moveTo(cx - sz * ux + sz * 0.65 * nx, cy - sz * uy + sz * 0.65 * ny);
      ctx.lineTo(cx + sz * 0.45 * ux, cy + sz * 0.45 * uy);
      ctx.lineTo(cx - sz * ux - sz * 0.65 * nx, cy - sz * uy - sz * 0.65 * ny);
      ctx.stroke();
    }
  }
  ctx.restore();
}

function handleHover(e) {
  const clip = DATA.clips[curClip]; if (!clip) return;
  const fr = clip.frames[curFrame]; if (!fr) return;
  const rect = hdCanvas.getBoundingClientRect();
  const u = e.clientX - rect.left, v = e.clientY - rect.top;
  const tip = document.getElementById('hoverTip');
  if (u < 0 || v < 0 || u > rect.width || v > rect.height) { tip.style.display = 'none'; return; }
  const [mx, my] = pxToXy(u, v, rect.width, rect.height);
  let text = `BEV: x=${mx.toFixed(1)}m, y=${my.toFixed(1)}m`;
  // Check nearest node or roundabout ring
  for (const nd of (fr.nodes || [])) {
    if (Math.hypot(nd.xy[0] - mx, nd.xy[1] - my) <= 4.0) {
      text = `NODE: ${nd.label} (${nd.kind}) | deg=${nd.deg} | conf=${Math.round(nd.conf*100)}%`;
      break;
    }
  }
  for (const r of (fr.rings || [])) {
    if (Math.abs(Math.hypot(r.ctr[0] - mx, r.ctr[1] - my) - r.r) <= 2.5) {
      text = `S¹ ROUNDABOUT | R=${r.r.toFixed(1)}m | obs=${Math.round(r.obs_r*100)}% / imag=${Math.round((1-r.obs_r)*100)}%`;
      break;
    }
  }
  tip.style.display = 'block';
  tip.style.left = Math.min(rect.width - 210, u + 12) + 'px';
  tip.style.top = Math.max(8, v - 28) + 'px';
  tip.textContent = text;
}

const NODE_COLS = {
  roundabout: '#ffcc4d', rbt_entry: '#00e8b4', rbt_exit: '#6ed0ff',
  split: '#00e5ff', merge: '#ff6ef7', intersection: '#ff4e5c', t_junction: '#f5a623'
};

function render() {
  const clip = DATA.clips[curClip]; if (!clip || !clip.frames.length) return;
  const fr = clip.frames[curFrame];
  document.getElementById('timeReadout').textContent = `f=${String(fr.f).padStart(3,'0')} | ${fr.t.toFixed(1)}s`;
  document.getElementById('camTitle').textContent = `Clip ${curClip+1}: ${clip.title} (${clip.sha12})`;

  // 1. Front Camera + Toggleable AR Ribbon
  const camC = document.getElementById('camCanvas');
  const cctx = camC.getContext('2d');
  const camImg = getImg(fr.cam);
  if (camImg.complete && camImg.naturalWidth > 0) {
    cctx.drawImage(camImg, 0, 0, camC.width, camC.height);
    if (layers.camAR && fr.ar_poly && fr.ar_poly.length >= 3) {
      cctx.save();
      cctx.fillStyle = 'rgba(0, 200, 230, 0.28)';
      cctx.strokeStyle = 'rgba(0, 229, 255, 0.85)';
      cctx.lineWidth = 2;
      cctx.beginPath();
      fr.ar_poly.forEach((p, i) => {
        const x = p[0] * camC.width, y = p[1] * camC.height;
        if (i === 0) cctx.moveTo(x, y); else cctx.lineTo(x, y);
      });
      cctx.closePath(); cctx.fill(); cctx.stroke();
      if (fr.ar_ctr && fr.ar_ctr.length >= 2) {
        cctx.strokeStyle = 'rgba(74, 242, 161, 0.9)'; cctx.lineWidth = 2;
        cctx.beginPath();
        fr.ar_ctr.forEach((p, i) => {
          const x = p[0] * camC.width, y = p[1] * camC.height;
          if (i === 0) cctx.moveTo(x, y); else cctx.lineTo(x, y);
        });
        cctx.stroke();
      }
      cctx.restore();
    }
  }

  // 2. Authentic TanitMap
  const mapImg = getImg(fr.map);
  document.getElementById('mapImg').src = fr.map;

  // 3. Interactive Vector HD Canvas
  const dpr = window.devicePixelRatio || 1;
  const W = hdCanvas.clientWidth, H = hdCanvas.clientHeight;
  if (hdCanvas.width !== Math.round(W * dpr) || hdCanvas.height !== Math.round(H * dpr)) {
    hdCanvas.width = Math.round(W * dpr); hdCanvas.height = Math.round(H * dpr);
  }
  const ctx = hdCanvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#0d121c'; ctx.fillRect(0, 0, W, H);

  // Optional TanitMap underlay (aligned 1:1!)
  if (underlayAlpha > 0.01 && mapImg.complete && mapImg.naturalWidth > 0) {
    ctx.save(); ctx.globalAlpha = underlayAlpha;
    const [u0, v0] = xyToPx(100, 20, W, H), [u1, v1] = xyToPx(-20, -20, W, H);
    ctx.drawImage(mapImg, u0, v0, u1 - u0, v1 - v0);
    ctx.restore();
  }

  // Drivable road corridor surface
  if (layers.drv && fr.drv) {
    ctx.save(); ctx.fillStyle = '#182233';
    fr.drv.forEach(poly => {
      if (poly.length < 3) return;
      ctx.beginPath();
      poly.forEach((p, i) => { const [u, v] = xyToPx(p[0], p[1], W, H); if (i === 0) ctx.moveTo(u, v); else ctx.lineTo(u, v); });
      ctx.closePath(); ctx.fill();
    });
    ctx.restore();
  }

  // Metric distance grid
  if (layers.grid) {
    ctx.save(); ctx.strokeStyle = 'rgba(70,92,126,0.38)'; ctx.lineWidth = 1; ctx.fillStyle = '#8b9bb4'; ctx.font = '10px monospace';
    for (const xm of [0, 20, 40, 60, 80]) {
      const [, vy] = xyToPx(xm, 0, W, H);
      ctx.beginPath(); ctx.moveTo(0, vy); ctx.lineTo(W, vy); ctx.stroke();
      if (xm > 0) ctx.fillText(`${xm}m`, 6, vy - 3);
    }
    ctx.restore();
  }

  // Crosswalks
  if (layers.cws && fr.cws) {
    ctx.save(); ctx.fillStyle = '#e4ecf8';
    fr.cws.forEach(([cx, cy, ang, len, wid]) => {
      const ux = Math.cos(ang), uy = Math.sin(ang), vx = -uy, vy = ux;
      const ns = Math.max(4, Math.round(len / 1.1));
      for (let k = 0; k < ns; k++) {
        const s = -0.45 * len + (k / Math.max(1, ns - 1)) * 0.9 * len;
        const bx = cx + s * ux, by = cy + s * uy;
        const corners = [
          [bx - 0.25*ux - 0.45*wid*vx, by - 0.25*uy - 0.45*wid*vy],
          [bx + 0.25*ux - 0.45*wid*vx, by + 0.25*uy - 0.45*wid*vy],
          [bx + 0.25*ux + 0.45*wid*vx, by + 0.25*uy + 0.45*wid*vy],
          [bx - 0.25*ux + 0.45*wid*vx, by - 0.25*uy + 0.45*wid*vy],
        ];
        ctx.beginPath();
        corners.forEach((c, i) => { const [u, v] = xyToPx(c[0], c[1], W, H); if (i === 0) ctx.moveTo(u, v); else ctx.lineTo(u, v); });
        ctx.closePath(); ctx.fill();
      }
    });
    ctx.restore();
  }

  // Observed lane dividers
  if (layers.divs && fr.divs) {
    fr.divs.forEach(d => drawPolyline(ctx, d, W, H, '#bac6da', 1.8, [9, 8]));
  }

  // H1 Alternative Hypothesis
  if (layers.h1 && fr.h1) {
    fr.h1.forEach(h => drawPolyline(ctx, h, W, H, 'rgba(245,166,35,0.55)', 1.6, [6, 7]));
  }

  // Road edge D-brane boundaries
  if (layers.bounds && fr.bounds) {
    fr.bounds.forEach(b => drawPolyline(ctx, b, W, H, '#ff4e5c', 2.0));
  }

  // Navigation Links
  if (layers.links && fr.links) {
    fr.links.forEach(lk => drawPolyline(ctx, lk.pts, W, H, '#4af2a1', 2.4));
  }

  // S1 Roundabout Rings (Solid Observed Gold + Dashed Imagined Gold!)
  if (fr.rings && fr.rings.length) {
    fr.rings.forEach(r => {
      const pts = r.pts, obs = r.obs, N = pts.length;
      for (let i = 0; i < N; i++) {
        const j = (i + 1) % N;
        const isObs = obs[i] && obs[j];
        if (isObs && layers.ringsObs) {
          drawPolyline(ctx, [pts[i], pts[j]], W, H, 'rgba(255,204,77,0.32)', 9);
          drawPolyline(ctx, [pts[i], pts[j]], W, H, '#ffcc4d', 3.2);
        } else if (!isObs && layers.ringsImag) {
          drawPolyline(ctx, [pts[i], pts[j]], W, H, '#ff9f43', 2.4, [6, 5]);
        }
      }
      if (layers.chevrons && (layers.ringsObs || layers.ringsImag)) {
        drawChevrons(ctx, pts.concat([pts[0]]), W, H, '#fff3c4', 56, 5.5);
      }
    });
  }

  // Multi-Directional H0 Lanes
  (fr.lanes || []).forEach(ln => {
    if (ln.dir === 'ego') {
      if (!layers.egoLane) return;
      drawPolyline(ctx, ln.pts, W, H, 'rgba(0,229,255,0.28)', 8);
      drawPolyline(ctx, ln.pts, W, H, '#00e5ff', 3.0);
      if (layers.chevrons) drawChevrons(ctx, ln.pts, W, H, '#eefcff', 70, 5.5);
    } else if (ln.dir === 'oncoming') {
      if (!layers.oncLanes) return;
      drawPolyline(ctx, ln.pts, W, H, '#ff8a47', 2.0, ln.imag ? [8, 6] : []);
      if (layers.chevrons) drawChevrons(ctx, ln.pts, W, H, '#ffdec4', 65, 5);
    } else if (ln.imag) {
      if (!layers.imagLanes) return;
      drawPolyline(ctx, ln.pts, W, H, '#ff6ef7', 2.0, [8, 6]);
      if (layers.chevrons) drawChevrons(ctx, ln.pts, W, H, '#ffc8fa', 75, 4.5);
    } else {
      if (!layers.sameLanes) return;
      const col = ln.dir === 'same' ? '#5cb8ff' : '#70e4d2';
      drawPolyline(ctx, ln.pts, W, H, col, 2.0);
      if (layers.chevrons) drawChevrons(ctx, ln.pts, W, H, '#bee8ff', 72, 4.5);
    }
  });

  // 5-Mode Optimal Trajectories (each individually toggleable!)
  const trSpec = [
    ['trEco', 'eco', '#a3e635', 2.0],
    ['trSafety', 'safety', '#2dd4bf', 2.2],
    ['trDrift', 'drift', '#ffcc4d', 2.2],
    ['trRacing', 'racing', '#ff6e60', 2.4],
    ['trComfort', 'comfort', '#4af2a1', 3.2],
  ];
  trSpec.forEach(([lk, mk, col, lw]) => {
    if (layers[lk] && fr.trajs && fr.trajs[mk]) {
      drawPolyline(ctx, fr.trajs[mk].pts, W, H, col, lw);
    }
  });

  // Topological Cobordism Nodes + Collision-Avoided Labels
  if (layers.nodes && fr.nodes) {
    const placed = [];
    fr.nodes.forEach(nd => {
      const [u, v] = xyToPx(nd.xy[0], nd.xy[1], W, H);
      if (u < -20 || u > W + 20 || v < -20 || v > H + 20) return;
      const col = NODE_COLS[nd.kind] || '#ffcc4d';
      ctx.save();
      ctx.strokeStyle = col; ctx.lineWidth = 2.4;
      ctx.beginPath(); ctx.arc(u, v, 11, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath(); ctx.arc(u, v, 4, 0, Math.PI * 2); ctx.fill();
      if (layers.nodeLabels) {
        ctx.font = 'bold 10px Inter, sans-serif';
        const tw = ctx.measureText(nd.label).width;
        const bw = Math.max(76, tw + 14), bh = 18;
        const offsets = [[0, -28], [0, 26], [bw * 0.65, 0], [-bw * 0.65, 0]];
        let bx = u - bw / 2, by = v - 28;
        for (const [ox, oy] of offsets) {
          const cx = Math.max(4, Math.min(W - bw - 4, u + ox - bw / 2));
          const cy = Math.max(6, Math.min(H - bh - 6, v + oy - bh / 2));
          if (!placed.some(p => !(cx + bw + 3 < p[0] || cx > p[0] + p[2] + 3 || cy + bh + 3 < p[1] || cy > p[1] + p[3] + 3))) {
            bx = cx; by = cy; break;
          }
        }
        placed.push([bx, by, bw, bh]);
        ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(u, v); ctx.lineTo(bx + bw / 2, by + bh / 2); ctx.stroke();
        ctx.fillStyle = '#0c101a'; ctx.fillRect(bx, by, bw, bh);
        ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.strokeRect(bx, by, bw, bh);
        ctx.fillStyle = col; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(nd.label, bx + bw / 2, by + bh / 2);
      }
      ctx.restore();
    });
  }

  // Ego vehicle icon at (0, 0)
  const [eu, ev] = xyToPx(0, 0, W, H);
  ctx.save();
  ctx.fillStyle = '#0c1018'; ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
  ctx.fillRect(eu - 7, ev - 14, 14, 28); ctx.strokeRect(eu - 7, ev - 14, 14, 28);
  ctx.fillStyle = '#00e5ff'; ctx.fillRect(eu - 5, ev - 13, 10, 4);
  ctx.restore();

  // 4. Update Telemetry HUD
  const m = fr.meta;
  document.getElementById('envBadge').textContent = m.env;
  document.getElementById('kvDir').textContent = `${m.w}m | ${m.fwd} Fwd, ${m.onc} Onc (${m.br} br)`;
  const nLabels = [...new Set((fr.nodes || []).map(n => n.label))].join(', ') || 'None';
  document.getElementById('kvNodes').textContent = `${nLabels} | B=(${m.b0},${m.b1})`;
  document.getElementById('kvEgo').textContent = `v=${m.v} m/s | yaw=${m.yaw>=0?'+':''}${m.yaw} deg/s | ${m.ms}ms`;

  const hCols = ['#00e5ff', '#f5a623', '#4a90ff'];
  document.getElementById('hypContainer').innerHTML = (m.hyps || []).map((h, i) => `
    <div class="hyp-bar-row">
      <span style="color:${i===0?'#f2f5fa':'#9aa8c0'};font-weight:${i===0?700:400};overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${h[0]}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${h[1]}%;background:${hCols[i]}"></div></div>
      <strong style="color:${hCols[i]};text-align:right">${h[1].toFixed(1)}%</strong>
    </div>`).join('');

  const tc = fr.trajs.comfort, tr = fr.trajs.racing, td = fr.trajs.drift;
  document.getElementById('trajCards').innerHTML = `
    <div class="tcard" style="border-color:#4af2a1"><div class="tt" style="color:#4af2a1">MAX COMFORT</div>
      <div class="tv">${tc ? `v=${tc.v_avg} m/s | a_lat=${tc.a_lat}` : '-'}</div>
      <div class="ts">${tc ? `Jerk=${tc.jerk} | Feas=${tc.feas}%` : ''}</div></div>
    <div class="tcard" style="border-color:#ff6e60"><div class="tt" style="color:#ff6e60">IDEAL RACING</div>
      <div class="tv">${tr ? `v_max=${tr.v_max} m/s | a_lat=${tr.a_lat}` : '-'}</div>
      <div class="ts">${tr && tc ? `Gain +${Math.max(0,(1-tr.t_tot/Math.max(tc.t_tot,0.01))*100).toFixed(1)}% | GGV OK` : ''}</div></div>
    <div class="tcard" style="border-color:#ffcc4d"><div class="tt" style="color:#ffcc4d">DRIFT (Pacejka)</div>
      <div class="tv">${td ? `|beta|=${td.beta_deg} deg | v=${td.v_avg}` : '-'}</div>
      <div class="ts">${td ? (td.beta_deg > 5 ? 'Counter-steer active' : 'Straight (low kappa)') : ''}</div></div>`;
}

if (DATA.clips.length > 0) { selectClip(0); startLoop(); }
window.addEventListener('resize', render);
</script>
</body>
</html>
"""
