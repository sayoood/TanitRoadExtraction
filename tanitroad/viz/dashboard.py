"""Interactive HTML5 Explorer Dashboard for TanitRoadExtraction (TanitString).

Generates a single self-contained, zero-dependency HTML5 interactive studio (`tanitroad_explorer.html`)
allowing users to interactively explore:
  - Scenario switcher (Roundabout S^1, 4-Way Intersection, Highway Split-Pants, Highway Merge-Pants,
    Unmarked S-Curve Imagination, Drift Hairpin, Unseen Pittsburgh HD, Real TanitMapping Clips!)
  - Version switcher: System A (Algo-STRF) vs System B (AI-StringFormer) vs System C (Hybrid-STRF)
  - Hypothesis switcher (MAP H0, H1, H2 with live Gibbs posterior weights)
  - Layer toggles: Observed Strings, Imagined Unmarked Lanes, D-Brane Boundaries, Navigation Links,
    Cobordism Vertices, Arrows, 5-Mode Trajectories (Comfort / Racing / Drift / Safety / Eco)
  - Live String-Theoretic Invariant readout (Betti b0/b1, Euler chi, Artin Braid, Polyakov Action,
    Observable vs Augmented share, Trajectory physics telemetry).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..schema import RoadExtractionOutput, StringKind, to_serializable


def _compact_output(out: RoadExtractionOutput) -> dict[str, Any]:
    hyps = []
    for h in out.hypotheses[:3]:
        strs = []
        for s in h.strings:
            pts = np.vstack([s.samples[::2], s.samples[:1]]) if s.is_closed else s.samples[::2]
            strs.append({
                "id": s.string_id,
                "kind": s.kind.value,
                "pts": np.round(pts, 2).tolist(),
                "conf": round(s.confidence, 3),
                "obs": round(s.obs_confidence, 3),
                "imag": round(s.imagination_score, 3),
                "closed": s.is_closed,
                "width": round(s.width, 2),
                "cp_mult": s.chan_paton_multiplicity,
            })
        lks = []
        by_id = {s.string_id: s for s in h.strings}
        for lk in h.nav_links:
            if lk.src_id not in by_id or lk.dst_id not in by_id:
                continue
            si, sj = by_id[lk.src_id], by_id[lk.dst_id]
            if lk.connector_points is not None:
                cpts = np.round(lk.connector_points[::2], 2).tolist()
            elif lk.kind.value in ("left_change", "right_change"):
                cpts = [np.round(si.samples[len(si.samples) // 2], 2).tolist(), np.round(sj.samples[len(sj.samples) // 2], 2).tolist()]
            else:
                cpts = [np.round(si.samples[-1], 2).tolist(), np.round(sj.samples[0], 2).tolist()]
            lks.append({"kind": lk.kind.value, "conf": round(lk.confidence, 3), "pts": cpts})
        verts = [
            {
                "kind": v.kind.value,
                "center": np.round(v.center, 2).tolist(),
                "radius": round(v.radius, 2),
                "conf": round(v.confidence, 3),
            }
            for v in h.vertices
            if v.kind.value != "cylinder"
        ]
        arrs = [
            {
                "kind": a.kind.value,
                "pos": np.round(a.position, 2).tolist(),
                "dir": np.round(a.direction, 3).tolist(),
                "conf": round(a.confidence, 3),
                "aug": a.is_augmented,
            }
            for a in h.arrows
        ]
        trajs = {}
        for mode, tr in h.trajectories.items():
            trajs[mode] = {
                "pts": np.round(tr.points[::2], 2).tolist(),
                "headings": np.round(tr.headings[::2], 3).tolist(),
                "slip_deg": np.round(np.degrees(tr.slip_angles[::2]), 1).tolist(),
                "vel": np.round(tr.velocities[::2], 1).tolist(),
                "metrics": {k: round(float(v), 3) for k, v in tr.metrics.items()},
            }
        hyps.append({
            "id": h.hypothesis_id,
            "weight": round(h.posterior_weight, 4),
            "action": round(h.worldsheet_action, 3),
            "desc": h.description,
            "strings": strs,
            "links": lks,
            "vertices": verts,
            "arrows": arrs,
            "envs": {k: round(float(v), 3) for k, v in h.environments.items() if float(v) >= 0.35},
            "strf": to_serializable(h.strf_summary),
            "trajs": trajs,
        })
    return {"method": out.method, "latency_ms": round(out.latency_ms, 2), "hyps": hyps}


def build_interactive_dashboard(
    showcases: dict[str, dict[str, Any]],
    benchmark_results: dict[str, Any],
    out_html_path: str | Path,
) -> Path:
    """Compile all evaluated showcase scenarios & benchmarks into a single interactive HTML5 studio."""
    payload: dict[str, Any] = {"scenarios": {}, "benchmarks": benchmark_results}
    for name, sc in showcases.items():
        fr = sc["frame"]
        # Downsample class argmax map to 80x40 for crisp fast Canvas background rendering!
        cls_small = fr.probs.argmax(axis=0)[::4, ::4].astype(int).tolist()
        cov_small = np.round(fr.coverage[::4, ::4], 2).tolist()
        payload["scenarios"][name] = {
            "ego_v": round(float(fr.velocity_mps), 2),
            "ego_hist": np.round(fr.ego_history_xy, 2).tolist(),
            "cls_grid": cls_small,
            "cov_grid": cov_small,
            "algo": _compact_output(sc["algo"]),
            "ai": _compact_output(sc["ai"]),
            "hybrid": _compact_output(sc["hybrid"]),
        }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>TanitString — Interactive String-Theoretic Road Extraction Studio</title>
<style>
  :root {{ --bg:#0b0e14; --panel:#121722; --border:#242c3d; --fg:#edf1f7; --muted:#8a96ad; --cyan:#00e5ff; --mag:#ff6ef7; --gold:#ffd166; --green:#68f09c; --red:#ff4d5a; }}
  * {{ box-sizing:border-box; font-family:Inter,system-ui,-apple-system,sans-serif; }}
  body {{ margin:0; background:var(--bg); color:var(--fg); display:flex; flex-direction:column; height:100vh; overflow:hidden; }}
  header {{ padding:12px 20px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:#0f141f; }}
  header h1 {{ margin:0; font-size:17px; letter-spacing:0.4px; }}
  header .sub {{ font-size:12px; color:var(--muted); }}
  main {{ display:grid; grid-template-columns:300px 1fr 340px; flex:1; overflow:hidden; }}
  .col {{ padding:14px; overflow-y:auto; border-right:1px solid var(--border); background:var(--panel); }}
  .col:last-child {{ border-right:none; border-left:1px solid var(--border); }}
  .canvas-wrap {{ display:flex; flex-direction:column; align-items:center; justify-content:center; background:var(--bg); position:relative; }}
  canvas {{ border:1px solid var(--border); border-radius:10px; background:#070a10; max-height:calc(100vh - 96px); }}
  .sec {{ margin-bottom:14px; padding-bottom:12px; border-bottom:1px solid var(--border); }}
  .sec h3 {{ margin:0 0 8px 0; font-size:12px; text-transform:uppercase; letter-spacing:0.9px; color:var(--cyan); }}
  select, button {{ width:100%; padding:8px 10px; border-radius:6px; border:1px solid var(--border); background:#182030; color:var(--fg); font-size:12.5px; cursor:pointer; margin-bottom:6px; }}
  .btn-row {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:6px; }}
  .btn-row button.active {{ background:var(--cyan); color:#071018; font-weight:700; border-color:var(--cyan); }}
  label.chk {{ display:flex; align-items:center; gap:8px; font-size:12.5px; margin:5px 0; cursor:pointer; }}
  .stat-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
  .stat {{ background:#0e131e; border:1px solid var(--border); border-radius:7px; padding:8px; }}
  .stat .k {{ font-size:10.5px; color:var(--muted); text-transform:uppercase; }}
  .stat .v {{ font-size:15px; font-weight:700; margin-top:2px; color:var(--fg); }}
  .pill {{ display:inline-block; padding:3px 7px; border-radius:99px; font-size:11px; margin:2px 3px 2px 0; background:#1c2538; border:1px solid var(--border); }}
  table {{ width:100%; border-collapse:collapse; font-size:11.5px; margin-top:6px; }}
  th, td {{ padding:5px 4px; border-bottom:1px solid #1e2636; text-align:left; }}
  th {{ color:var(--muted); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>TanitString — String-Theoretic Road Extraction Studio</h1>
    <div class="sub">Inference Input: TanitMapping blend_v2 BEV Maps + Ego Motion ONLY · Algorithmic vs AI-Driven vs Hybrid</div>
  </div>
  <div id="topBadge" class="pill" style="border-color:var(--cyan);color:var(--cyan);">Hybrid-STRF MAP</div>
</header>
<main>
  <div class="col">
    <div class="sec">
      <h3>1. Driving Scenario</h3>
      <select id="selScenario"></select>
    </div>
    <div class="sec">
      <h3>2. Extraction Paradigm</h3>
      <div class="btn-row">
        <button id="btnAlgo" onclick="setMode('algo')">Algo-STRF</button>
        <button id="btnAi" onclick="setMode('ai')">AI-Former</button>
        <button id="btnHybrid" class="active" onclick="setMode('hybrid')">Hybrid-STRF</button>
      </div>
    </div>
    <div class="sec">
      <h3>3. String Path-Integral Hypothesis</h3>
      <div class="btn-row" id="hypBtns"></div>
      <div id="hypDesc" style="font-size:11.5px;color:var(--muted);margin-top:4px;"></div>
    </div>
    <div class="sec">
      <h3>4. Visual Layers</h3>
      <label class="chk"><input type="checkbox" id="chkMap" checked onchange="render()"> TanitMap blend_v2 BEV</label>
      <label class="chk"><input type="checkbox" id="chkStrings" checked onchange="render()"> Smooth B-Spline Strings</label>
      <label class="chk"><input type="checkbox" id="chkLinks" checked onchange="render()"> Lane Navigation Links</label>
      <label class="chk"><input type="checkbox" id="chkVerts" checked onchange="render()"> Cobordism Vertices (Pants / S1)</label>
      <label class="chk"><input type="checkbox" id="chkArrows" checked onchange="render()"> Road Arrows & Flow</label>
      <label class="chk"><input type="checkbox" id="chkTraj" checked onchange="render()"> 5-Mode Optimal Trajectories</label>
    </div>
    <div class="sec">
      <h3>Legend</h3>
      <span class="pill" style="color:var(--cyan)">● Observed String</span>
      <span class="pill" style="color:var(--mag)">┄ Imagined Unmarked</span>
      <span class="pill" style="color:var(--gold)">◯ Closed S1 Ring</span>
      <span class="pill" style="color:var(--red)">━ D-Brane Edge</span>
      <span class="pill" style="color:var(--green)">→ Nav Link</span>
      <span class="pill" style="color:#ff3b6b">━ Racing Line</span>
      <span class="pill" style="color:#ffb703">━ Pacejka Drift</span>
      <span class="pill" style="color:#38e8ff">━ ISO Comfort</span>
    </div>
  </div>
  <div class="canvas-wrap">
    <canvas id="bevCanvas" width="560" height="920"></canvas>
  </div>
  <div class="col">
    <div class="sec">
      <h3>String-Theoretic Invariants</h3>
      <div class="stat-grid" id="strfStats"></div>
    </div>
    <div class="sec">
      <h3>Detected Environments</h3>
      <div id="envPills"></div>
    </div>
    <div class="sec">
      <h3>Optimal Trajectory Physics</h3>
      <div id="trajTable"></div>
    </div>
    <div class="sec">
      <h3>Cross-City Benchmark Summary</h3>
      <div id="benchTable"></div>
    </div>
  </div>
</main>
<script>
const DATA = {json.dumps(payload)};
const CLS_COL = ['#323742','#284a82','#c9aa18','#0c9494','#b5339d','#a82026','#bf6e0e','#2f6335'];
const TRAJ_COL = {{ comfort:'#38e8ff', racing:'#ff3b6b', drift:'#ffb703', safety:'#52e388', eco:'#a8ff60' }};
let curSc = Object.keys(DATA.scenarios)[0];
let curMode = 'hybrid';
let curHyp = 0;

const sel = document.getElementById('selScenario');
Object.keys(DATA.scenarios).forEach(k => {{
  const o = document.createElement('option'); o.value = k; o.textContent = k.replaceAll('_',' ').toUpperCase(); sel.appendChild(o);
}});
sel.onchange = () => {{ curSc = sel.value; curHyp = 0; render(); }};

function setMode(m) {{
  curMode = m; curHyp = 0;
  ['Algo','Ai','Hybrid'].forEach(x => document.getElementById('btn'+x).classList.toggle('active', x.toLowerCase()===m));
  render();
}}
function setHyp(i) {{ curHyp = i; render(); }}

function toPx(x_ego, y_ego, W, H) {{
  // Driver-up: x in [-28, 100] -> py in [H, 0]; y in [-32, 32] -> px in [W, 0] (+y left!)
  const px = ((-y_ego + 32.0) / 64.0) * W;
  const py = (1.0 - (x_ego + 28.0) / 128.0) * H;
  return [px, py];
}}

function render() {{
  const sc = DATA.scenarios[curSc];
  const out = sc[curMode];
  const h = out.hyps[Math.min(curHyp, out.hyps.length - 1)];
  document.getElementById('topBadge').textContent = `${{out.method.toUpperCase()}} · ${{out.latency_ms}} ms`;

  // Hypothesis buttons
  const hb = document.getElementById('hypBtns'); hb.innerHTML = '';
  out.hyps.forEach((hp, i) => {{
    const b = document.createElement('button');
    b.textContent = `H${{i}} (${{(hp.weight*100).toFixed(0)}}%)`;
    if (i === curHyp) b.className = 'active';
    b.onclick = () => setHyp(i);
    hb.appendChild(b);
  }});
  document.getElementById('hypDesc').textContent = `${{h.desc}} | Action S=${{h.action}}`;

  const cv = document.getElementById('bevCanvas');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.fillStyle = '#080b12'; ctx.fillRect(0, 0, W, H);

  // 1. Background TanitMap BEV
  if (document.getElementById('chkMap').checked) {{
    const g = sc.cls_grid, cov = sc.cov_grid;
    const ny = g.length, nx = g[0].length;
    const cw = W / nx, ch = H / ny;
    for (let r = 0; r < ny; r++) {{
      for (let c = 0; c < nx; c++) {{
        if (cov[r][c] < 0.15) continue;
        ctx.fillStyle = CLS_COL[g[r][c]] || '#222';
        ctx.globalAlpha = 0.55;
        // row r=0 is x_min (bottom), col c=0 is y=-32 (right)
        ctx.fillRect((nx - 1 - c) * cw, (ny - 1 - r) * ch, cw + 0.6, ch + 0.6);
      }}
    }}
    ctx.globalAlpha = 1.0;
  }}

  // Metric rings
  ctx.strokeStyle = '#253147'; ctx.lineWidth = 1; ctx.setLineDash([3,4]);
  const [ex0, ey0] = toPx(0, 0, W, H);
  [20,40,60,80].forEach(rad => {{
    ctx.beginPath(); ctx.arc(ex0, ey0, (rad / 64.0) * W, Math.PI, 2*Math.PI); ctx.stroke();
  }});
  ctx.setLineDash([]);

  // 2. Smooth B-spline strings
  if (document.getElementById('chkStrings').checked) {{
    h.strings.forEach(s => {{
      if (s.pts.length < 2) return;
      ctx.beginPath();
      s.pts.forEach((p, idx) => {{ const [px, py] = toPx(p[0], p[1], W, H); idx===0 ? ctx.moveTo(px,py) : ctx.lineTo(px,py); }});
      if (s.kind.includes('boundary')) {{ ctx.strokeStyle = '#ff4d5a'; ctx.lineWidth = 2.0; ctx.setLineDash([]); }}
      else if (s.kind === 'crosswalk') {{ ctx.strokeStyle = '#2ce5d0'; ctx.lineWidth = 7.0; ctx.setLineDash([]); }}
      else if (s.kind === 'roundabout_ring') {{ ctx.strokeStyle = '#ffd166'; ctx.lineWidth = 3.2; ctx.setLineDash([]); }}
      else if (s.kind === 'centerline_imagined') {{ ctx.strokeStyle = '#ff6ef7'; ctx.lineWidth = 2.4; ctx.setLineDash([6,4]); }}
      else {{ ctx.strokeStyle = '#00e5ff'; ctx.lineWidth = 2.5; ctx.setLineDash([]); }}
      ctx.stroke();
      ctx.setLineDash([]);
    }});
  }}

  // 3. Navigation links
  if (document.getElementById('chkLinks').checked) {{
    h.links.forEach(lk => {{
      if (lk.pts.length < 2) return;
      ctx.beginPath();
      lk.pts.forEach((p, i) => {{ const [px, py] = toPx(p[0], p[1], W, H); i===0 ? ctx.moveTo(px,py) : ctx.lineTo(px,py); }});
      ctx.strokeStyle = lk.kind.includes('change') ? '#90a4ff' : '#68f09c';
      ctx.lineWidth = lk.kind.includes('change') ? 1.2 : 1.8;
      ctx.setLineDash(lk.kind.includes('change') ? [3,3] : []);
      ctx.stroke();
      ctx.setLineDash([]);
    }});
  }}

  // 4. Cobordism vertices
  if (document.getElementById('chkVerts').checked) {{
    h.vertices.forEach(v => {{
      const [vx, vy] = toPx(v.center[0], v.center[1], W, H);
      const vr = Math.min(v.radius, 14) / 64.0 * W;
      ctx.beginPath(); ctx.arc(vx, vy, vr, 0, 2*Math.PI);
      ctx.fillStyle = 'rgba(255, 209, 102, 0.14)'; ctx.fill();
      ctx.strokeStyle = '#ffd166'; ctx.lineWidth = 1.6; ctx.setLineDash([4,3]); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = '#ffd166'; ctx.font = 'bold 10px Inter,sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(`${{v.kind.toUpperCase()}} (${{v.conf}})`, vx, vy - vr - 4);
    }});
  }}

  // 5. Arrows
  if (document.getElementById('chkArrows').checked) {{
    h.arrows.forEach(a => {{
      const [x0, y0] = toPx(a.pos[0]-a.dir[0]*1.2, a.pos[1]-a.dir[1]*1.2, W, H);
      const [x1, y1] = toPx(a.pos[0]+a.dir[0]*2.0, a.pos[1]+a.dir[1]*2.0, W, H);
      ctx.beginPath(); ctx.moveTo(x0,y0); ctx.lineTo(x1,y1);
      ctx.strokeStyle = a.aug ? '#d0d9ec' : '#fff066'; ctx.lineWidth = 2.4; ctx.stroke();
      ctx.beginPath(); ctx.arc(x1, y1, 3.2, 0, 2*Math.PI); ctx.fillStyle = ctx.strokeStyle; ctx.fill();
    }});
  }}

  // 6. Trajectories
  if (document.getElementById('chkTraj').checked) {{
    Object.entries(h.trajs || {{}}).forEach(([mode, tr]) => {{
      if (!tr.pts || tr.pts.length < 2) return;
      ctx.beginPath();
      tr.pts.forEach((p, i) => {{ const [px, py] = toPx(p[0], p[1], W, H); i===0 ? ctx.moveTo(px,py) : ctx.lineTo(px,py); }});
      ctx.strokeStyle = TRAJ_COL[mode] || '#fff';
      ctx.lineWidth = (mode==='racing'||mode==='drift'||mode==='comfort') ? 3.0 : 1.6;
      ctx.stroke();
    }});
  }}

  // Ego vehicle box
  ctx.fillStyle = '#ffffff'; ctx.fillRect(ex0 - 7, ey0 - 15, 14, 28);
  ctx.fillStyle = '#182236'; ctx.fillRect(ex0 - 5, ey0 - 11, 10, 7);

  // Right column metrics
  const s = h.strf;
  document.getElementById('strfStats').innerHTML = [
    ['Betti (β0, β1)', `(${{s.betti_0}}, ${{s.betti_1}})`],
    ['Euler χ', s.euler_characteristic],
    ['Open / Closed S1', `${{s.n_open_strings}} / ${{s.n_closed_strings}}`],
    ['Split / Merge Pants', `${{s.n_split_pants}} / ${{s.n_merge_pants}}`],
    ['Artin Braid Crossings', s.braid_complexity],
    ['Chan-Paton Max Lanes', s.max_chan_paton_multiplicity],
    ['Observable / Aug', `${{(s.observable_fraction*100).toFixed(0)}}% / ${{(s.augmented_fraction*100).toFixed(0)}}%`],
    ['Willmore Bending', s.mean_willmore_energy.toFixed(3)],
  ].map(([k,v]) => `<div class="stat"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`).join('');

  document.getElementById('envPills').innerHTML = Object.entries(h.envs).sort((a,b)=>b[1]-a[1])
    .map(([k,v]) => `<span class="pill" style="border-color:var(--gold);color:var(--gold)">${{k.replaceAll('_',' ')}} (${{(v*100).toFixed(0)}}%)</span>`).join('') || '<span class="sub">None</span>';

  const trows = Object.entries(h.trajs || {{}}).map(([m, tr]) => {{
    const mt = tr.metrics || {{}};
    const extra = m==='drift' ? `Slip ${{mt.max_slip_angle_deg||0}}°` : (m==='racing' ? `Δκ ${{( (mt.curvature_energy_reduction||0)*100).toFixed(0)}}%` : (m==='comfort' ? `Jerk ${{mt.rms_jerk_mps3||0}}` : `v=${{mt.mean_speed_mps||0}}m/s`));
    return `<tr><td style="color:${{TRAJ_COL[m]}};font-weight:700">${{m.toUpperCase()}}</td><td>${{mt.travel_time_s||'-'}}s</td><td>${{extra}}</td></tr>`;
  }}).join('');
  document.getElementById('trajTable').innerHTML = trows ? `<table><tr><th>Mode</th><th>Time</th><th>Key Metric</th></tr>${{trows}}</table>` : '<div class="sub">Run on MAP H0</div>';

  // Benchmark summary table
  const b = (DATA.benchmarks.suites || {{}}).cross_city_pittsburgh || {{}};
  const brows = Object.entries(b).map(([m, r]) =>
    `<tr><td>${{m}}</td><td><b>${{(r.ols_tanit||0).toFixed(3)}}</b></td><td>${{(r.det_l||0).toFixed(3)}}</td><td>${{(r.top_ll||0).toFixed(3)}}</td></tr>`
  ).join('');
  document.getElementById('benchTable').innerHTML = `<table><tr><th>Method</th><th>OLS</th><th>DET_l</th><th>TOP_ll</th></tr>${{brows}}</table>`;
}}
render();
</script>
</body>
</html>"""

    out_p = Path(out_html_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    return out_p
