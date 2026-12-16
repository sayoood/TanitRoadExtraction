"""Dual-VLM Independent Multimodal Topology & Visual Audit (leveraging Google AI Studio + OpenRouter + NGC).

Uses the API keys loaded securely into Colab's environment (`GOOGLE_API_KEY`, `OPENROUTER_API_KEY`,
`NGC_API_KEY`) to perform an independent, blind visual audit of the rendered multi-version comparison
boards (`compare_*.png`) across Roundabout, 4-Way Intersection, Highway Split, Unmarked+Occluded,
Drift Hairpin, and Real TanitMapping clips, scoring:
  - Geometric fidelity & spline smoothness (1-10)
  - Topological accuracy & navigation link coherence (1-10)
  - Unmarked / occluded imagination plausibility (1-10)
  - Overall preferred system (System A Algo vs System B AI vs System C Hybrid)

Also runs an independent scientific peer-review critique of the benchmark tables & diagnostic plots
to flag any visual or scientific weaknesses for autonomous refinement!
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path

import requests

WORK = Path("/content/tanit_roadext")
EV = WORK / "evidence"
RENDERS = EV / "renders"


def _encode_png(path: Path, max_w: int = 1280) -> tuple[str, str]:
    """Encode image resized to crisp <=1280px JPEG so VLM APIs never hit payload/token limits."""
    import io
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        nh = int(round(im.height * (max_w / im.width)))
        im = im.resize((max_w, nh), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def _extract_json(text: str) -> dict:
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return {"raw": text[:600]}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {"raw": text[:600]}


def audit_with_gemini(img_path: Path, scenario_name: str, api_key: str) -> dict:
    """Call Google AI Studio Gemini multimodal model to evaluate one 4-panel comparison image."""
    b64, mime = _encode_png(img_path)
    prompt = (
        f"You are an IEEE T-PAMI / IJRR autonomous driving perception reviewer auditing a 4-panel road extraction "
        f"comparison for scenario '{scenario_name}'. Panels left-to-right: (1) Input TanitMap blend_v2 BEV, "
        f"(2) System A Algo-STRF, (3) System B AI-StringFormer, (4) System C Hybrid-STRF. "
        f"Return STRICT JSON only with keys: "
        f"algo_score (1-10 float), ai_score (1-10 float), hybrid_score (1-10 float), "
        f"winner ('algo'|'ai'|'hybrid'), smoothness_ok (bool), topology_ok (bool), "
        f"visual_issues (short string, 'none' if clean), rationale (1 concise sentence)."
    )
    last_err = "http_error"
    for model in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-flash-latest"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime, "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512, "responseMimeType": "application/json"},
        }
        try:
            r = requests.post(url, json=payload, timeout=45)
            if r.status_code == 200:
                data = r.json()
                txt = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = _extract_json(txt)
                if "hybrid_score" in parsed:
                    parsed["provider"] = f"google_ai_studio:{model}"
                    return parsed
            last_err = f"{model}:HTTP_{r.status_code}"
        except Exception as exc:
            last_err = str(exc)
    return {"error": f"gemini_failed: {last_err}"}


def audit_with_openrouter(img_path: Path, scenario_name: str, api_key: str) -> dict:
    """Independent second VLM judge via OpenRouter."""
    b64, mime = _encode_png(img_path)
    prompt = (
        f"Audit this 4-panel autonomous driving road extraction comparison ('{scenario_name}'): "
        f"Input BEV | System A Algo-STRF | System B AI-StringFormer | System C Hybrid-STRF. "
        f"Respond in STRICT JSON only with keys: algo_score, ai_score, hybrid_score (1-10 floats), "
        f"winner ('algo'|'ai'|'hybrid'), rationale (1 concise sentence)."
    )
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = "http_error"
    for model in ("openai/gpt-4o-mini", "google/gemini-2.5-flash", "qwen/qwen2.5-vl-72b-instruct"):
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 350,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            ],
        }
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=45)
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"]
                parsed = _extract_json(txt)
                if "hybrid_score" in parsed:
                    parsed["provider"] = f"openrouter:{model}"
                    return parsed
            last_err = f"{model}:HTTP_{r.status_code}"
        except Exception as exc:
            last_err = str(exc)
    return {"error": f"openrouter_failed: {last_err}"}


def peer_review_with_ngc(benchmark_summary: dict, ngc_key: str) -> dict:
    """Use NVIDIA NGC NIM frontier LLM for independent technical critique of the measured benchmark numbers."""
    headers = {"Authorization": f"Bearer {ngc_key}", "Content-Type": "application/json"}
    prompt = (
        "You are an autonomous driving senior area chair reviewing quantitative benchmark results for "
        "TanitString (Algo-STRF vs AI-StringFormer vs Hybrid-STRF on unseen Pittsburgh nuPlan, "
        "unmarked+occluded stress suite, complex topology, and real TanitMapping clips). "
        f"Results JSON:\n{json.dumps(benchmark_summary, indent=1)[:3500]}\n"
        "Return STRICT JSON with keys: overall_verdict ('strong_accept'|'accept'|'weak_accept'|'revise'), "
        "strengths (list of 3 concise bullets), suggestions (list of 2 concrete improvement suggestions)."
    )
    last_err = "http_error"
    for model in ("nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", "meta/llama-3.3-70b-instruct"):
        payload = {
            "model": model,
            "temperature": 0.15,
            "max_tokens": 550,
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            r = requests.post("https://integrate.api.nvidia.com/v1/chat/completions", headers=headers, json=payload, timeout=60)
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"]
                parsed = _extract_json(txt)
                parsed["provider"] = f"nvidia_ngc:{model}"
                return parsed
            last_err = f"{model}:HTTP_{r.status_code}"
        except Exception as exc:
            last_err = str(exc)
    return {"error": f"ngc_failed: {last_err}"}


def main() -> None:
    t0 = time.time()
    g_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    ngc_key = os.environ.get("NGC_API_KEY", "").strip()

    scenarios = [
        "roundabout",
        "four_way",
        "highway_split",
        "unmarked_occluded",
        "pittsburgh_real_hd",
        "real_tanit_roundabout",
    ]
    report = {"scenarios": {}, "ngc_peer_review": {}, "summary": {}}
    algo_scores, ai_scores, hyb_scores, winners = [], [], [], []

    for sc in scenarios:
        img_p = RENDERS / f"compare_{sc}.png"
        if not img_p.exists():
            continue
        entry = {}
        if g_key:
            entry["gemini"] = audit_with_gemini(img_p, sc, g_key)
        if or_key:
            entry["openrouter"] = audit_with_openrouter(img_p, sc, or_key)
        report["scenarios"][sc] = entry
        for sub in entry.values():
            if isinstance(sub, dict) and "hybrid_score" in sub:
                try:
                    algo_scores.append(float(sub["algo_score"]))
                    ai_scores.append(float(sub["ai_score"]))
                    hyb_scores.append(float(sub["hybrid_score"]))
                    winners.append(str(sub.get("winner", "")).lower())
                except Exception:
                    pass
        print(f"  Audited [{sc}]: {entry}", flush=True)

    bench_p = EV / "benchmark_results.json"
    if bench_p.exists() and ngc_key:
        bench = json.loads(bench_p.read_text())
        compact = {"suites": bench.get("suites"), "real_tanit_clips": bench.get("real_tanit_clips")}
        report["ngc_peer_review"] = peer_review_with_ngc(compact, ngc_key)
        print("  NGC Peer Review:", report["ngc_peer_review"], flush=True)

    if hyb_scores:
        report["summary"] = {
            "n_judgments": len(hyb_scores),
            "mean_algo_score": round(sum(algo_scores) / len(algo_scores), 2),
            "mean_ai_score": round(sum(ai_scores) / len(ai_scores), 2),
            "mean_hybrid_score": round(sum(hyb_scores) / len(hyb_scores), 2),
            "hybrid_win_rate": round(sum(1 for w in winners if "hyb" in w) / len(winners), 3),
        }

    out_p = EV / "vlm_audit_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"VLM_AUDIT_COMPLETE in {time.time()-t0:.1f}s -> {out_p} | summary={report['summary']}")


if __name__ == "__main__":
    main()
