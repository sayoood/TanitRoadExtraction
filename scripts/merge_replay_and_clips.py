"""Merge per-clip rendered MP4s and Replay Studio archives into unified 3-clip outputs."""
from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from pathlib import Path


def merge_replay_archives(archive_paths: list[Path], out_dir: Path) -> Path:
    """Merge per-clip `replay_clip*.tar.gz` archives into one unified multi-clip Replay Studio folder."""
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    merged_clips: list[dict] = []
    html_bytes: bytes | None = None

    for ap in archive_paths:
        with tarfile.open(ap, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                name = m.name.replace("\\", "/")
                if name.endswith("/index.html") or name == "index.html":
                    if html_bytes is None:
                        html_bytes = tf.extractfile(m).read()
                elif name.endswith("/replay_data.js") or name == "replay_data.js":
                    raw = tf.extractfile(m).read().decode("utf-8")
                    prefix = "window.TANIT_REPLAY_DATA = "
                    idx = raw.find(prefix)
                    assert idx >= 0, f"Unexpected replay_data.js format in {ap}"
                    body = raw[idx + len(prefix) :].strip().rstrip(";")
                    obj = json.loads(body)
                    merged_clips.extend(obj.get("clips", []))
                elif "/frames/" in name:
                    fname = Path(name).name
                    with open(frames_dir / fname, "wb") as f_out:
                        shutil.copyfileobj(tf.extractfile(m), f_out)

    merged_clips.sort(key=lambda c: int(c.get("clip_idx", 0)))
    (out_dir / "replay_data.js").write_text(
        "window.TANIT_REPLAY_DATA = " + json.dumps({"clips": merged_clips}, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    assert html_bytes is not None, "Missing index.html in replay archives"
    html_path = out_dir / "index.html"
    html_path.write_bytes(html_bytes)
    print(f"MERGED_REPLAY_STUDIO -> {html_path} ({len(merged_clips)} clips, {len(list(frames_dir.glob('*.jpg')))} thumbnails)")
    return html_path


def concat_mp4s(mp4_paths: list[Path], out_mp4: Path) -> None:
    """Losslessly concatenate per-clip MP4s with ffmpeg stream copy."""
    list_txt = out_mp4.parent / "_concat_list.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in mp4_paths]
    list_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(out_mp4)],
            check=True,
        )
        print(f"MERGED_MP4 -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")
    finally:
        list_txt.unlink(missing_ok=True)


if __name__ == "__main__":
    media = Path("media_raw")
    archives = [media / f"replay_clip{i}.tar.gz" for i in (1, 2, 3) if (media / f"replay_clip{i}.tar.gz").exists()]
    if archives:
        merge_replay_archives(archives, media / "replay_studio")
    mp4s = [media / f"clip{i}_v6.mp4" for i in (1, 2, 3) if (media / f"clip{i}_v6.mp4").exists()]
    if len(mp4s) == 3:
        concat_mp4s(mp4s, media / "tanitroad_realtime_cam_map_extract.mp4")
