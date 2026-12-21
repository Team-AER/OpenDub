#!/usr/bin/env python3
"""Download the demo sources and cut the clips. Usage: fetch.py <manifest.json> <workdir>"""
import json
import subprocess
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
work = Path(sys.argv[2])
src, clips = work / "src", work / "clips"
src.mkdir(parents=True, exist_ok=True)
clips.mkdir(parents=True, exist_ok=True)


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


failed = []
for yt in dict.fromkeys(e["yt"] for e in manifest):
    out = src / f"{yt}.mp4"
    if out.exists() and out.stat().st_size > 0:
        continue
    rc = run([
        "uvx", "yt-dlp", "--force-ipv4", "--js-runtimes", "node", "--no-playlist",
        "-f", "bv*[height<=1080]+ba[language^=ja]/bv*[height<=1080]+ba/b[height<=1080]",
        "-S", "res:1080,vcodec:h264,acodec:m4a",
        "--merge-output-format", "mp4", "--retries", "5", "--fragment-retries", "5",
        "-o", str(src / f"{yt}.%(ext)s"), f"https://www.youtube.com/watch?v={yt}",
    ])
    if rc != 0 or not out.exists():
        failed.append(yt)

for e in manifest:
    s, out = src / f"{e['yt']}.mp4", clips / f"{e['slug']}.mp4"
    if not s.exists():
        continue
    if out.exists() and out.stat().st_size > 0:
        continue
    if e["start"] is None:
        try:
            out.hardlink_to(s)
        except FileExistsError:
            pass
        continue
    tmp = out.with_suffix(".tmp.mp4")
    rc = run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", e["start"], "-to", e["end"],
        "-i", str(s), "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(tmp),
    ])
    if rc == 0:
        tmp.rename(out)
    else:
        failed.append(e["slug"])

print("FAILED:", failed if failed else "none", flush=True)
print("FETCH_DONE", flush=True)
