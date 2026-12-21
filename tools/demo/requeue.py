#!/usr/bin/env python3
"""Replace the trimmed projects with whole-video ones and add the extra episodes."""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

API = os.environ.get("OPENDUB_API", "http://127.0.0.1:8000/api")
if __name__ != "__main__" or sys.argv[1:] != ["--delete-trimmed-projects"]:
    raise SystemExit("This deletes trimmed demo projects and clips. "
                     "Pass --delete-trimmed-projects to proceed.")
manifest = json.loads(Path("manifest.json").read_text())
state = json.loads(Path("state.json").read_text())
Path("manifest.trimmed.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

for entry in manifest:
    if entry["start"] is None:
        continue
    slug = entry["slug"]
    st = state.pop(slug, None)
    if st and st.get("pid"):
        req = urllib.request.Request(API + "/projects/" + st["pid"], method="DELETE")
        print("deleted", slug, st["pid"], urllib.request.urlopen(req, timeout=120).read().decode())
    Path("clips", slug + ".mp4").unlink(missing_ok=True)
state.pop("_ollama_released", None)
state.pop("_summary", None)

# c11 and c14 are the same videos as f06 and f01, so the whole-video projects cover them.
new = [dict(e, start=None, end=None) for e in manifest if e["slug"] not in ("c11-ruri", "c14-uma")]
extras = [
    ("x01-uma-s1e1", "Demo episode — Uma Musume season 1 ep 1", "8mQo7qk72tg"),
    ("x02-uma-s2e1", "Demo episode — Uma Musume season 2 ep 1", "md-Y7rFXxeA"),
    ("x03-uma-s3e1", "Demo episode — Uma Musume season 3 ep 1", "MIAMVvbdwfo"),
    ("x04-grandblue-s2e1", "Demo episode — Grand Blue Dreaming S2 ep 1", "L-kcXE8oKQ4"),
    ("x05-grandblue-s3e1", "Demo episode — Grand Blue Dreaming S3 ep 1", "ysE7k73Xh0U"),
    ("x06-uma-rttt-ep2", "Demo episode — Uma Musume ROAD TO THE TOP ep 2", "0jev2Uv37F8"),
    ("x07-uma-rttt-ep3", "Demo episode — Uma Musume ROAD TO THE TOP ep 3", "A42wNP1DJho"),
    ("x08-uma-rttt-ep4", "Demo episode — Uma Musume ROAD TO THE TOP ep 4", "RIDl7x_gFGE"),
]
new += [{"slug": s, "name": n, "yt": y, "start": None, "end": None, "kind": "long"}
        for s, n, y in extras]
for entry in new:
    target = Path("clips", entry["slug"] + ".mp4")
    download = Path("src", entry["yt"] + ".mp4")
    if not target.exists() and download.exists():
        target.hardlink_to(download)
Path("manifest.json").write_text(json.dumps(new, indent=1, ensure_ascii=False))
Path("state.json").write_text(json.dumps(state, indent=1, ensure_ascii=False))

# Let pipeline jobs left over from the stopped run finish before the orchestrator restarts.
while True:
    jobs = json.loads(urllib.request.urlopen(API + "/jobs", timeout=120).read())
    active = [j for j in jobs if j["status"] in ("queued", "running") and j["kind"] != "ingest"]
    if not active:
        break
    print("waiting for", [(j["project_id"], j["stages"]) for j in active], flush=True)
    time.sleep(5)
print("kept:", {k: (v["status"], v["done"]) for k, v in state.items()})
print("manifest:", len(new), "entries")
