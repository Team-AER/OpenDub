#!/usr/bin/env python3
"""Verify the exported dubs and print one table row per video."""
import json
import re
import subprocess

man = json.load(open("manifest.json"))
st = json.load(open("state.json"))


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration:stream=codec_type,codec_name,width,height", "-of", "json", path],
        capture_output=True, text=True,
    )
    d = json.loads(out.stdout or "{}")
    v = next((s for s in d.get("streams", []) if s["codec_type"] == "video"), {})
    a = next((s for s in d.get("streams", []) if s["codec_type"] == "audio"), {})
    return (float(d.get("format", {}).get("duration", 0)), v.get("codec_name"), v.get("width"),
            v.get("height"), a.get("codec_name"))


tot = {"seg": 0, "unv": 0, "dur": 0.0, "synth": 0}
for e in man:
    s = st.get(e["slug"], {})
    if s.get("status") != "done":
        print("|", e["slug"], "|", s.get("status"), "|", s.get("error", "")[:60])
        continue
    sd = probe("clips/" + e["slug"] + ".mp4")[0]
    od, vc, w, h, ac = probe("out/" + e["slug"] + ".en-dub.mp4")
    syn = s["stage_detail"]["synthesize"]
    m = re.search(r"synthesized (\d+)/(\d+)", syn)
    f = re.search(r"(\d+) failed", syn)
    voiced, total = int(m.group(1)), int(m.group(2))
    unv = int(f.group(1)) if f else 0
    t = s["timing"]
    tot["seg"] += s["segments"]
    tot["unv"] += unv
    tot["dur"] += sd
    tot["synth"] += t.get("synthesize", 0)
    ok = "ok" if abs(sd - od) < 0.5 and vc == "h264" and ac == "aac" else (
        "CHECK src %.1f out %.1f %s/%s" % (sd, od, vc, ac))
    cols = [e["slug"], e["yt"], "%d:%02d" % (sd // 60, sd % 60), s["segments"], s["speakers"],
            "%d/%d" % (voiced, total), unv] + [t.get(k, "-") for k in
            ("separate", "asr", "translate", "synthesize", "finish")] + ["%sx%s" % (w, h), ok]
    print("| " + " | ".join(str(c) for c in cols) + " |")
print("TOTAL", tot, "hours of video %.2f" % (tot["dur"] / 3600))
