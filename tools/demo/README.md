# Demo batch

These scripts reproduce the workflow described in [the demo notes](../../docs/DEMO_VIDEOS.md).
Run on the Linux host with the OpenDub Compose stack and use a separate working directory
for state, clips and results. The scripts default to the local API at
`http://127.0.0.1:8000/api`. Set `OPENDUB_API` if the binding differs.

Use a manifest of videos you have permission to process. The two checked-in manifests
document the original batches. No video or project state is included.

From the repository root, with Python 3, uv, Node.js, FFmpeg and Docker Compose installed,

```sh
scripts="$PWD/tools/demo"
mkdir -p data/demo/logs
cd data/demo
cp "$scripts/manifest.json" .
# Review the manifest before starting the batch.
python3 "$scripts/fetch.py" manifest.json . >logs/fetch.log 2>&1
python3 "$scripts/orchestrate.py" manifest.json .
python3 "$scripts/stats.py"
```

The orchestrator submits real jobs, manages workers and can cancel jobs under memory pressure.
Use a dedicated instance. The historical migration script `requeue.py` is separate from the
normal workflow. Its explicit deletion flag removes trimmed projects from the API and
deletes their local clips, then rewrites the manifest and state.
