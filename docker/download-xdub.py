"""Download optional X-Dub preview weights (~30 GB), pinned and SHA-256 verified.

Usage: python3 docker/download-xdub.py /path/to/lipsync/xdub
Requires curl. Existing verified files are reused; partial downloads resume.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(root):
    entries = json.loads(Path(__file__).with_name("xdub-models.json").read_text())
    for entry in entries:
        target = root / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and digest(target) == entry["sha256"]:
            print(f"Verified {entry['path']}", flush=True)
            continue
        partial = target.with_suffix(target.suffix + ".part")
        print(f"Downloading {entry['path']}", flush=True)
        subprocess.run([
            "curl", "-4", "--fail", "--location", "--retry", "3", "--continue-at", "-",
            "--connect-timeout", "20", "--max-time", "3600", entry["url"], "-o", str(partial),
        ], check=True)
        if digest(partial) != entry["sha256"]:
            raise RuntimeError(f"Checksum mismatch: remove {partial} before retrying")
        partial.replace(target)
        target.chmod(0o644)
    print(f"X-Dub weights ready in {root}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).expanduser().resolve())
