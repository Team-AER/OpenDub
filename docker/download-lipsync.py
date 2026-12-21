"""Download verified inference weights into a host directory for the models volume.

Usage: python3 docker/download-lipsync.py /path/to/lipsync
Requires curl and uv (gdown is run in uv's isolated tool environment).
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import zipfile

LATENT = "https://huggingface.co/ByteDance/LatentSync-1.6/resolve/main/"
VAE = "https://huggingface.co/stabilityai/sd-vae-ft-mse/resolve/main/"
FILES = [
    ("wav2lip/wav2lip_gan.pth", "gdrive:15G3U08c8xsCkOqQxE38Z2XXDnPcOptNk",
     "180cfd49d31d47f195d5bfc62830ffe2c40724b7bbbce6faadc73ac6ab1a3b8e"),
    ("wav2lip/s3fd.pth", "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth",
     "619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543"),
    ("latentsync/latentsync_unet.pt", LATENT + "latentsync_unet.pt",
     "0a478e89eb660f82da4c35dbdde8a5adfb27f99d1b4e50edd03729e1e98316d3"),
    ("latentsync/whisper/tiny.pt", LATENT + "whisper/tiny.pt",
     "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9"),
    ("latentsync/vae/config.json", VAE + "config.json",
     "92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e"),
    ("latentsync/vae/diffusion_pytorch_model.safetensors", VAE + "diffusion_pytorch_model.safetensors",
     "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815"),
    ("latentsync/buffalo_l.zip",
     "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
     "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"),
]


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    root = Path(sys.argv[1]).expanduser().resolve()
    for relative, url, expected in FILES:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and digest(target) == expected:
            print(f"Verified {relative}", flush=True)
            continue
        partial = target.with_suffix(target.suffix + ".part")
        print(f"Downloading {relative}", flush=True)
        if url.startswith("gdrive:"):
            cmd = ["uvx", "--from", "gdown==5.2.0", "gdown", url.split(":", 1)[1],
                   "-O", str(partial)]
        else:
            cmd = ["curl", "-4", "--fail", "--location", "--retry", "3",
                   "--connect-timeout", "20", "--max-time", "1800", url, "-o", str(partial)]
        subprocess.run(cmd, check=True)
        if digest(partial) != expected:
            raise RuntimeError(f"Checksum mismatch: {relative}; existing weights were not replaced")
        partial.replace(target)
        target.chmod(0o644)

    # Inference only needs detection and 2D landmarks, not identity-recognition models.
    destination = root / "latentsync/auxiliary/models/buffalo_l"
    with zipfile.ZipFile(root / "latentsync/buffalo_l.zip") as archive:
        for name in ("det_10g.onnx", "2d106det.onnx"):
            archive.extract(name, destination)
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(0o644)
    print(f"Verified weights are ready in {root}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main()
