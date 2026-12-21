"""Readiness must reflect the files used by actual lip-sync inference."""
from pathlib import Path
import sys

from app.providers.lipsync.latentsync import LatentSyncProvider
from app.providers.lipsync.wav2lip import Wav2LipProvider


def touch(root: Path, relative: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_latentsync_requires_checkpoint_config_and_interpreter(tmp_path):
    touch(tmp_path, "scripts/inference.py")
    options = {"repo_dir": str(tmp_path), "python_bin": sys.executable}
    assert "checkpoint" in LatentSyncProvider(options).available()[1]
    touch(tmp_path, "checkpoints/latentsync_unet.pt")
    assert "unet_config" in LatentSyncProvider(options).available()[1]
    touch(tmp_path, "configs/unet/stage2.yaml")
    assert LatentSyncProvider(options).available()[0]
    options["python_bin"] = str(tmp_path / "missing-python")
    assert not LatentSyncProvider(options).available()[0]


def test_wav2lip_requires_face_detector_and_interpreter(tmp_path):
    touch(tmp_path, "inference.py")
    checkpoint = touch(tmp_path, "wav2lip_gan.pth")
    options = {
        "repo_dir": str(tmp_path), "checkpoint": str(checkpoint), "python_bin": sys.executable,
    }
    assert "s3fd.pth" in Wav2LipProvider(options).available()[1]
    touch(tmp_path, "face_detection/detection/sfd/s3fd.pth")
    assert Wav2LipProvider(options).available()[0]
    options["python_bin"] = str(tmp_path / "missing-python")
    assert not Wav2LipProvider(options).available()[0]
