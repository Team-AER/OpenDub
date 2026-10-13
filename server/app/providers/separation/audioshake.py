"""AudioShake Tasks API dialogue/music-effects separation.

Unlike vocal/instrumental models, these targets distinguish spoken dialogue from singing.
API contract: https://developer.audioshake.ai/remove-dialogue-for-dubbing and
https://developer.audioshake.ai/api-reference/openapi.json (verified October 2026).
"""
from __future__ import annotations

import asyncio
import math
import mimetypes
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from .._http import download_file
from ..base import ConfigField, ProgressFn, ProviderMeta, SeparationProvider, register
from ._stems import publish_stems

_API_URL = "https://api.audioshake.ai"
_MODELS = ("dialogue", "music_fx")


@register
class AudioShakeSeparationProvider(SeparationProvider):
    meta = ProviderMeta(
        id="separation.audioshake",
        kind="separation",
        name="AudioShake dialogue (cloud)",
        description=(
            "Separates spoken dialogue from music, singing and effects using AudioShake's "
            "dialogue and music_fx targets. Uploads audio to AudioShake; requires a paid API key."
        ),
        runtime="cloud",
        separation_target="dialogue",
        fields=[
            ConfigField(key="api_key", label="API key", type="secret",
                        help="AudioShake API key (sent as x-api-key)."),
            ConfigField(key="timeout", label="Overall timeout (seconds)", type="number",
                        default=1800,
                        help="Maximum time for upload, separation, download and conversion."),
            ConfigField(key="request_timeout", label="HTTP timeout (seconds)", type="number",
                        default=120),
            ConfigField(key="poll_interval", label="Poll interval (seconds)", type="number",
                        default=5),
        ],
    )

    def available(self, deep: bool = False) -> tuple[bool, str]:
        if not str(self.opt("api_key", "")).strip():
            return False, "api_key not configured"
        return True, "ready"

    async def separate(
        self, audio: Path, vocals_out: Path, background_out: Path, progress: ProgressFn
    ) -> None:
        from ...media.ffmpeg import to_std_wav, wav_duration

        api_key = str(self.opt("api_key", "")).strip()
        if not api_key:
            raise RuntimeError("separation.audioshake: api_key not configured")
        timeout = _positive_option(self, "timeout", 1800)
        request_timeout = _positive_option(self, "request_timeout", 120)
        poll_interval = _positive_option(self, "poll_interval", 5)
        mime = {".wav": "audio/wav", ".flac": "audio/flac"}.get(audio.suffix.lower())
        mime = mime or mimetypes.guess_type(audio.name)[0]
        if not mime or not mime.startswith("audio/"):
            raise ValueError("AudioShake requires an audio file with a recognized format")
        if audio.stat().st_size == 0:
            raise ValueError("AudioShake cannot separate an empty audio file")

        vocals_out.parent.mkdir(parents=True, exist_ok=True)
        background_out.parent.mkdir(parents=True, exist_ok=True)
        try:
            async with asyncio.timeout(timeout):
                duration = await wav_duration(audio)
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError("AudioShake input audio has no valid duration")
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(request_timeout), headers={"x-api-key": api_key},
                ) as client:
                    progress(0.05, "uploading audio to AudioShake")
                    # A file object lets httpx stream multipart data instead of loading an episode.
                    # The API rejects the default application/octet-stream multipart MIME type.
                    with audio.open("rb") as source:
                        response = await client.post(
                            f"{_API_URL}/assets", files={"file": (audio.name, source, mime)},
                        )
                    asset = _json_body(response, "upload")
                    asset_id = _identifier(asset, "upload")
                    progress(0.15, "queuing AudioShake dialogue separation")
                    response = await client.post(
                        f"{_API_URL}/tasks",
                        json={"assetId": asset_id,
                              "targets": [{"model": m, "formats": ["wav"]} for m in _MODELS]},
                    )
                    task = _json_body(response, "create task")
                    task_id = _identifier(task, "create task")
                    while True:
                        targets = _task_targets(task, task_id)
                        completed = sum(t["status"] == "completed" for t in targets.values())
                        progress(0.2 + 0.25 * completed,
                                 f"separating dialogue ({completed}/2 targets complete)")
                        if completed == len(_MODELS):
                            break
                        await asyncio.sleep(poll_interval)
                        response = await client.get(f"{_API_URL}/tasks/{quote(task_id, safe='')}")
                        task = _json_body(response, "check task")
                    urls = {model: _wav_url(targets[model]) for model in _MODELS}

                # Signed download links do not need x-api-key. A separate client prevents
                # leaking the service credential to storage hosts (including redirects).
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(request_timeout), follow_redirects=True,
                ) as downloads:
                    with (
                        TemporaryDirectory(prefix=".audioshake-", dir=vocals_out.parent) as voc_dir,
                        TemporaryDirectory(prefix=".audioshake-", dir=background_out.parent) as bg_dir,
                    ):
                        raw_voc = Path(voc_dir) / "download.wav"
                        raw_bg = Path(bg_dir) / "download.wav"
                        std_voc = Path(voc_dir) / "standard.wav"
                        std_bg = Path(bg_dir) / "standard.wav"
                        progress(0.75, "downloading AudioShake dialogue and music/effects")
                        await download_file(downloads, urls["dialogue"], raw_voc)
                        await download_file(downloads, urls["music_fx"], raw_bg)
                        if not raw_voc.stat().st_size or not raw_bg.stat().st_size:
                            raise RuntimeError("AudioShake returned an empty stem")
                        progress(0.9, "standardizing audio")
                        await to_std_wav(raw_voc, std_voc)
                        await to_std_wav(raw_bg, std_bg)
                        _validate_stems(std_voc, std_bg, duration)
                        # Publish together, restoring earlier stems if either replacement fails.
                        publish_stems([(std_voc, vocals_out), (std_bg, background_out)])
        except httpx.HTTPError as exc:
            raise RuntimeError(f"AudioShake HTTP request failed ({type(exc).__name__})") from exc
        except TimeoutError as exc:
            raise TimeoutError(f"AudioShake separation exceeded {timeout:g}s") from exc
        progress(1.0, "done")


def _validate_stems(dialogue: Path, background: Path, duration: float) -> None:
    """Reject corrupt/truncated results before replacing any existing project audio.

    Conversion normalizes rates and channels. Fifty milliseconds allows small codec/model
    boundary rounding, while an appreciably short stem must not silently truncate a dub.
    This checks duration, not perceptual time alignment or separation quality.
    """
    lengths: list[float] = []
    for model, path in zip(_MODELS, (dialogue, background)):
        try:
            with wave.open(str(path), "rb") as stem:
                if (stem.getframerate(), stem.getnchannels(), stem.getsampwidth()) != (48000, 2, 2):
                    raise RuntimeError(f"AudioShake {model} stem is not 48 kHz stereo PCM16")
                actual = stem.getnframes() / stem.getframerate()
        except (wave.Error, EOFError) as exc:
            raise RuntimeError(f"AudioShake {model} stem is not a valid WAV file") from exc
        if actual <= 0 or abs(actual - duration) > 0.05:
            raise RuntimeError(
                f"AudioShake {model} duration {actual:.3f}s does not match input {duration:.3f}s"
            )
        lengths.append(actual)
    if abs(lengths[0] - lengths[1]) > 0.05:
        raise RuntimeError("AudioShake dialogue and music_fx stem durations do not match")


def _positive_option(provider: AudioShakeSeparationProvider, key: str, default: float) -> float:
    try:
        value = float(provider.opt(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"AudioShake {key} must be a positive finite number") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"AudioShake {key} must be a positive finite number")
    return value


def _json_body(response: httpx.Response, operation: str) -> dict[str, Any]:
    if not response.is_success:
        raise RuntimeError(f"AudioShake {operation} HTTP error {response.status_code}")
    try:
        body = response.json()
    except ValueError:
        raise RuntimeError(f"AudioShake {operation} returned invalid JSON") from None
    if not isinstance(body, dict):
        raise RuntimeError(f"AudioShake {operation} returned an invalid response")
    if body.get("error") or body.get("status") in ("error", "failed"):
        raise RuntimeError(f"AudioShake {operation} failed")
    return body


def _identifier(body: dict[str, Any], operation: str) -> str:
    value = body.get("id")
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"AudioShake {operation} response is missing a valid id")
    return value


def _task_targets(task: dict[str, Any], task_id: str) -> dict[str, dict[str, Any]]:
    if _identifier(task, "task") != task_id:
        raise RuntimeError("AudioShake returned a different task id")
    raw = task.get("targets")
    if not isinstance(raw, list):
        raise RuntimeError("AudioShake task response is missing targets")
    targets: dict[str, dict[str, Any]] = {}
    for target in raw:
        if not isinstance(target, dict) or target.get("model") not in _MODELS:
            raise RuntimeError("AudioShake task returned an unexpected target")
        model = target["model"]
        if model in targets:
            raise RuntimeError(f"AudioShake task returned duplicate {model} targets")
        status = target.get("status")
        if status == "error":
            error = target.get("error")
            detail = error.get("message", "unknown error") if isinstance(error, dict) else error
            raise RuntimeError(f"AudioShake {model} target failed: {str(detail)[:300]}")
        if status not in ("processing", "completed"):
            raise RuntimeError(f"AudioShake {model} target has an invalid status")
        targets[model] = target
    if set(targets) != set(_MODELS):
        raise RuntimeError("AudioShake task must contain both dialogue and music_fx targets")
    return targets


def _wav_url(target: dict[str, Any]) -> str:
    model = target["model"]
    output = target.get("output")
    if not isinstance(output, list):
        raise RuntimeError(f"AudioShake {model} target is missing output files")
    if any(not isinstance(item, dict) for item in output):
        raise RuntimeError(f"AudioShake {model} target has invalid output files")
    wav = [item for item in output if item.get("format") == "wav"]
    if len(wav) != 1:
        raise RuntimeError(f"AudioShake {model} target must have exactly one WAV output")
    link = wav[0].get("link")
    if not isinstance(link, str):
        raise RuntimeError(f"AudioShake {model} WAV output is missing a download link")
    try:
        parsed = urlsplit(link)
        valid = parsed.scheme == "https" and parsed.hostname and not parsed.username
    except ValueError:
        valid = False
    if not valid:
        raise RuntimeError(f"AudioShake {model} WAV output has an invalid download link")
    return link
