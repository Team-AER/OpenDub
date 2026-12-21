"""Local speaker diarization by clustering ECAPA-TDNN embeddings of the transcribed lines.

No pretrained diarization pipeline and no HuggingFace token: every ASR segment is sliced from the
vocals stem, embedded with speechbrain's ``spkrec-ecapa-voxceleb`` speaker encoder, and the
embeddings are grouped by voice with agglomerative clustering (average linkage on cosine
distance). Lines too short for a reliable embedding do not shape the clusters: they join the
nearest cluster centroid afterwards, or take the label of the nearest labelled line when they
cannot be embedded at all (silent or shorter than the encoder can handle).

Average linkage can leave small clusters from changes in delivery. ``min_lines`` enables a
conservative cleanup: a small cluster joins a well-supported voice only when all of its lines
are within the voice-distance threshold of that voice's centroid. Distinct brief appearances
are retained, including when no speaker has enough lines to be well supported.

Optional dependencies (`diarization-local` extra: speechbrain, torch, torchaudio, soundfile,
scipy); all imported lazily so the server boots without them.
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ...models import ASRSegment
from ..base import ConfigField, DiarizationProvider, ProgressFn, ProviderMeta, register

if TYPE_CHECKING:
    import numpy as np

_DEFAULT_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
_SR = 16000  # the encoder's sample rate
_MIN_CLUSTER_SECONDS = 0.5  # shorter lines are too unreliable to seed or shape a cluster
_MIN_EMBED_SECONDS = 0.2  # ...and below this the encoder is not given anything at all
_PAD = 0.05  # context around each line (seconds), never crossing the neighbouring lines
_SILENCE_PEAK = 1e-4  # a slice whose peak is below this is treated as silent


@register
class EcapaClusterDiarization(DiarizationProvider):
    meta = ProviderMeta(
        id="diarization.ecapa_cluster",
        kind="diarization",
        name="ECAPA clustering",
        description=(
            "Works out who speaks each line by grouping lines that sound like the same voice. "
            "Runs locally with speechbrain's ECAPA-TDNN speaker model; no HuggingFace token. "
            "Needs the diarization-local extra."
        ),
        runtime="local",
        fields=[
            ConfigField(
                key="threshold",
                label="Voice distance threshold",
                type="number",
                default=0.55,
                help=(
                    "How different two groups of lines must sound (cosine distance) to count "
                    "as different voices. Lower = more speakers. Ignored when the speaker "
                    "count is fixed."
                ),
            ),
            ConfigField(
                key="num_speakers",
                label="Number of speakers",
                type="number",
                default=0,
                help="Fix the speaker count if known (0 = decide from the threshold).",
            ),
            ConfigField(
                key="min_lines",
                label="Small-cluster size",
                type="number",
                default=4,
                help=(
                    "A group with fewer lines than this joins a larger voice, but only when "
                    "all its lines are within the threshold above of that voice. Clearly "
                    "different brief voices are kept. 0 turns this off. Ignored when the "
                    "speaker count is fixed."
                ),
            ),
            ConfigField(
                key="device", label="Device", type="select", default="auto",
                options=["auto", "cuda", "cpu"],
            ),
            ConfigField(
                key="model",
                label="Speaker encoder",
                type="string",
                default=_DEFAULT_SOURCE,
                help="speechbrain speaker-encoder HuggingFace repo id, or a local directory.",
            ),
        ],
    )

    def available(self, deep: bool = False) -> tuple[bool, str]:
        return self._can_import("speechbrain", "torch", "torchaudio", "soundfile", "scipy")

    async def diarize(
        self, audio: Path, segments: list[ASRSegment], progress: ProgressFn
    ) -> list[str]:
        if not segments:
            return []
        threshold = self.opt_float("threshold", 0.55)
        num_speakers = int(self.opt_float("num_speakers", 0) or 0)
        min_lines = int(self.opt_float("min_lines", 4) or 0)
        device_opt = str(self.opt("device", "auto"))
        source = str(self.opt("model", _DEFAULT_SOURCE))

        def _run() -> list[str]:
            import numpy as np
            import torch
            from speechbrain.inference.speaker import EncoderClassifier

            progress(0.02, "loading vocals")
            wav = _load_mono_16k(audio)

            device = device_opt
            if device in ("", "auto"):
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                device = "cuda:0"  # speechbrain warns about (and then guesses from) a bare 'cuda'
            progress(0.05, f"loading {source} ({device})")
            encoder = EncoderClassifier.from_hparams(source=source, run_opts={"device": device})

            min_samples = int(_MIN_EMBED_SECONDS * _SR)
            embeddings: list[np.ndarray | None] = []
            n = len(segments)
            for i in range(n):
                clip = _slice(wav, segments, i)
                emb: np.ndarray | None = None
                if clip.size >= min_samples and float(np.abs(clip).max()) >= _SILENCE_PEAK:
                    with torch.no_grad():
                        out = encoder.encode_batch(torch.from_numpy(clip)[None, :].to(device))
                    emb = out.reshape(-1).float().cpu().numpy()
                    if not np.isfinite(emb).all():
                        emb = None
                embeddings.append(emb)
                if i % 10 == 9 or i == n - 1:
                    progress(0.05 + 0.85 * (i + 1) / n, f"embedding line {i + 1}/{n}")

            progress(0.92, "clustering voices")
            durations = [s.end - s.start for s in segments]
            return assign_speaker_labels(
                embeddings, durations, threshold, num_speakers, min_lines=min_lines
            )

        labels = await asyncio.to_thread(_run)
        progress(1.0, f"{len(set(labels))} speaker(s)")
        return labels


# ---- audio -----------------------------------------------------------------------------------


def _load_mono_16k(path: Path) -> np.ndarray:
    """Whole wav as a float32 mono array at the encoder's sample rate."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = data.mean(axis=1)
    if sr != _SR:
        import torch
        import torchaudio.functional as F

        wav = F.resample(torch.from_numpy(wav), sr, _SR).numpy()
    return np.ascontiguousarray(wav, dtype=np.float32)


def _slice(wav: np.ndarray, segments: list[ASRSegment], i: int) -> np.ndarray:
    """Samples of line `i` with a little context, clipped so it never includes a neighbour."""
    seg = segments[i]
    start = seg.start - _PAD
    end = seg.end + _PAD
    if i > 0:
        start = max(start, segments[i - 1].end)
    if i + 1 < len(segments):
        end = min(end, segments[i + 1].start)
    start = min(start, seg.start)  # the padding may only grow the slice
    end = max(end, seg.end)
    a = max(0, int(round(start * _SR)))
    b = min(len(wav), int(round(end * _SR)))
    return wav[a:b]


# ---- clustering (pure numpy/scipy; unit-tested with synthetic embeddings) --------------------


def _unit(x: np.ndarray) -> np.ndarray:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def cluster_embeddings(
    embeddings: np.ndarray, threshold: float, num_speakers: int = 0
) -> list[int]:
    """Cluster id (0..k-1, arbitrary order) per row of an [n, d] matrix: agglomerative, average
    linkage on cosine distance, cut at `threshold` — or into exactly `num_speakers` clusters."""
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    n = len(embeddings)
    if n == 0:
        return []
    if n == 1 or num_speakers == 1:
        return [0] * n
    x = _unit(embeddings)
    # Build the condensed distance matrix ourselves: pdist's cosine metric yields NaN for a
    # zero vector, which this keeps at distance 1 from everything.
    dist = np.clip(1.0 - x @ x.T, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    z = linkage(squareform(dist, checks=False), method="average")
    if num_speakers > 0:
        flat = fcluster(z, t=min(num_speakers, n), criterion="maxclust")
    else:
        flat = fcluster(z, t=threshold, criterion="distance")
    return [int(c) - 1 for c in flat]


def assign_speaker_labels(
    embeddings: Sequence[np.ndarray | None],
    durations: Sequence[float],
    threshold: float,
    num_speakers: int = 0,
    min_lines: int = 0,
    min_cluster_seconds: float = _MIN_CLUSTER_SECONDS,
) -> list[str]:
    """One label per line — 'S0', 'S1', ... numbered by first appearance.

    Lines at least `min_cluster_seconds` long that have an embedding define the clusters. Unless
    the speaker count is fixed, clusters with fewer than `min_lines` lines can join a supported
    cluster only when every member is within `threshold` of its centroid. If there is no
    supported cluster or no close match, the small cluster keeps its identity. Shorter lines
    with an embedding join the nearest retained centroid. Lines without an embedding take the
    label of the nearest labelled line (by position, earlier on a tie)."""
    import numpy as np

    n = len(embeddings)
    if n == 0:
        return []
    core = [
        i for i, e in enumerate(embeddings)
        if e is not None and durations[i] >= min_cluster_seconds
    ]
    if not core:  # nothing reliable — cluster whatever embeddings exist
        core = [i for i, e in enumerate(embeddings) if e is not None]

    cluster_of: dict[int, int] = {}
    if core:
        x = _unit(np.stack([embeddings[i] for i in core]))
        ids = cluster_embeddings(x, threshold, num_speakers)
        members: dict[int, list[int]] = {}
        for row, cid in enumerate(ids):
            members.setdefault(cid, []).append(row)
        supported = sorted(cid for cid in members if len(members[cid]) >= min_lines)
        if num_speakers <= 0 and min_lines > 1 and supported:
            # Keep these centroids fixed during cleanup: a sequence of weak merges must
            # not drag a voice toward unrelated speakers and absorb them in turn.
            centers = _unit(np.stack([x[members[cid]].mean(axis=0) for cid in supported]))
            for cid, rows in members.items():
                if cid in supported:
                    continue
                distances = np.clip(1.0 - x[rows] @ centers.T, 0.0, 2.0)
                close = np.flatnonzero(np.all(distances <= threshold, axis=0))
                if close.size:
                    nearest = int(close[np.argmin(distances[:, close].mean(axis=0))])
                    for row in rows:
                        ids[row] = supported[nearest]
            members = {}
            for row, cid in enumerate(ids):
                members.setdefault(cid, []).append(row)
        kept = sorted(members)
        centroids = _unit(np.stack([x[members[cid]].mean(axis=0) for cid in kept]))
        for row, i in enumerate(core):
            cluster_of[i] = ids[row]
        for i, e in enumerate(embeddings):
            if e is None or i in cluster_of:
                continue
            cluster_of[i] = kept[int(np.argmax(centroids @ _unit(e)))]

    labelled = sorted(cluster_of)
    for i in range(n):
        if i in cluster_of:
            continue
        if not labelled:
            cluster_of[i] = 0
        else:
            j = min(labelled, key=lambda j: (abs(j - i), j))
            cluster_of[i] = cluster_of[j]

    names: dict[int, str] = {}
    labels: list[str] = []
    for i in range(n):
        cid = cluster_of[i]
        if cid not in names:
            names[cid] = f"S{len(names)}"
        labels.append(names[cid])
    return labels
