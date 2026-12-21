"""Domain models — the single source of truth for OpenDub's data shapes.

Mirrored field-for-field (snake_case) in web/src/types.ts. Change both together.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

StageKey = Literal[
    "ingest", "separate", "transcribe", "songs", "translate", "synthesize", "mix", "lipsync",
    "render",
]
STAGE_ORDER: list[StageKey] = [
    "ingest", "separate", "transcribe", "songs", "translate", "synthesize", "mix", "lipsync",
    "render",
]

ProviderKind = Literal[
    "separation", "asr", "diarization", "song_detection", "translation", "tts", "lipsync"
]

# How sung passages are handled. "dub": treat them like dialogue (legacy behaviour).
# "keep_original": keep the source vocals in song spans and dub only the spoken lines.
# Reserved for later: "sing" (dub the song too).
SongMode = Literal["dub", "keep_original"]
ScriptSource = Literal["translation", "english_srt"]
SeparationTarget = Literal["vocals", "dialogue"]

StageStatus = Literal["pending", "queued", "running", "done", "dirty", "error", "skipped"]
JobStatus = Literal["queued", "running", "done", "error", "cancelled"]


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


class StageState(BaseModel):
    status: StageStatus = "pending"
    detail: str = ""
    updated_at: datetime | None = None


class Take(BaseModel):
    id: str = Field(default_factory=lambda: new_id("take"))
    path: str  # relative to project dir, e.g. audio/segments/seg_ab12cd34/take_1.wav
    duration: float = 0.0
    provider_id: str = ""
    rate_factor: float = 1.0  # atempo factor applied during mix to fit the slot
    created_at: datetime = Field(default_factory=now)


class Segment(BaseModel):
    # Defense in depth: an invalid assignment (e.g. None into a str field) fails immediately
    # instead of being persisted and bricking the manifest on the next load.
    model_config = ConfigDict(validate_assignment=True)

    id: str = Field(default_factory=lambda: new_id("seg"))
    start: float
    end: float
    speaker_id: str = ""
    source_text: str = ""
    translated_text: str = ""
    emotion: str = ""  # free-text style hint, e.g. "angry, shouting"
    # Delivery read from the source audio ("loud, animated"; see pipeline/prosody.py) before
    # translation or synthesis. A manual `emotion` wins — see `delivery()`.
    emotion_detected: str = ""
    notes: str = ""
    takes: list[Take] = Field(default_factory=list)
    active_take_id: str | None = None
    translate_dirty: bool = False
    synth_dirty: bool = False
    # Sung-vs-spoken classification. `song_detected`/`song_score` are written only by the songs
    # stage; `song_override` only by PATCH /segments (None = follow detection), so re-detection
    # never clobbers a manual choice.
    song_detected: bool = False
    song_score: float | None = None

    def delivery(self) -> str:
        """The style hint handed to translation and TTS: the manual `emotion`, else what the
        source audio sounded like."""
        return self.emotion.strip() or self.emotion_detected
    song_override: bool | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def is_song(self) -> bool:
        return self.song_override if self.song_override is not None else self.song_detected

    def active_take(self) -> Take | None:
        for t in self.takes:
            if t.id == self.active_take_id:
                return t
        return None


class Speaker(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    id: str = Field(default_factory=lambda: new_id("spk"))
    name: str
    color: str  # hex from SPEAKER_PALETTE
    reference_path: str | None = None  # speakers/<id>/reference.wav


# Stored on each new speaker. The web UI ignores it and colours speakers from its theme palette
# (--spk-1 … --spk-8 in web/src/theme.css) by cast order.
SPEAKER_PALETTE = [
    "#4c9be8", "#50c878", "#e8b84c", "#b47ce8",
    "#4ccfe8", "#e87cb0", "#a3e84c", "#e89a4c",
]


class ProviderChoice(BaseModel):
    provider_id: str
    options: dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    separation: ProviderChoice = ProviderChoice(provider_id="separation.passthrough")
    asr: ProviderChoice = ProviderChoice(provider_id="asr.mock")
    diarization: ProviderChoice = ProviderChoice(provider_id="diarization.single_speaker")
    song_detection: ProviderChoice = ProviderChoice(provider_id="song_detection.heuristic")
    translation: ProviderChoice = ProviderChoice(provider_id="translation.mock")
    tts: ProviderChoice = ProviderChoice(provider_id="tts.mock")
    lipsync: ProviderChoice = ProviderChoice(provider_id="lipsync.none")

    def choice(self, kind: ProviderKind) -> ProviderChoice:
        return getattr(self, kind)


class MediaInfo(BaseModel):
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    has_audio: bool = True


class SongRegion(BaseModel):
    """A sung time span (seconds) that may lie outside any transcribed segment. Re-detection
    replaces only "auto" regions."""

    start: float
    end: float
    source: Literal["auto", "manual"] = "auto"


GlossaryKind = Literal["name", "place", "group", "term"]


class GlossaryEntry(BaseModel):
    """One fixed rendering for a name or term that recurs across the project's lines.

    Built once by the translation provider's first pass over every source line, then curated by
    the user. Every translation prompt carries the whole glossary so a name is spelled the same
    way in line 3 and line 150."""

    source: str  # as written in the source lines, e.g. 内田 / リップリップ
    target: str  # the one spelling the dub uses, e.g. Uchida / LipLip
    kind: GlossaryKind = "name"
    # How the dub should *say* `target` when the spelling alone misleads the TTS: a respelling
    # ("oo-CHEE-dah") or a phoneme string the TTS provider understands. Substituted for `target`
    # in the text sent to synthesis; empty = speak the spelling as written.
    pronunciation: str = ""
    notes: str = ""


class SubtitleCue(BaseModel):
    index: int
    start: float
    end: float
    text: str


class Project(BaseModel):
    # Snapshot of the on-disk state when this instance was loaded with store.load(track=True)
    # (and refreshed on every store.save_merged). Lets job checkpoints re-apply user edits that
    # landed on disk while the job held a stale copy. Not serialized; not part of the contract.
    _checkpoint_base: dict[str, Any] | None = PrivateAttr(default=None)

    id: str = Field(default_factory=lambda: new_id("prj"))
    name: str
    created_at: datetime = Field(default_factory=now)
    source_filename: str = ""
    source_lang: str = "ja"
    target_lang: str = "en"
    script_source: ScriptSource = "translation"
    subtitle_filename: str = ""
    subtitle_cues: list[SubtitleCue] = Field(default_factory=list)
    subtitle_warnings: list[str] = Field(default_factory=list)
    # Original diarized ASR lines retained independently of consolidated English segments.
    # Source fields only (no English or takes); replacement SRTs remap against these boundaries.
    subtitle_source_segments: list[Segment] = Field(default_factory=list)
    media: MediaInfo | None = None
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    stages: dict[str, StageState] = Field(default_factory=dict)
    speakers: list[Speaker] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    song_mode: SongMode = "dub"
    song_regions: list[SongRegion] = Field(default_factory=list)
    # Semantics of the last successfully produced stems, independent of selected settings.
    # Legacy manifests contain singing and speech together in vocals.wav.
    separation_target: SeparationTarget = "vocals"
    # Original vocals that no segment covers (singing, laughs, shouts — or lines the ASR missed)
    # are kept in the mix at the bed level instead of going silent. Missed *dialogue* then plays
    # in the source language, so it can be switched off per project.
    keep_untranscribed_vocals: bool = True
    # The spans (seconds) the last mix kept that way; written by the mix stage only.
    untranscribed_vocal_spans: list[tuple[float, float]] = Field(default_factory=list)
    # Fixed renderings for recurring names/terms (see GlossaryEntry). Filled by the translate
    # stage's first pass when empty; user edits via PATCH /projects win from then on.
    glossary: list[GlossaryEntry] = Field(default_factory=list)

    def stage(self, key: StageKey) -> StageState:
        return self.stages.setdefault(key, StageState())

    def keeps_original(self, seg: Segment) -> bool:
        """The single gate for "this line plays the original audio instead of a dub": used by
        translate/synthesize/mix, the orchestrator's dirty checks, regenerate and the UI."""
        return (
            self.separation_target == "vocals"
            and self.song_mode == "keep_original"
            and seg.is_song
        )

    def segment(self, sid: str) -> Segment | None:
        return next((s for s in self.segments if s.id == sid), None)

    def speaker(self, spid: str) -> Speaker | None:
        return next((s for s in self.speakers if s.id == spid), None)

    def mark_downstream_dirty(self, after: StageKey) -> None:
        """Mark every later stage that is `done` or `error` as dirty. In subtitle-script mode
        translate is set to `skipped` instead."""
        for key in STAGE_ORDER[STAGE_ORDER.index(after) + 1 :]:
            st = self.stage(key)
            if key == "translate" and self.script_source == "english_srt":
                st.status = "skipped"
                st.detail = "English script supplied by SRT subtitles"
                st.updated_at = now()
                continue
            if st.status in ("done", "error"):
                st.status = "dirty"
                st.updated_at = now()


class ProjectSummary(BaseModel):
    id: str
    name: str
    created_at: datetime
    duration: float = 0.0
    target_lang: str = "en"
    segment_count: int = 0
    stages: dict[str, StageState] = Field(default_factory=dict)


class Job(BaseModel):
    id: str = Field(default_factory=lambda: new_id("job"))
    project_id: str
    kind: Literal["pipeline", "segment", "ingest"]
    stages: list[StageKey] = Field(default_factory=list)
    segment_id: str | None = None
    status: JobStatus = "queued"
    progress: float = 0.0  # 0..1 overall
    stage: StageKey | None = None  # currently running stage
    message: str = ""
    error: str | None = None
    created_at: datetime = Field(default_factory=now)
    started_at: datetime | None = None
    finished_at: datetime | None = None


# ---- provider-facing DTOs ----------------------------------------------------


class ASRSegment(BaseModel):
    start: float
    end: float
    text: str


class SongSegmentInput(BaseModel):
    id: str
    start: float
    end: float
    text: str


class SegmentSongScore(BaseModel):
    sung: bool
    score: float | None = None  # 0..1 confidence that the line is sung


class SongDetection(BaseModel):
    # Keyed by segment id; a segment absent here was not scored (e.g. placeholder text).
    segments: dict[str, SegmentSongScore] = Field(default_factory=dict)
    # Sung spans (seconds) found independently of the transcript; may be empty.
    regions: list[tuple[float, float]] = Field(default_factory=list)


class TranslationRequest(BaseModel):
    text: str
    emotion: str = ""
    speaker_name: str = ""
    duration: float = 0.0  # seconds available in the slot
    context_before: list[str] = Field(default_factory=list)
    context_after: list[str] = Field(default_factory=list)


class TTSRequest(BaseModel):
    text: str
    language: str = "en"
    emotion: str = ""
    target_duration: float = 0.0
    speaker_reference: str | None = None  # absolute path to speaker identity reference wav
    segment_reference: str | None = None  # absolute path to this line's source audio (style/emotion)
    # Transcript of segment_reference (the line's source_text). Lets zero-shot TTS skip its
    # internal ASR pass over the reference clip — which fails on hard audio (e.g. sung lines),
    # collapsing the output-duration estimate to near zero.
    segment_reference_text: str = ""
