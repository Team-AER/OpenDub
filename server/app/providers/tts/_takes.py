"""Take selection shared by the sampling TTS providers (Chatterbox, IndexTTS): measure how much
of a candidate is actually speech and score how well that fits the line's slot. Pure numpy; the
IndexTTS runner imports this file standalone from its own environment."""
from __future__ import annotations

import math
from typing import Any

MAX_TAKES = 8
SPEECH_FLOOR_DB = -45.0  # edge threshold, same as the mix stage's silence trim
RUNAWAY_FACTOR = 3.0  # speech this many times the slot (+3 s) is a hallucination loop


def speech_span(wav: Any, sr: int, floor_db: float = SPEECH_FLOOR_DB) -> tuple[float, float]:
    """(lead-in seconds, spoken seconds) of a mono float array: the stretch between the first
    and last sample above `floor_db` dBFS peak — what survives the mix stage's edge trim."""
    import numpy as np

    idx = np.flatnonzero(np.abs(wav) > 10 ** (floor_db / 20))
    if len(idx) == 0:
        return 0.0, 0.0
    return float(idx[0] / sr), float((idx[-1] - idx[0] + 1) / sr)


def fit_score(speech: float, target: float, text: str) -> float:
    """How far a candidate's spoken length is from the slot, as |ln(speech / target)|; inf for a
    near-silent take or a hallucination loop that ran far past the slot. No slot known → 0."""
    if speech < 0.15 and len(text.strip()) > 3:
        return math.inf
    if target <= 0:
        return 0.0
    if speech > RUNAWAY_FACTOR * target + 3.0:
        return math.inf
    return abs(math.log(max(speech, 1e-3) / target))
