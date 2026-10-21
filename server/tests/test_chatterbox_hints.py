"""Chatterbox delivery-hint and take-selection logic (no model needed)."""
from __future__ import annotations

import math

import numpy as np

from app.providers.base import REGISTRY, load_all
from app.providers.tts import chatterbox as cb


def test_registered_with_cheap_availability_probe():
    load_all()
    cls = REGISTRY["tts.chatterbox"]
    assert cls.meta.kind == "tts" and cls.meta.runtime == "local"
    ok, reason = cls().available()
    assert isinstance(ok, bool) and reason


def test_no_hint_keeps_base_knobs():
    assert cb.delivery_knobs("", 0.5, 0.5) == (0.5, 0.5)
    assert cb.delivery_knobs("neutral narration", 0.5, 0.5) == (0.5, 0.5)


def test_loud_words_raise_exaggeration_and_lower_cfg():
    ex, cfg = cb.delivery_knobs("loud, animated", 0.5, 0.5)
    assert ex > 0.5 and cfg < 0.5
    ex_loud, _ = cb.delivery_knobs("loud", 0.5, 0.5)
    ex_shout, _ = cb.delivery_knobs("shouting", 0.5, 0.5)
    assert ex_shout > ex_loud > 0.5


def test_soft_words_lower_exaggeration():
    ex, cfg = cb.delivery_knobs("whispering, slow", 0.5, 0.5)
    assert ex < 0.5 and cfg >= 0.5
    assert cb.delivery_knobs("Whispering", 0.5, 0.5) == cb.delivery_knobs("whispering", 0.5, 0.5)


def test_knobs_stay_in_the_stable_ranges():
    ex, cfg = cb.delivery_knobs("shouting, screaming, furious, fast", 0.9, 0.2)
    assert ex == cb.EXAGGERATION_RANGE[1] and cfg == cb.CFG_RANGE[0]
    ex, cfg = cb.delivery_knobs("whispering, flat, bored, slow", 0.2, 0.8)
    assert ex == cb.EXAGGERATION_RANGE[0] and cfg == cb.CFG_RANGE[1]


def test_pace_nudge_moves_towards_the_slot_within_a_band():
    base = 0.5
    assert cb.pace_nudge(base, base, ratio=1.4) > base  # ran long: quicker next time
    assert cb.pace_nudge(base, base, ratio=0.6) < base  # came up short: slower
    ex = base
    for _ in range(10):
        ex = cb.pace_nudge(ex, base, ratio=0.5)
    assert ex == round(base - cb._PACE_NUDGE_MAX, 3)
    ex = 0.9
    for _ in range(10):
        ex = cb.pace_nudge(ex, 0.9, ratio=2.0)
    assert ex == cb.EXAGGERATION_RANGE[1]


def test_speech_span_trims_silent_edges():
    sr = 1000
    wav = np.zeros(3000, dtype=np.float32)
    wav[500:2500] = 0.3
    lead, speech = cb.speech_span(wav, sr)
    assert lead == 0.5 and speech == 2.0
    assert cb.speech_span(np.zeros(100, dtype=np.float32), sr) == (0.0, 0.0)


def test_fit_score_prefers_takes_near_the_slot():
    assert cb.fit_score(2.0, 2.0, "hello there") == 0.0
    assert cb.fit_score(2.4, 2.0, "hello there") < cb.fit_score(3.0, 2.0, "hello there")
    assert cb.fit_score(1.6, 2.0, "hello there") < cb.fit_score(1.0, 2.0, "hello there")
    assert cb.fit_score(2.0, 0.0, "no slot known") == 0.0
    assert math.isinf(cb.fit_score(0.05, 2.0, "hello there"))  # near-silent take
    assert math.isinf(cb.fit_score(12.0, 2.0, "hello there"))  # hallucination loop
    assert not math.isinf(cb.fit_score(0.1, 0.2, "Hi"))  # a one-word line can be that short
