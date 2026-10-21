"""F5-TTS reference-text handling (no model needed)."""
from __future__ import annotations

import pytest

from app.providers.tts import f5_tts


def test_kana_detection_marks_japanese_only():
    assert f5_tts._KANA_RE.search("そうかももちろん古代の衣装で")
    assert f5_tts._KANA_RE.search("ランチにするわよ")
    assert not f5_tts._KANA_RE.search("古代")  # kanji alone could be Chinese: left to pinyin
    assert not f5_tts._KANA_RE.search("Welcome to Shimane.")


def test_romanize_japanese_gives_hepburn_romaji():
    pytest.importorskip("pykakasi")
    out = f5_tts._romanize_japanese("そうかももちろん古代の衣装で")
    assert out.isascii() and out == out.lower()
    assert "kodai" in out and "ishou" in out
    assert f5_tts._romanize_japanese("") == ""
