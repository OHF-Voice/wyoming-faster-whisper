"""Tests for --whisper-avg-logprob-cutoff and --whisper-min-words."""

import logging
from types import SimpleNamespace
from typing import Optional

import pytest

from wyoming_faster_whisper.__main__ import _warn_if_logprob_cutoff_positive
from wyoming_faster_whisper.faster_whisper_handler import FasterWhisperTranscriber


def _transcriber(
    cutoff: Optional[float], min_words: int = 1
) -> FasterWhisperTranscriber:
    transcriber = FasterWhisperTranscriber.__new__(FasterWhisperTranscriber)
    transcriber.avg_logprob_cutoff = cutoff
    transcriber.min_words = min_words
    return transcriber


def _segment(text: str, avg_logprob: float) -> SimpleNamespace:
    return SimpleNamespace(text=text, avg_logprob=avg_logprob)


def _kept(transcriber: FasterWhisperTranscriber, *segments) -> list:
    return [s.text for s in transcriber._keep_confident(segments)]


def test_no_cutoff_keeps_everything() -> None:
    assert _kept(_transcriber(None), _segment(" Thanks for watching.", -1.12)) == [
        " Thanks for watching."
    ]


def test_cutoff_drops_low_confidence_segment() -> None:
    assert _kept(
        _transcriber(-0.7),
        _segment(" Turn on the lights.", -0.2),
        _segment(" Thanks for watching.", -1.12),
    ) == [" Turn on the lights."]


def test_cutoff_is_inclusive() -> None:
    assert _kept(_transcriber(-0.7), _segment(" Turn on the lights.", -0.7)) == [
        " Turn on the lights."
    ]


@pytest.mark.parametrize(("min_words", "kept"), [(2, True), (1, False)])
def test_short_segment_skips_cutoff(min_words: int, kept: bool) -> None:
    result = _kept(_transcriber(-0.7, min_words), _segment(" OK.", -0.89))
    assert result == ([" OK."] if kept else [])


def test_default_applies_cutoff_without_spaces() -> None:
    assert not _kept(_transcriber(-0.7), _segment("感谢观看", -1.1))


@pytest.mark.parametrize(("cutoff", "warns"), [(0.7, True), (-0.7, False), (None, False)])
def test_warns_on_positive_cutoff(
    cutoff: Optional[float], warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        _warn_if_logprob_cutoff_positive(cutoff)

    assert bool(caplog.records) == warns
