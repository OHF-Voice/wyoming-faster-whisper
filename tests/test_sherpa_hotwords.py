"""Tests for turning a prompt into sherpa-onnx hotwords.

These use a tiny tokens.txt and a stand-in recognizer: what is under test is the
tokenization and the stream setup, and the models are hundreds of megabytes.
"""

from pathlib import Path
from typing import List, Optional

import pytest

# Skip the whole module unless sherpa-onnx is installed.
pytest.importorskip("sherpa_onnx")

from wyoming_faster_whisper.sherpa_handler import (  # noqa: E402
    _BEAM_LENGTH_REWARD,
    SherpaTranscriber,
    _SentencePieceBpe,
    _spellings,
    _supports_hotwords,
    prompt_to_hotwords,
)

# In a SentencePiece BPE model a piece's id is its merge rank: "▁Li" (6) is
# merged before "cht" (9), which is what makes "Licht" "▁Li cht".
_TOKENS = """<unk> 0
▁ 1
L 2
i 3
c 4
h 5
▁Li 6
ch 7
t 8
cht 9
▁a 10
u 11
s 12
▁au 13
▁aus 14
▁L 15
ic 16
ht 17
<blk> 18
"""


@pytest.fixture(name="bpe")
def fixture_bpe(tmp_path: Path) -> _SentencePieceBpe:
    tokens = tmp_path / "tokens.txt"
    tokens.write_text(_TOKENS, encoding="utf-8")
    return _SentencePieceBpe(tokens)


def test_encode_merges_by_rank(bpe: _SentencePieceBpe) -> None:
    # Not "▁L ic ht": those pieces exist, but rank below the merges that win.
    assert bpe.encode("Licht") == ["▁Li", "cht"]
    assert bpe.encode("Licht aus") == ["▁Li", "cht", "▁aus"]


def test_encode_keeps_unknown_characters(bpe: _SentencePieceBpe) -> None:
    tokens = bpe.encode("Licht°")
    assert tokens == ["▁Li", "cht", "°"]
    assert "°" not in bpe


def test_hotwords_are_split_at_punctuation(bpe: _SentencePieceBpe) -> None:
    assert prompt_to_hotwords("Licht aus. Licht, Licht aus!", bpe) == [
        "▁Li cht ▁aus",
        "▁Li cht",
    ]


def test_single_tokens_are_dropped(bpe: _SentencePieceBpe) -> None:
    # "aus" alone is one token: a common word, and boosting it bends speech.
    assert prompt_to_hotwords("aus. Licht", bpe) == ["▁Li cht"]


def test_phrases_are_cut_at_unknown_tokens(bpe: _SentencePieceBpe) -> None:
    # The part before "°" is kept; "▁aus" after it is a single token.
    assert prompt_to_hotwords("Licht° aus", bpe) == ["▁Li cht"]


def test_numbers_keep_their_word_start(bpe: _SentencePieceBpe) -> None:
    # The model emits "23" as "▁ 2 3", so a number stays in its phrase; only a
    # word start left dangling at the end of a cut phrase is dropped.
    tokens = _SentencePieceBpe.__new__(_SentencePieceBpe)
    tokens.ranks = dict(bpe.ranks, **{"2": 100, "3": 101})
    assert tokens.encode("Licht 23") == ["▁Li", "cht", "▁", "2", "3"]
    assert prompt_to_hotwords("Licht 23 aus", tokens) == ["▁Li cht ▁ 2 3 ▁aus"]
    assert prompt_to_hotwords("Licht +", tokens) == ["▁Li cht"]
    # A number on its own is no hotword.
    assert prompt_to_hotwords("Licht. 23.", tokens) == ["▁Li cht"]


def test_unknown_tokens_mid_word_do_not_start_a_hotword(
    bpe: _SentencePieceBpe,
) -> None:
    # "cht" follows the unknown "x" but does not start a word, so it is no
    # hotword: sherpa-onnx only takes pre-split tokens that start with "▁".
    assert prompt_to_hotwords("Lixcht", bpe) == []


def test_spellings() -> None:
    # Sentence start: the model capitalizes, the token differs.
    assert _spellings("kitchen light") == ["kitchen light", "Kitchen light"]
    assert _spellings(" Kitchen ") == ["Kitchen"]
    # German fine-tunes of Parakeet write "ß" as "ss".
    assert _spellings("weißes Licht") == [
        "weißes Licht",
        "Weißes Licht",
        "weisses Licht",
        "Weisses Licht",
    ]
    assert _spellings("") == [""]


def test_capitalized_spelling_is_a_hotword_too(bpe: _SentencePieceBpe) -> None:
    tokens = _SentencePieceBpe.__new__(_SentencePieceBpe)
    tokens.ranks = dict(bpe.ranks, **{"l": 100, "▁l": 101, "▁li": 102})
    assert prompt_to_hotwords("licht", tokens) == ["▁li cht", "▁Li cht"]


def test_empty_prompt(bpe: _SentencePieceBpe) -> None:
    assert prompt_to_hotwords("", bpe) == []
    assert prompt_to_hotwords(" . , ", bpe) == []


# -----------------------------------------------------------------------------


class FakeStream:
    def __init__(self, hotwords: Optional[str]) -> None:
        self.hotwords = hotwords
        self.options: dict = {}

    def set_option(self, key: str, value: str) -> None:
        self.options[key] = value


class FakeRecognizer:
    def __init__(self) -> None:
        self.streams: List[FakeStream] = []

    def create_stream(self, hotwords: Optional[str] = None) -> FakeStream:
        stream = FakeStream(hotwords)
        self.streams.append(stream)
        return stream


def _transcriber(bpe: Optional[_SentencePieceBpe]) -> SherpaTranscriber:
    transcriber = SherpaTranscriber.__new__(SherpaTranscriber)
    transcriber.recognizer = FakeRecognizer()
    transcriber.bpe = bpe
    transcriber._hotwords_cache = {}
    return transcriber


def test_stream_gets_hotwords_and_length_reward(bpe: _SentencePieceBpe) -> None:
    transcriber = _transcriber(bpe)
    stream = transcriber._create_stream("Licht aus. Licht")

    assert stream.hotwords == "▁Li cht ▁aus/▁Li cht"
    assert stream.options == {"length_reward": str(_BEAM_LENGTH_REWARD)}


def test_beam_search_without_prompt_still_gets_length_reward(
    bpe: _SentencePieceBpe,
) -> None:
    # Beam search returns empty transcripts without it, hotwords or not.
    transcriber = _transcriber(bpe)
    for prompt in (None, "aus"):
        stream = transcriber._create_stream(prompt)
        assert stream.hotwords is None
        assert stream.options == {"length_reward": str(_BEAM_LENGTH_REWARD)}


def test_greedy_search_is_left_alone() -> None:
    transcriber = _transcriber(None)
    stream = transcriber._create_stream("Licht aus")

    assert stream.hotwords is None
    assert stream.options == {}


def test_hotwords_are_built_once_per_prompt(
    bpe: _SentencePieceBpe, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: List[str] = []
    encode = bpe.encode

    def counting_encode(text: str) -> List[str]:
        calls.append(text)
        return encode(text)

    monkeypatch.setattr(bpe, "encode", counting_encode)
    transcriber = _transcriber(bpe)

    transcriber._create_stream("Licht aus")
    transcriber._create_stream("Licht aus")
    assert calls == ["Licht aus"]

    transcriber._create_stream("Licht")
    assert calls == ["Licht aus", "Licht"]


@pytest.mark.parametrize(
    ("version", "supported"),
    [
        ("1.13.8", False),
        ("2.0.1", False),
        ("2.0.2", True),
        ("2.0.3", True),
        ("2.1.0.dev20261201", True),
        ("10.0", True),
    ],
)
def test_supports_hotwords(version: str, supported: bool) -> None:
    assert _supports_hotwords(version) == supported
