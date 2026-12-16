"""Constants."""

import re
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Optional, Union


class SttLibrary(str, Enum):
    """Speech-to-text library."""

    AUTO = "auto"
    FASTER_WHISPER = "faster-whisper"
    TRANSFORMERS = "transformers"
    SHERPA = "sherpa"
    ONNX_ASR = "onnx-asr"
    FUNASR = "funasr"
    QWEN3_ASR = "qwen3-asr"


AUTO_LANGUAGE = "auto"
AUTO_MODEL = "auto"

# Where to look for Home Assistant when biasing toward its names.
HASS_API_URL = "http://homeassistant.local:8123/api"


# Home Assistant's own tag parser splits on either separator, so we do too.
_SEPARATORS = re.compile(r"[-_]")


def normalize_language_tag(code: str) -> str:
    """Lower-case a language tag and settle on "-" as the separator.

    "zh_HK" -> "zh-hk". The tables below are keyed by full tag, so a client using
    the underscore form would otherwise miss the entry and fall back to the base
    language -- which for Hong Kong silently means Mandarin instead of Cantonese.
    """
    return _SEPARATORS.sub("-", code.lower(), count=1)


def base_language(code: str) -> str:
    """Strip the region from a language tag and lower-case it.

    "en-US" -> "en". Used where a backend or model is selected by bare language:
    Home Assistant sends back the tag we advertised, but the --language option is
    typed by hand and other Wyoming clients send whatever they like.
    """
    return _SEPARATORS.split(code.lower(), maxsplit=1)[0]


def canonical_language_code(code: str) -> str:
    """Upper-case the region of a language tag, as Home Assistant writes it.

    "zh-hk" -> "zh-HK". Bare codes are returned unchanged. Script subtags
    (e.g. "sr-Latn") would be mangled, but no backend here reports one.
    """
    language, separator, region = code.partition("-")
    return f"{language}{separator}{region.upper()}"


# ---------------------------------------------------------------------------
# Backend language support
#
# Each set below lists the languages a backend's *default* model family can
# transcribe. build_info reports them to Home Assistant, so they are written in
# the tag form HA's matcher (homeassistant.util.language) compares against:
# bare ISO-639-1 codes, plus a region qualifier only where the region selects
# genuinely different model behaviour.
#
# The region qualifier matters for exactly one case today. HA's matcher treats
# "yue" and "zh" as unrelated languages, so a Cantonese-capable backend that
# only advertises "yue" is invisible to HA's zh-HK pipeline -- home-assistant/
# intents ships zh-CN/zh-HK/zh-TW and no bare "zh" or "yue" at all. Advertising
# "zh-HK" instead scores an exact region match, so a zh-HK pipeline reaches
# Cantonese while zh-CN/zh-TW still fall through to Mandarin via "zh".
# ---------------------------------------------------------------------------

# SenseVoice (FunASR) can be told to decode these languages explicitly;
# otherwise it auto-detects. Maps the locale-style codes that Home Assistant /
# intent-sentences use (e.g. "zh-CN") onto the base SenseVoice language.
_SENSE_VOICE_LANGUAGES = {
    "zh": "zh",
    "zh-cn": "zh",
    "zh-tw": "zh",
    "zh-hk": "yue",  # Hong Kong audio is typically Cantonese
    "yue": "yue",
    "ja": "ja",
    "ko": "ko",
    "en": "en",
}


def sense_voice_language(language: Optional[str]) -> Optional[str]:
    """Normalize a language code to a SenseVoice language, or None if unsupported."""
    if not language:
        return None

    # Prefer exact matches (zh-HK is Cantonese), then accept region tags
    # like ja-JP and ko-KR the same way as their bare language codes.
    code = normalize_language_tag(language)
    return _SENSE_VOICE_LANGUAGES.get(code) or _SENSE_VOICE_LANGUAGES.get(
        base_language(code)
    )


# Advertised form of the keys above (regions upper-cased, as HA writes them).
SENSE_VOICE_LANGUAGES = {
    "en",
    "ja",
    "ko",
    "yue",
    "zh",
    "zh-CN",
    "zh-HK",
    "zh-TW",
}

# Language names Qwen3-ASR was trained to accept in the forced-language suffix.
# These live here rather than next to the decoder in qwen3_asr_handler so that
# build_info can report the supported codes without importing onnxruntime.
_QWEN3_ASR_LANGUAGE_NAMES = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "fr": "French",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
    # Hong Kong audio is typically Cantonese, matching SenseVoice above. Without
    # this entry the locale fallback below strips the region and forces
    # Mandarin, silently losing Cantonese on a model that supports it.
    "zh-hk": "Cantonese",
}


def qwen3_asr_language(language: Optional[str]) -> Optional[str]:
    """Normalize a language code to a Qwen3-ASR language name, or None."""
    if not language:
        return None

    code = normalize_language_tag(language)
    name = _QWEN3_ASR_LANGUAGE_NAMES.get(code)
    if name is None:
        # Accept locale-style codes like "en-US" or "zh-CN".
        name = _QWEN3_ASR_LANGUAGE_NAMES.get(base_language(code))

    return name


# Advertised form of the keys above (regions upper-cased, as HA writes them).
QWEN3_ASR_LANGUAGES = {
    canonical_language_code(code) for code in _QWEN3_ASR_LANGUAGE_NAMES
}

# sherpa's offline default: Fluid Speech Pro (FLUID_MODEL below), a fine-tune of
# NeMo Parakeet TDT 0.6b v3 with the same 25 languages, for English as well.
PARAKEET_LANGUAGES = {
    "bg",
    "hr",
    "cs",
    "da",
    "nl",
    "en",
    "et",
    "fi",
    "fr",
    "de",
    "el",
    "hu",
    "it",
    "lv",
    "lt",
    "mt",
    "pl",
    "pt",
    "ro",
    "sk",
    "sl",
    "es",
    "sv",
    "ru",
    "uk",
}

# Fluid Speech Pro (FluidVoice, CC BY 4.0; built on Parakeet TDT 0.6b v3 and
# Moondream's Parakeet Ultra), sherpa's offline default for every language. Our
# copy of FluidVoice-Labs/fluid-speech-pro-onnx's int8 files, with
# accuracy_level=4 set on every MatMulNBits node and the weights unchanged:
# upstream leaves it unset, so onnxruntime dequantizes to fp32 on every call,
# and a 3 s command took 1.65 s on a Raspberry Pi 5 instead of 0.38 s.
#
# Measured against the models it replaces, sherpa int8, 4 threads:
#
#                        Parakeet v2 (en)        Parakeet v3 (13 langs)
#   WER %                 before    Fluid         before    Fluid
#   commands, clean        2.0       2.0           9.4*      4.7*
#   commands, 5 dB noise   2.4       1.9          18.0*      6.7*
#   commands, 0 dB noise   5.0       3.8          27.0*     12.2*
#   Pi 5, 3 s command     0.30 s    0.33 s        0.34 s    0.35 s
#
# Commands are OHF voice-datasets recordings of 0.8-3.5 s (300 English; 964 in
# 13 languages: bg de en es hu it nl pl pt-BR pt-PT ro ru sk), mixed with DEMAND
# kitchen/living-room/laundry/cafe noise.
# * measured with onnx-asr (both models, the same files).
#
# Pinned, so a later push to the repository cannot change what users download
# without a review here.
FLUID_MODEL = "rhasspy/fluid-speech-pro-onnx-int8"
FLUID_REVISION = "b44d4b4a84034f9e65b2a34a8333ea1b518c201e"

# sherpa with --sherpa-streaming. The Kroko streaming zipformers are
# per-language and only these four are published. Without a --model, every
# other language keeps sherpa's offline model (Fluid Speech Pro) instead.
KROKO_STREAMING_LANGUAGES = {"de", "en", "es", "fr"}

# onnx-asr's default model is GigaAM, which is Russian-only.
GIGAAM_LANGUAGES = {"ru"}

# For Lithuanian the onnx-asr backend defaults to LT_ausys instead: Datolabs'
# Upelis (datolabs/upelis-0.6b-lt-v1, a Nemotron 0.6B RNN-T fine-tuned on LIEPA-3
# and Common Voice, OpenMDW-1.1) exported to ONNX with the Lithuanian prompt
# built in. Lithuanian-only.
LT_AUSYS_MODEL = "RobertasTa/lt-ausys"
# Pinned, so a later push to that repository cannot change what Lithuanian users
# download without a review here. Its files were already replaced once under the
# same name (the tag v1-kmynas holds the previous, differently shaped model).
LT_AUSYS_REVISION = "caad00f466c904d9dbfd20d3b7ffc6f0b2fed289"
LT_AUSYS_LANGUAGES = {"lt"}

# qwen3-asr's default: Qwen3-ASR-0.6B exported to ONNX with int4 weights and a
# merged decoder, so the biasing prompt's KV cache is reusable.
QWEN3_ASR_MODEL = "rhasspy/qwen3-asr-0.6b-onnx-int4-merged"
# Pinned, so a later push to the repository cannot change what users download
# without a review here. This revision's decoder takes num_logits_to_keep and
# adds decoder_gqa.int4.onnx, which updates the KV cache in place (#156).
QWEN3_ASR_REVISION = "ec5f412eea0d323cd598382c9396a7aaf67149a3"

# Canary-1b-v2 (NVIDIA, via onnx-asr): the same 25 languages as Parakeet TDT v3,
# but the language is part of its prompt, so it transcribes the language it is
# asked for instead of guessing. The onnx-asr backend uses it for every one of
# them that GigaAM (ru) and LT_ausys (lt) don't cover.
CANARY_MODEL = "nemo-canary-1b-v2"
CANARY_LANGUAGES = set(PARAKEET_LANGUAGES)

# Languages `--stt-library auto` sends to sherpa's offline model: Parakeet TDT
# v3 when these were chosen, Fluid Speech Pro (FLUID_MODEL) since. Both pick the
# language from the audio itself, which is why Parakeet was limited to English
# in January 2026; these are the ones where that was measured to be reliable on
# short utterances. On 541 recordings of 0.6-3.5 s (OHF voice-datasets, 11
# speakers) it chose another language twice, and it was more accurate than
# every Whisper size up to small:
#
#   WER %     tiny-int8  base-int8  small-int8  Parakeet v3
#   de           36.0       21.8       11.2         5.1
#   es           19.7        8.4        5.2         4.3
#   fr*          46.5       26.4       13.6         8.1
#   hu           71.8       51.7       23.1         6.8
#   it           36.0       17.4        9.0         2.8
#   nl        8.4-34.9   8.4-14.6     2.2-7.9     1.7-3.8
#   pl       22.7-25.3  10.2-11.5     3.0-4.3     2.4-3.1
#   pt       18.1-56.7   8.2-43.6    3.3-21.2    2.4-14.6
#   ro           57.0       40.6       26.3        10.2
#
# * The voice-datasets have no French speaker, so French was measured on 217
#   spoken voice-assistant commands from 55 speakers (Speech-MASSIVE fr-FR
#   validation). Parakeet answered in English for 2 of them.
#
# On a Raspberry Pi 5 (4 threads) a 3-5 s command took 0.4-0.6 s, against
# 3.5 s for the Whisper tiny-int8 it replaces there.
PARAKEET_AUTO_LANGUAGES = {"de", "es", "fr", "hu", "it", "nl", "pl", "pt", "ro"}

# Languages where Parakeet v3 often transcribes the wrong language on short
# utterances (bg: 30% of them, drifting to Polish and Russian; sk: 33-42%,
# drifting to Polish), and nothing at decode time stops it: masking off-alphabet
# tokens and priming its decoder with the language were both tried and barely
# helped. `auto` sends them to Canary, where the language is forced, when
# there is memory for it (WER bg 9.6 %, sk 17.9 %, wrong language 1.7 % / 3.3 %).
# Otherwise Parakeet still beats Whisper base there (bg 33.0 vs 60.8 %, sk 56.4
# vs 65.7 %). Fluid Speech Pro, which replaced Parakeet v3 in that fallback,
# drifts less (on a different 60-recording sample per language: bg 37.5 -> 20.8 %,
# sk 51.3 -> 13.0 %), but still answers in Latin script for 28 % of Bulgarian.
CANARY_AUTO_LANGUAGES = {"bg", "sk"}

# Canary int8 peaked at 1.8 GB on a Raspberry Pi 5, against 1.0 GB for
# Parakeet (and Fluid Speech Pro). Machines with less total memory than this (4 GB boards such as
# the Home Assistant Green, whose MemTotal is ~3.8 GiB) keep Parakeet; 6 GB
# and up get Canary.
CANARY_MIN_MEMORY_BYTES = 5 * 1024**3


class Transcriber(ABC):
    """Base class for transcribers."""

    @abstractmethod
    def transcribe(
        self,
        wav_path: Union[str, Path],
        language: Optional[str],
        beam_size: int = 5,
        initial_prompt: Optional[str] = None,
    ) -> str:
        pass

    def count_prompt_tokens(self, text: str) -> Optional[int]:
        """Count the tokens ``text`` would use as an initial_prompt.

        Returns None when this backend has no tokenizer to ask, in which case
        callers fall back to an estimate. Used to fit as many entity names as
        possible into the prompt without crossing the model's context limit.
        """
        return None

    @property
    def supports_streaming(self) -> bool:
        """Whether this transcriber can process audio chunks incrementally.

        When False (the default), callers must buffer the entire utterance and
        use transcribe(). When True, start_stream() returns a StreamingSession
        that transcribes audio as it arrives.
        """
        return False

    def start_stream(
        self,
        language: Optional[str] = None,
        beam_size: int = 5,
        initial_prompt: Optional[str] = None,
    ) -> "StreamingSession":
        """Begin a new streaming transcription session.

        The returned session holds all per-utterance state, so a single
        (shared) transcriber can drive multiple concurrent sessions.

        Only valid when supports_streaming is True.
        """
        raise NotImplementedError


class StreamingSession(ABC):
    """A single in-progress streaming transcription.

    Created by Transcriber.start_stream(). Holds per-utterance state so it is
    safe to use one session per client connection even when the underlying
    transcriber is shared.
    """

    @abstractmethod
    def accept_chunk(self, audio_bytes: bytes) -> None:
        """Feed a chunk of audio (16Khz 16-bit mono PCM) to the stream."""

    @abstractmethod
    def finish(self) -> str:
        """Finish the stream and return the final transcript."""
