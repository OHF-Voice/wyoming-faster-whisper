"""Tests for pure model/library selection logic.

These are dependency-free: guess_stt_library takes backend-availability flags
as arguments, so the real STT backends need not be installed.
"""

import logging
import sys
from types import SimpleNamespace

import pytest

from wyoming_faster_whisper.__main__ import _warn_if_language_unsupported
from wyoming_faster_whisper.const import (
    CANARY_AUTO_LANGUAGES,
    CANARY_LANGUAGES,
    CANARY_MIN_MEMORY_BYTES,
    CANARY_MODEL,
    FLUID_MODEL,
    FLUID_REVISION,
    GIGAAM_LANGUAGES,
    KROKO_STREAMING_LANGUAGES,
    LT_AUSYS_LANGUAGES,
    LT_AUSYS_MODEL,
    LT_AUSYS_REVISION,
    PARAKEET_AUTO_LANGUAGES,
    PARAKEET_LANGUAGES,
    QWEN3_ASR_LANGUAGES,
    QWEN3_ASR_MODEL,
    QWEN3_ASR_REVISION,
    SENSE_VOICE_LANGUAGES,
    SttLibrary,
)
from wyoming_faster_whisper.models import (
    WHISPER_LANGUAGES,
    ModelLoader,
    guess_model,
    guess_stt_library,
    is_distil_whisper,
    library_languages,
    vad_clip_enabled,
)

_ALL_AVAILABLE = dict(
    has_transformers=True,
    has_sherpa=True,
    has_onnx_asr=True,
    has_funasr=True,
    has_qwen3_asr=True,
)


def _guess(preferred, language, model=None, **avail):
    flags = {**_ALL_AVAILABLE, **avail}
    return guess_stt_library(preferred, model, language, **flags)


# --- AUTO: per-language backend selection ---------------------------------


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        # FunASR (SenseVoice) languages, including locale-style codes.
        ("zh", SttLibrary.FUNASR),
        ("zh-CN", SttLibrary.FUNASR),
        ("zh-TW", SttLibrary.FUNASR),
        ("zh-HK", SttLibrary.FUNASR),  # Hong Kong -> Cantonese
        ("yue", SttLibrary.FUNASR),
        ("ja", SttLibrary.FUNASR),
        ("ko", SttLibrary.FUNASR),
        # Other specialized backends are unaffected.
        ("en", SttLibrary.SHERPA),
        ("ru", SttLibrary.ONNX_ASR),
        ("lt", SttLibrary.ONNX_ASR),
        # Parakeet v3 where its own language detection was measured reliable.
        ("de", SttLibrary.SHERPA),
        ("pl", SttLibrary.SHERPA),
        ("fr", SttLibrary.SHERPA),
        # Canary's languages, with no memory figure: Parakeet v3 instead.
        ("bg", SttLibrary.SHERPA),
        # Everything else defaults to faster-whisper, including Parakeet
        # languages that were not measured on short commands.
        ("cs", SttLibrary.FASTER_WHISPER),
        (None, SttLibrary.FASTER_WHISPER),
    ],
)
def test_auto_selects_per_language_backend(language, expected) -> None:
    assert _guess(SttLibrary.AUTO, language) == expected


def test_auto_funasr_languages_fall_back_when_funasr_missing() -> None:
    # zh would route to FunASR, but it isn't installed -> faster-whisper.
    assert (
        _guess(SttLibrary.AUTO, "zh-CN", has_funasr=False) == SttLibrary.FASTER_WHISPER
    )


def test_auto_lithuanian_falls_back_when_onnx_asr_missing() -> None:
    # lt would route to LT_ausys via onnx-asr, but the extra isn't installed.
    assert (
        _guess(SttLibrary.AUTO, "lt", has_onnx_asr=False) == SttLibrary.FASTER_WHISPER
    )


def test_onnx_asr_default_model_is_lt_ausys_for_lithuanian_only() -> None:
    # The backend's default is GigaAM (Russian); Lithuanian gets LT_ausys.
    # Keyed on the base language, so a hand-typed "lt-LT" routes the same.
    assert guess_model(SttLibrary.ONNX_ASR, "lt", is_arm=False) == LT_AUSYS_MODEL
    assert guess_model(SttLibrary.ONNX_ASR, "lt-LT", is_arm=False) == LT_AUSYS_MODEL
    for language in ("ru", None):
        assert (
            guess_model(SttLibrary.ONNX_ASR, language, is_arm=False) == "gigaam-v2-rnnt"
        )


@pytest.mark.parametrize("language", ["bg", "sk", "sk-SK", "de", "en", "uk"])
def test_onnx_asr_default_model_is_canary_for_its_other_languages(language) -> None:
    assert guess_model(SttLibrary.ONNX_ASR, language, is_arm=False) == CANARY_MODEL


# --- AUTO: Parakeet v3 and Canary routing -----------------------------------

_ENOUGH = CANARY_MIN_MEMORY_BYTES
_TOO_LITTLE = CANARY_MIN_MEMORY_BYTES - 1


@pytest.mark.parametrize("language", sorted(PARAKEET_AUTO_LANGUAGES))
def test_auto_sends_measured_parakeet_languages_to_sherpa(language) -> None:
    # Memory doesn't matter for these: Canary was not better on them.
    assert _guess(SttLibrary.AUTO, language, memory_bytes=_ENOUGH) == SttLibrary.SHERPA
    assert _guess(SttLibrary.AUTO, language) == SttLibrary.SHERPA


@pytest.mark.parametrize("language", sorted(PARAKEET_AUTO_LANGUAGES))
def test_auto_parakeet_languages_fall_back_when_sherpa_missing(language) -> None:
    assert (
        _guess(SttLibrary.AUTO, language, has_sherpa=False) == SttLibrary.FASTER_WHISPER
    )


@pytest.mark.parametrize("language", sorted(CANARY_AUTO_LANGUAGES))
def test_auto_sends_canary_languages_to_onnx_asr_with_enough_memory(language) -> None:
    assert (
        _guess(SttLibrary.AUTO, language, memory_bytes=_ENOUGH) == SttLibrary.ONNX_ASR
    )


@pytest.mark.parametrize("memory_bytes", [_TOO_LITTLE, None])
@pytest.mark.parametrize("language", sorted(CANARY_AUTO_LANGUAGES))
def test_auto_canary_languages_use_parakeet_without_the_memory(
    language, memory_bytes
) -> None:
    # Unknown memory counts as too little: a 4 GB board must not get Canary.
    assert (
        _guess(SttLibrary.AUTO, language, memory_bytes=memory_bytes)
        == SttLibrary.SHERPA
    )


def test_auto_canary_languages_use_parakeet_without_onnx_asr() -> None:
    assert (
        _guess(SttLibrary.AUTO, "bg", memory_bytes=_ENOUGH, has_onnx_asr=False)
        == SttLibrary.SHERPA
    )
    assert (
        _guess(
            SttLibrary.AUTO,
            "bg",
            memory_bytes=_ENOUGH,
            has_onnx_asr=False,
            has_sherpa=False,
        )
        == SttLibrary.FASTER_WHISPER
    )


def _streaming_loader(
    preferred_stt_library=SttLibrary.AUTO, model=None, memory_bytes=None
) -> ModelLoader:
    """A --sherpa-streaming loader whose builder records what it was asked for."""
    loader = _loader(sherpa_streaming=True)
    loader.preferred_stt_library = preferred_stt_library
    loader.preferred_language = None
    loader.model = model
    loader.memory_bytes = memory_bytes
    loader._available = dict(_ALL_AVAILABLE)  # noqa: SLF001
    loader.built = []  # type: ignore[attr-defined]

    def build(stt_library, model, streaming, local_files_only):
        loader.built.append((stt_library, model, streaming))  # type: ignore
        return object()

    loader._build_transcriber = build  # type: ignore[method-assign]
    return loader


_KROKO = "sherpa-onnx-streaming-zipformer-{}-kroko-2025-08-06"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "expected"),
    [
        # Kroko has streaming models for these.
        ("en", (SttLibrary.SHERPA, _KROKO.format("en"), True)),
        ("de", (SttLibrary.SHERPA, _KROKO.format("de"), True)),
        ("es-MX", (SttLibrary.SHERPA, _KROKO.format("es"), True)),
        ("fr", (SttLibrary.SHERPA, _KROKO.format("fr"), True)),
        # No streaming model: keep offline Fluid rather than the English Kroko
        # model or Whisper tiny/base.
        ("pl", (SttLibrary.SHERPA, FLUID_MODEL, False)),
        ("pl-PL", (SttLibrary.SHERPA, FLUID_MODEL, False)),
        ("nl", (SttLibrary.SHERPA, FLUID_MODEL, False)),
        # Canary doesn't fit (no memory figure): the Fluid fallback, offline.
        ("bg", (SttLibrary.SHERPA, FLUID_MODEL, False)),
    ],
)
async def test_auto_with_sherpa_streaming_streams_only_kroko_languages(
    language, expected
) -> None:
    loader = _streaming_loader()
    await loader.load_transcriber(language)
    assert loader.built == [expected]  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_sherpa_streaming_loads_both_models_side_by_side() -> None:
    # One server with English and Polish pipelines: each gets its own model,
    # and each is loaded once.
    loader = _streaming_loader()
    for language in ("en", "pl", "en", "pl"):
        await loader.load_transcriber(language)

    assert loader.built == [  # type: ignore[attr-defined]
        (SttLibrary.SHERPA, _KROKO.format("en"), True),
        (SttLibrary.SHERPA, FLUID_MODEL, False),
    ]


@pytest.mark.asyncio
async def test_auto_with_sherpa_streaming_still_prefers_canary() -> None:
    # Canary isn't a sherpa model, so streaming doesn't affect it.
    loader = _streaming_loader(memory_bytes=_ENOUGH)
    await loader.load_transcriber("bg")
    assert loader.built == [  # type: ignore[attr-defined]
        (SttLibrary.ONNX_ASR, CANARY_MODEL, False)
    ]


@pytest.mark.asyncio
async def test_explicit_sherpa_streaming_keeps_fluid_without_a_kroko_model() -> None:
    loader = _streaming_loader(SttLibrary.SHERPA)
    await loader.load_transcriber("pl")
    await loader.load_transcriber("de")
    # Before, Polish got the English streaming model.
    assert loader.built == [  # type: ignore[attr-defined]
        (SttLibrary.SHERPA, FLUID_MODEL, False),
        (SttLibrary.SHERPA, _KROKO.format("de"), True),
    ]


@pytest.mark.asyncio
async def test_explicit_streaming_model_streams_every_language() -> None:
    # --model is the user's choice; streaming isn't second-guessed per language.
    loader = _streaming_loader(SttLibrary.SHERPA, model="user/streaming-pl")
    await loader.load_transcriber("pl")
    assert loader.built == [  # type: ignore[attr-defined]
        (SttLibrary.SHERPA, "user/streaming-pl", True)
    ]


@pytest.mark.asyncio
async def test_sherpa_streaming_without_a_language_streams_english() -> None:
    # The pre-load at startup has no language: the English Kroko model, as before.
    loader = _streaming_loader(SttLibrary.SHERPA)
    await loader.load_transcriber()
    assert loader.built == [  # type: ignore[attr-defined]
        (SttLibrary.SHERPA, _KROKO.format("en"), True)
    ]


def test_auto_with_explicit_model_skips_per_language_selection() -> None:
    # A forced model disables auto backend selection (stays faster-whisper).
    assert (
        _guess(SttLibrary.AUTO, "zh-CN", model="some/model")
        == SttLibrary.FASTER_WHISPER
    )


# --- Explicit library: dependency fallback --------------------------------


def test_explicit_funasr_kept_when_available() -> None:
    assert _guess(SttLibrary.FUNASR, "zh") == SttLibrary.FUNASR


def test_explicit_funasr_falls_back_when_missing() -> None:
    assert (
        _guess(SttLibrary.FUNASR, "zh", has_funasr=False) == SttLibrary.FASTER_WHISPER
    )


def test_explicit_qwen3_asr_kept_when_available() -> None:
    assert _guess(SttLibrary.QWEN3_ASR, "en") == SttLibrary.QWEN3_ASR


def test_explicit_qwen3_asr_falls_back_when_missing() -> None:
    assert (
        _guess(SttLibrary.QWEN3_ASR, "en", has_qwen3_asr=False)
        == SttLibrary.FASTER_WHISPER
    )


def test_auto_never_selects_qwen3_asr() -> None:
    # Qwen3-ASR is opt-in only: it is large and slow relative to the
    # per-language defaults, so AUTO must not route to it.
    for language in ("en", "ru", "zh", "de", None):
        assert _guess(SttLibrary.AUTO, language) != SttLibrary.QWEN3_ASR


def test_explicit_faster_whisper_is_passthrough() -> None:
    assert (
        _guess(SttLibrary.FASTER_WHISPER, "en", has_sherpa=False)
        == SttLibrary.FASTER_WHISPER
    )


# --- --vad-clip library selection -----------------------------------------


def test_vad_clip_off_when_flag_absent() -> None:
    for library in SttLibrary:
        assert not vad_clip_enabled(library, vad_clip=False)


def test_bare_vad_clip_applies_to_every_library() -> None:
    # `--vad-clip` with no values -> vad_clip_libraries is None.
    for library in SttLibrary:
        assert vad_clip_enabled(library, vad_clip=True, vad_clip_libraries=None)


def test_named_library_is_clipped() -> None:
    assert vad_clip_enabled(
        SttLibrary.QWEN3_ASR, vad_clip=True, vad_clip_libraries={SttLibrary.QWEN3_ASR}
    )


def test_unnamed_libraries_are_not_clipped() -> None:
    # `--vad-clip qwen3-asr` must leave faster-whisper alone, where clipping
    # buys nothing (audio is padded to 30s internally regardless).
    assert not vad_clip_enabled(
        SttLibrary.FASTER_WHISPER,
        vad_clip=True,
        vad_clip_libraries={SttLibrary.QWEN3_ASR},
    )


def test_several_libraries_can_be_named() -> None:
    named = {SttLibrary.QWEN3_ASR, SttLibrary.SHERPA}
    assert vad_clip_enabled(SttLibrary.SHERPA, vad_clip=True, vad_clip_libraries=named)
    assert vad_clip_enabled(
        SttLibrary.QWEN3_ASR, vad_clip=True, vad_clip_libraries=named
    )
    assert not vad_clip_enabled(
        SttLibrary.FUNASR, vad_clip=True, vad_clip_libraries=named
    )


def test_named_libraries_are_ignored_when_flag_is_off() -> None:
    # Defensive: a stale library set must not enable clipping on its own.
    assert not vad_clip_enabled(
        SttLibrary.QWEN3_ASR, vad_clip=False, vad_clip_libraries={SttLibrary.QWEN3_ASR}
    )


# --- default models on GPU ------------------------------------------------


def test_faster_whisper_default_is_int8_on_cpu() -> None:
    assert guess_model(SttLibrary.FASTER_WHISPER, "en", is_arm=False).endswith("-int8")
    assert guess_model(SttLibrary.FASTER_WHISPER, "en", is_arm=True).endswith("-int8")


def test_faster_whisper_default_is_float16_on_gpu() -> None:
    # int8 saves memory a GPU has to spare and gives up the float16 throughput
    # it was built for.
    model = guess_model(SttLibrary.FASTER_WHISPER, "en", is_arm=False, gpu=True)
    assert not model.endswith("-int8")
    assert model == "Systran/faster-whisper-small"


def test_faster_whisper_gpu_default_ignores_arm() -> None:
    # A GPU-capable arm64 host (Jetson) has no reason to fall back to tiny.
    assert guess_model(
        SttLibrary.FASTER_WHISPER, "en", is_arm=True, gpu=True
    ) == guess_model(SttLibrary.FASTER_WHISPER, "en", is_arm=False, gpu=True)


@pytest.mark.parametrize("language", ["sd", "sd-PK", "SD"])
def test_faster_whisper_selects_sindhi_models(language) -> None:
    # AUTO keeps Sindhi on faster-whisper, picking the fine-tuned model per device.
    assert _guess(SttLibrary.AUTO, language) == SttLibrary.FASTER_WHISPER
    assert (
        guess_model(SttLibrary.FASTER_WHISPER, language, is_arm=False, gpu=False)
        == "sahillatif0/faster-whisper-small-sindhi-int8"
    )
    assert (
        guess_model(SttLibrary.FASTER_WHISPER, language, is_arm=True, gpu=False)
        == "sahillatif0/faster-whisper-tiny-sindhi-int8"
    )
    assert (
        guess_model(SttLibrary.FASTER_WHISPER, language, is_arm=False, gpu=True)
        == "sahillatif0/faster-whisper-medium-sindhi"
    )
    assert (
        guess_model(SttLibrary.FASTER_WHISPER, language, is_arm=True, gpu=True)
        == "sahillatif0/faster-whisper-medium-sindhi"
    )


@pytest.mark.parametrize(
    "library",
    [
        SttLibrary.SHERPA,
        SttLibrary.TRANSFORMERS,
        SttLibrary.ONNX_ASR,
        SttLibrary.FUNASR,
        SttLibrary.QWEN3_ASR,
    ],
)
def test_other_backends_keep_the_same_default_model_on_gpu(library) -> None:
    # Their default models are published in one quantization only, so there is
    # nothing to switch to; the device only changes the execution provider.
    for language in ("en", "de", "ru", "zh", None):
        assert guess_model(library, language, is_arm=False, gpu=True) == guess_model(
            library, language, is_arm=False
        )


# --- Distil-Whisper detection ---------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        "Systran/faster-distil-whisper-small.en",
        "Systran/faster-distil-whisper-large-v3",
        "distil-small.en",
        "distil-whisper/distil-large-v3",
        "DISTIL-SMALL.EN",  # case-insensitive
    ],
)
def test_distil_models_are_detected(model) -> None:
    assert is_distil_whisper(model)


@pytest.mark.parametrize(
    "model",
    [
        None,  # --model auto never resolves to a distil checkpoint
        "tiny-int8",
        "small.en",
        "Systran/faster-whisper-large-v3",
        "openai/whisper-tiny.en",
    ],
)
def test_standard_models_are_not_detected(model) -> None:
    assert not is_distil_whisper(model)


def test_every_default_model_takes_a_prompt() -> None:
    # A guessed model must never be one that biasing cannot work with.
    for library in SttLibrary:
        if library == SttLibrary.AUTO:
            continue

        for language in ("en", "de", "ru", "zh", None):
            for is_arm in (False, True):
                for gpu in (False, True):
                    assert not is_distil_whisper(
                        guess_model(library, language, is_arm=is_arm, gpu=gpu)
                    )


# --- cache-first loading --------------------------------------------------


def _loader(**kwargs) -> ModelLoader:
    """Build a ModelLoader with the arguments the cache-first path cares about."""
    return ModelLoader(
        preferred_stt_library=SttLibrary.FASTER_WHISPER,
        preferred_language="en",
        download_dir="/data",
        local_files_only=kwargs.pop("local_files_only", False),
        model="Systran/faster-whisper-base",
        compute_type="default",
        onnx_quantization=kwargs.pop("onnx_quantization", None),
        device=kwargs.pop("device", "cpu"),
        beam_size=5,
        cpu_threads=4,
        initial_prompt=None,
        vad_parameters=None,
        **kwargs,
    )


def test_onnx_quantization_is_forwarded(monkeypatch) -> None:
    calls = []

    def transcriber(*args, **kwargs):
        calls.append((args, kwargs))
        return "transcriber"

    module = SimpleNamespace(OnnxAsrTranscriber=transcriber)
    monkeypatch.setitem(sys.modules, "wyoming_faster_whisper.onnx_asr_handler", module)

    loader = _loader(onnx_quantization="int8")
    result = loader._build_transcriber(
        SttLibrary.ONNX_ASR,
        "nemo-parakeet-tdt-0.6b-v2",
        streaming=False,
        local_files_only=True,
    )

    assert result == "transcriber"
    assert calls[0][1]["quantization"] == "int8"


def _onnx_asr_kwargs(monkeypatch, model: str, **loader_kwargs) -> dict:
    """Return the keyword arguments the loader gives OnnxAsrTranscriber."""
    calls = []

    def transcriber(*args, **kwargs):
        calls.append(kwargs)
        return "transcriber"

    module = SimpleNamespace(OnnxAsrTranscriber=transcriber)
    monkeypatch.setitem(sys.modules, "wyoming_faster_whisper.onnx_asr_handler", module)
    _loader(**loader_kwargs)._build_transcriber(
        SttLibrary.ONNX_ASR, model, streaming=False, local_files_only=True
    )
    return calls[0]


def test_lt_ausys_is_pinned_and_loads_int8_on_cpu(monkeypatch) -> None:
    kwargs = _onnx_asr_kwargs(monkeypatch, LT_AUSYS_MODEL)
    assert kwargs["revision"] == LT_AUSYS_REVISION
    assert kwargs["quantization"] == "int8"


def test_onnx_quantization_overrides_the_lt_ausys_default(monkeypatch) -> None:
    kwargs = _onnx_asr_kwargs(monkeypatch, LT_AUSYS_MODEL, onnx_quantization="fp16")
    assert kwargs["quantization"] == "fp16"
    assert kwargs["revision"] == LT_AUSYS_REVISION


def test_canary_loads_int8_on_cpu(monkeypatch) -> None:
    kwargs = _onnx_asr_kwargs(monkeypatch, CANARY_MODEL)
    assert kwargs["quantization"] == "int8"
    assert kwargs["revision"] is None


def test_canary_keeps_fp32_on_gpu(monkeypatch) -> None:
    kwargs = _onnx_asr_kwargs(monkeypatch, CANARY_MODEL, device="cuda")
    assert kwargs["quantization"] is None


def test_onnx_quantization_overrides_the_canary_default(monkeypatch) -> None:
    kwargs = _onnx_asr_kwargs(monkeypatch, CANARY_MODEL, onnx_quantization="fp16")
    assert kwargs["quantization"] == "fp16"


def _sherpa_kwargs(monkeypatch, model: str) -> dict:
    """Return the keyword arguments the loader gives SherpaTranscriber."""
    calls = []

    def transcriber(*args, **kwargs):
        calls.append(kwargs)
        return "transcriber"

    module = SimpleNamespace(SherpaTranscriber=transcriber)
    monkeypatch.setitem(sys.modules, "wyoming_faster_whisper.sherpa_handler", module)
    _loader()._build_transcriber(
        SttLibrary.SHERPA, model, streaming=False, local_files_only=True
    )
    return calls[0]


def test_fluid_is_pinned(monkeypatch) -> None:
    assert _sherpa_kwargs(monkeypatch, FLUID_MODEL)["revision"] == FLUID_REVISION


def test_other_sherpa_models_are_not_pinned(monkeypatch) -> None:
    kwargs = _sherpa_kwargs(monkeypatch, "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")
    assert kwargs["revision"] is None


def test_other_onnx_asr_models_are_not_pinned(monkeypatch) -> None:
    kwargs = _onnx_asr_kwargs(monkeypatch, "gigaam-v2-rnnt")
    assert kwargs["revision"] is None
    assert kwargs["quantization"] is None


def _record_attempts(loader: ModelLoader, fail_cached: bool) -> list:
    """Replace backend construction with a recorder of local_files_only values."""
    attempts: list = []

    def build(stt_library, model, streaming, local_files_only):
        attempts.append(local_files_only)
        if local_files_only and fail_cached:
            # What huggingface_hub raises for a cache miss.
            raise FileNotFoundError("not cached")

        return f"transcriber(local_files_only={local_files_only})"

    loader._build_transcriber = build  # type: ignore[method-assign]
    return attempts


@pytest.mark.asyncio
async def test_cached_model_is_loaded_without_the_hub() -> None:
    # The common case: the model is on disk, so nothing should reach the network
    # even though --local-files-only was not passed.
    loader = _loader()
    attempts = _record_attempts(loader, fail_cached=False)

    assert await loader.load_transcriber() == "transcriber(local_files_only=True)"
    assert attempts == [True]


@pytest.mark.asyncio
async def test_missing_model_falls_back_to_downloading() -> None:
    loader = _loader()
    attempts = _record_attempts(loader, fail_cached=True)

    assert await loader.load_transcriber() == "transcriber(local_files_only=False)"
    assert attempts == [True, False]


@pytest.mark.asyncio
async def test_local_files_only_does_not_fall_back() -> None:
    # Explicitly asking for offline means a missing model is an error, not a
    # download.
    loader = _loader(local_files_only=True)
    attempts = _record_attempts(loader, fail_cached=True)

    with pytest.raises(FileNotFoundError):
        await loader.load_transcriber()

    assert attempts == [True]


@pytest.mark.asyncio
async def test_transcriber_is_only_built_once() -> None:
    loader = _loader()
    attempts = _record_attempts(loader, fail_cached=True)

    first = await loader.load_transcriber()
    assert await loader.load_transcriber() is first
    assert attempts == [True, False]


# --- reported languages ----------------------------------------------------


def _languages(
    preferred_stt_library=SttLibrary.AUTO,
    model=None,
    *,
    sherpa_streaming=False,
    qwen3_asr_streaming=False,
    memory_bytes=None,
    **avail,
) -> set:
    """Report what a configuration would advertise, with backends faked."""
    loader = ModelLoader(
        preferred_stt_library=preferred_stt_library,
        preferred_language=None,
        download_dir="/data",
        local_files_only=False,
        model=model,
        compute_type="default",
        onnx_quantization=None,
        device="cpu",
        beam_size=5,
        cpu_threads=4,
        initial_prompt=None,
        vad_parameters=None,
        sherpa_streaming=sherpa_streaming,
        qwen3_asr_streaming=qwen3_asr_streaming,
    )
    # _available_backends is memoized, so seeding the cache stands in for
    # whichever extras happen to be installed in the test environment.
    loader._available = {**_ALL_AVAILABLE, **avail}  # noqa: SLF001
    # Likewise for this machine's memory, which would otherwise decide Canary.
    loader.memory_bytes = memory_bytes
    return loader.supported_languages()


def test_auto_reports_every_whisper_language() -> None:
    # faster-whisper is a hard dependency and the fallback for anything the
    # specialized backends don't claim, so auto really does cover all of them.
    assert WHISPER_LANGUAGES <= _languages()


def test_auto_adds_cantonese_when_funasr_is_installed() -> None:
    # zh-HK routes to SenseVoice, which decodes it as Cantonese. Whisper has no
    # such code, so it is only reportable because FunASR is there.
    assert "zh-HK" in _languages(has_funasr=True)
    assert "zh-HK" not in _languages(has_funasr=False)


def test_auto_does_not_report_qwen3_only_languages() -> None:
    # guess_stt_library never auto-selects qwen3-asr, so "fil" is unreachable
    # even with the extra installed.
    assert "fil" not in _languages(has_qwen3_asr=True)


@pytest.mark.parametrize(
    ("library", "expected"),
    [
        (
            SttLibrary.ONNX_ASR,
            GIGAAM_LANGUAGES | LT_AUSYS_LANGUAGES | CANARY_LANGUAGES,
        ),
        (SttLibrary.FUNASR, SENSE_VOICE_LANGUAGES),
        (SttLibrary.SHERPA, PARAKEET_LANGUAGES),
        (SttLibrary.QWEN3_ASR, QWEN3_ASR_LANGUAGES),
    ],
)
def test_explicit_backend_reports_only_its_own_languages(library, expected) -> None:
    assert _languages(library) == expected


@pytest.mark.parametrize(
    "library", [SttLibrary.ONNX_ASR, SttLibrary.FUNASR, SttLibrary.SHERPA]
)
def test_custom_model_is_not_narrowed_to_the_default_models_languages(
    library,
) -> None:
    # A custom model can't be inspected, so keep Whisper's list (as in 3.5.0).
    languages = _languages(library, model="user/korean-ctc-onnx")
    assert WHISPER_LANGUAGES <= languages
    assert library_languages(library) <= languages


def test_explicit_qwen3_reports_filipino_and_cantonese() -> None:
    languages = _languages(SttLibrary.QWEN3_ASR)
    # Neither has a Whisper token, so the old fixed list could never report them.
    assert {"fil", "zh-HK"} <= languages


def test_streaming_sherpa_reports_the_offline_languages_too() -> None:
    # Kroko's four stream; the other 21 keep Fluid Speech Pro.
    assert KROKO_STREAMING_LANGUAGES < PARAKEET_LANGUAGES
    assert _languages(SttLibrary.SHERPA, sherpa_streaming=True) == (PARAKEET_LANGUAGES)
    # Streaming is ignored for every other backend.
    assert _languages(SttLibrary.FUNASR, sherpa_streaming=True) == (
        SENSE_VOICE_LANGUAGES
    )


def test_streaming_qwen3_reports_the_same_languages() -> None:
    assert _languages(SttLibrary.QWEN3_ASR, qwen3_asr_streaming=True) == (
        QWEN3_ASR_LANGUAGES
    )


def test_each_streaming_flag_applies_only_to_its_backend() -> None:
    sherpa = _loader(sherpa_streaming=True)
    assert sherpa.is_streaming(SttLibrary.SHERPA)
    assert not sherpa.is_streaming(SttLibrary.QWEN3_ASR)

    qwen3 = _loader(qwen3_asr_streaming=True)
    assert qwen3.is_streaming(SttLibrary.QWEN3_ASR)
    assert not qwen3.is_streaming(SttLibrary.SHERPA)
    assert not qwen3.is_streaming(SttLibrary.FASTER_WHISPER)


@pytest.mark.asyncio
async def test_qwen3_streaming_reaches_the_builder() -> None:
    loader = _loader(qwen3_asr_streaming=True)
    loader.preferred_stt_library = SttLibrary.QWEN3_ASR
    loader._available = dict(_ALL_AVAILABLE)  # noqa: SLF001
    built: list = []

    def build(stt_library, model, streaming, local_files_only):
        built.append((stt_library, streaming))
        return object()

    loader._build_transcriber = build  # type: ignore[method-assign]
    await loader.load_transcriber("en")
    assert built == [(SttLibrary.QWEN3_ASR, True)]


@pytest.mark.parametrize(
    ("vad_clip", "libraries", "expected"),
    [
        (False, None, False),
        (True, None, True),
        (True, {SttLibrary.QWEN3_ASR}, True),
        (True, {SttLibrary.SHERPA}, False),
    ],
)
def test_vad_clip_reaches_the_qwen3_streaming_session(
    monkeypatch, vad_clip, libraries, expected
) -> None:
    # The dispatcher only clips batch WAVs, so the loader has to hand --vad-clip
    # to the streaming transcriber itself.
    handler = pytest.importorskip("wyoming_faster_whisper.qwen3_asr_handler")
    seen: dict = {}
    monkeypatch.setattr(
        handler,
        "Qwen3AsrStreamingTranscriber",
        lambda model, **kwargs: seen.update(kwargs),
    )

    loader = _loader(
        qwen3_asr_streaming=True,
        vad_clip=vad_clip,
        vad_clip_libraries=libraries,
        vad_clip_pad_ms=250,
    )
    loader._build_transcriber(  # noqa: SLF001
        SttLibrary.QWEN3_ASR, "model", True, local_files_only=True
    )
    assert seen["vad_clip"] is expected
    assert seen["vad_clip_pad_ms"] == 250


def test_missing_backend_falls_back_to_the_whisper_list() -> None:
    # guess_stt_library falls back to faster-whisper when the extra is absent,
    # and the reported languages have to follow it.
    assert _languages(SttLibrary.ONNX_ASR, has_onnx_asr=False) == WHISPER_LANGUAGES


def test_english_only_whisper_model_reports_only_english() -> None:
    # A ".en" checkpoint has no language tokens at all: it transcribes English
    # whatever is requested.
    assert _languages(
        SttLibrary.FASTER_WHISPER, model="Systran/faster-whisper-base.en"
    ) == {"en"}
    assert _languages(SttLibrary.FASTER_WHISPER, model="distil-small.en") == {"en"}
    assert (
        _languages(SttLibrary.FASTER_WHISPER, model="Systran/faster-whisper-base")
        == WHISPER_LANGUAGES
    )


def test_auto_with_explicit_model_reports_the_whisper_list() -> None:
    # An explicit --model turns off per-language backend selection, so
    # faster-whisper handles everything.
    assert _languages(model="Systran/faster-whisper-base") == WHISPER_LANGUAGES


# --- backend selection is by base language ---------------------------------


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        # Home Assistant echoes back the bare code we advertised, but --language
        # is typed by hand and other Wyoming clients send what they like.
        ("en-US", SttLibrary.SHERPA),
        ("EN", SttLibrary.SHERPA),
        ("en_GB", SttLibrary.SHERPA),
        ("ru-RU", SttLibrary.ONNX_ASR),
        ("lt-LT", SttLibrary.ONNX_ASR),
        # Cantonese must not be flattened to Mandarin on the way through.
        ("zh-HK", SttLibrary.FUNASR),
        ("de-CH", SttLibrary.SHERPA),
        ("pt-BR", SttLibrary.SHERPA),
        ("fr-FR", SttLibrary.SHERPA),
        ("cs-CZ", SttLibrary.FASTER_WHISPER),
    ],
)
def test_locale_codes_route_like_their_base_language(language, expected) -> None:
    assert _guess(SttLibrary.AUTO, language) == expected


@pytest.mark.parametrize(
    ("library", "language", "expected"),
    [
        (SttLibrary.SHERPA, "en-US", FLUID_MODEL),
        (SttLibrary.SHERPA, "de-CH", FLUID_MODEL),
        (SttLibrary.TRANSFORMERS, "en-US", "openai/whisper-base.en"),
        (SttLibrary.TRANSFORMERS, "de-CH", "openai/whisper-base"),
    ],
)
def test_default_model_follows_the_base_language(library, language, expected) -> None:
    assert guess_model(library, language, is_arm=False) == expected


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("en-US", "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"),
        ("fr_FR", "sherpa-onnx-streaming-zipformer-fr-kroko-2025-08-06"),
        # The region must not leak into the model id.
        ("de-CH", "sherpa-onnx-streaming-zipformer-de-kroko-2025-08-06"),
    ],
)
def test_streaming_model_follows_the_base_language(language, expected) -> None:
    assert (
        guess_model(SttLibrary.SHERPA, language, is_arm=False, streaming=True)
        == expected
    )


# --- --language validation -------------------------------------------------


@pytest.mark.parametrize(
    "language",
    [
        None,  # not set
        "ru",  # exactly what the backend reports
        "ru-RU",  # region qualifier: the backend normalizes it itself
        "RU",
    ],
)
def test_supported_language_does_not_warn(language, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        _warn_if_language_unsupported(language, ["ru"])

    assert not caplog.records


@pytest.mark.parametrize("language", ["de", "xyz", "en-US"])
def test_unsupported_language_warns(language, caplog) -> None:
    # GigaAM is Russian-only: without this, a typo or a wrong backend only shows
    # up as every transcription being auto-detected.
    with caplog.at_level(logging.WARNING):
        _warn_if_language_unsupported(language, ["ru"])

    assert len(caplog.records) == 1
    assert language in caplog.records[0].getMessage()


def test_auto_reports_lithuanian_through_onnx_asr() -> None:
    # lt is reported either way (Whisper has a token for it); this pins the
    # explicit backend's list, which now has two default models behind it.
    assert "lt" in _languages(has_onnx_asr=True)
    assert _languages(SttLibrary.ONNX_ASR) == (
        GIGAAM_LANGUAGES | LT_AUSYS_LANGUAGES | CANARY_LANGUAGES
    )


@pytest.mark.parametrize("memory_bytes", [CANARY_MIN_MEMORY_BYTES, None])
def test_auto_reports_canary_languages_either_way(memory_bytes) -> None:
    # Whichever of Canary and Parakeet they end up on, both can transcribe them.
    assert CANARY_AUTO_LANGUAGES <= _languages(memory_bytes=memory_bytes)


def _qwen3_asr_kwargs(monkeypatch, model: str, streaming: bool) -> dict:
    """Return the keyword arguments the loader gives a qwen3-asr transcriber."""
    calls = []

    def transcriber(*args, **kwargs):
        calls.append(kwargs)
        return "transcriber"

    module = SimpleNamespace(
        Qwen3AsrTranscriber=transcriber, Qwen3AsrStreamingTranscriber=transcriber
    )
    monkeypatch.setitem(sys.modules, "wyoming_faster_whisper.qwen3_asr_handler", module)
    _loader()._build_transcriber(
        SttLibrary.QWEN3_ASR, model, streaming=streaming, local_files_only=True
    )
    return calls[0]


@pytest.mark.parametrize("streaming", [False, True])
def test_qwen3_asr_default_is_pinned(monkeypatch, streaming) -> None:
    assert guess_model(SttLibrary.QWEN3_ASR, "en", False) == QWEN3_ASR_MODEL
    kwargs = _qwen3_asr_kwargs(monkeypatch, QWEN3_ASR_MODEL, streaming)
    assert kwargs["revision"] == QWEN3_ASR_REVISION


def test_other_qwen3_asr_models_are_not_pinned(monkeypatch) -> None:
    kwargs = _qwen3_asr_kwargs(
        monkeypatch, "craigandrews/qwen3-asr-1.7b-onnx-int4-merged", False
    )
    assert kwargs["revision"] is None
