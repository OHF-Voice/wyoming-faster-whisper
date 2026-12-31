"""Logic for model selection, loading, and transcription."""

import asyncio
import importlib.util
import logging
import platform
from collections import defaultdict
from pathlib import Path
from typing import AbstractSet, Any, Dict, Optional, Set, Tuple, Union

from .const import (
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
    Transcriber,
    base_language,
    sense_voice_language,
)
from .device import is_gpu, resolve_compute_type
from .faster_whisper_handler import FasterWhisperTranscriber
from .languages import WHISPER_LANGUAGES
from .memory import total_memory_bytes

_LOGGER = logging.getLogger(__name__)

TRANSCRIBER_KEY = Tuple[SttLibrary, str, bool]  # (library, model id, streaming)


def _module_available(name: str) -> bool:
    """Report whether a module is installed without importing it.

    Importing a backend pulls in its native libraries, some of which abort at
    import time on certain CPUs (e.g. torch's LSE atomics raise SIGILL on the
    ARMv8.0 Cortex-A72 in the Raspberry Pi 4). find_spec only locates the module,
    so we can detect availability without paying that cost or risking the crash.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        # A parent package failed to import, or the name is malformed.
        return False


class ModelLoader:
    """Load transcribers for models."""

    def __init__(
        self,
        preferred_stt_library: SttLibrary,
        preferred_language: Optional[str],
        download_dir: Union[str, Path],
        local_files_only: bool,
        model: Optional[str],
        compute_type: str,
        onnx_quantization: Optional[str],
        device: str,
        beam_size: int,
        cpu_threads: int,
        initial_prompt: Optional[str],
        vad_parameters: Optional[Dict[str, Any]],
        whisper_task: Optional[str] = None,
        sherpa_streaming: bool = False,
        qwen3_asr_streaming: bool = False,
        vad_clip: bool = False,
        vad_clip_threshold: float = 0.5,
        vad_clip_pad_ms: int = 400,
        vad_clip_libraries: Optional[Set[SttLibrary]] = None,
        avg_logprob_cutoff: Optional[float] = None,
        min_words: int = 1,
    ) -> None:
        self.preferred_stt_library = preferred_stt_library
        self.preferred_language = preferred_language
        self.sherpa_streaming = sherpa_streaming
        self.qwen3_asr_streaming = qwen3_asr_streaming

        self.download_dir = Path(download_dir)
        self.local_files_only = local_files_only

        self.model = model
        self.device = device

        # faster-whisper only. On a GPU an unspecified compute type becomes
        # float16 rather than the model's own (int8, for the defaults here).
        self.compute_type = resolve_compute_type(compute_type, device)
        self.onnx_quantization = onnx_quantization

        self.beam_size = beam_size
        self.cpu_threads = cpu_threads
        self.initial_prompt = initial_prompt
        self.vad_parameters = vad_parameters
        self.whisper_task = whisper_task
        self.vad_clip = vad_clip
        self.vad_clip_threshold = vad_clip_threshold
        self.vad_clip_pad_ms = vad_clip_pad_ms
        # None means every library when vad_clip is set; otherwise only these.
        self.vad_clip_libraries = vad_clip_libraries
        # faster-whisper only
        self.avg_logprob_cutoff = avg_logprob_cutoff
        self.min_words = min_words

        self._transcriber: Dict[TRANSCRIBER_KEY, Transcriber] = {}
        self._transcriber_lock: Dict[TRANSCRIBER_KEY, asyncio.Lock] = defaultdict(
            asyncio.Lock
        )
        self._stt_library: Dict[Optional[str], SttLibrary] = {}
        self._available: Optional[Dict[str, bool]] = None
        # Decides whether `auto` can afford Canary (see guess_stt_library).
        self.memory_bytes = total_memory_bytes()

    def resolve_stt_library(self, language: Optional[str] = None) -> SttLibrary:
        """Resolve which speech-to-text library will be used for a language.

        Cached per language: backend availability cannot change while running, and
        callers (transcriber loading, the --vad-clip decision) ask repeatedly.
        """
        language = language or self.preferred_language

        cached = self._stt_library.get(language)
        if cached is not None:
            return cached

        # Select speech-to-text library
        stt_library = guess_stt_library(
            self.preferred_stt_library,
            self.model,
            language,
            **self._available_backends(),
            memory_bytes=self.memory_bytes,
        )
        self._stt_library[language] = stt_library
        return stt_library

    def _available_backends(self) -> Dict[str, bool]:
        """Report which backends are installed.

        Detected *without* importing them: importing a backend loads its native
        libraries (sherpa-onnx, torch, onnxruntime, funasr), and some of those
        abort the whole process at import time on certain CPUs (e.g. torch's LSE
        atomics SIGILL on the Raspberry Pi 4's ARMv8.0 Cortex-A72). We only want
        to pay that cost - and take that risk - for the single backend actually
        selected, so probe with find_spec here and defer the real import to the
        branch that instantiates the transcriber.

        Memoized because supported_languages() resolves a backend for every
        candidate language, and find_spec is not free.
        """
        if self._available is not None:
            return self._available

        available = {
            "has_sherpa": _module_available("sherpa_onnx"),
            "has_transformers": _module_available("transformers")
            and _module_available("torch"),
            "has_onnx_asr": _module_available("onnx_asr"),
            "has_funasr": _module_available("funasr"),
            "has_qwen3_asr": _module_available("onnxruntime")
            and _module_available("tokenizers"),
        }
        _LOGGER.debug("Backends available: %s", available)

        self._available = available
        return available

    def supported_languages(self) -> Set[str]:
        """Report the language codes this configuration can actually transcribe.

        Resolved per language rather than per backend, because under --stt-library
        auto the backend is chosen *by* language: "en" may go to sherpa while "de"
        falls through to faster-whisper. So walk every code any backend claims and
        keep the ones whose resolved backend actually supports them. That
        automatically follows the routing in guess_stt_library, including its
        fallback to faster-whisper when an explicitly requested backend is not
        installed.

        These are the sets for each backend's *default* model. An explicit
        --model can be narrower (a whisper ".en" checkpoint is handled below;
        an arbitrary sherpa or ONNX model id cannot be inspected without
        downloading it).
        """
        if is_english_only_model(self.model) and self.resolve_stt_library() in (
            SttLibrary.FASTER_WHISPER,
            SttLibrary.TRANSFORMERS,
        ):
            return {"en"}

        languages: Set[str] = set()
        for language in ALL_LANGUAGES:
            stt_library = self.resolve_stt_library(language)
            streaming = self.is_streaming(stt_library, language)
            if language in library_languages(stt_library, streaming=streaming):
                languages.add(language)
            elif self.model is not None and language in WHISPER_LANGUAGES:
                # A custom model's languages are unknown; the backend's default
                # model list would wrongly narrow it (e.g. to GigaAM's "ru").
                languages.add(language)

        return languages

    def is_streaming(
        self, stt_library: SttLibrary, language: Optional[str] = None
    ) -> bool:
        """Report whether a backend will transcribe a language while audio arrives.

        --sherpa-streaming applies only where there is a streaming model to run.
        The default ones (Kroko) are per-language and published for just a few;
        any other language keeps the offline default, Fluid Speech Pro, rather
        than being handed the English streaming model. A --model is the user's
        choice for every language.
        """
        if stt_library == SttLibrary.SHERPA:
            if not self.sherpa_streaming:
                return False

            language = language or self.preferred_language
            if (self.model is not None) or (language is None):
                return True

            return base_language(language) in KROKO_STREAMING_LANGUAGES

        if stt_library == SttLibrary.QWEN3_ASR:
            return self.qwen3_asr_streaming

        return False

    def should_vad_clip(self, language: Optional[str] = None) -> bool:
        """Report whether leading/trailing silence should be clipped."""
        return vad_clip_enabled(
            self.resolve_stt_library(language),
            self.vad_clip,
            self.vad_clip_libraries,
        )

    async def load_transcriber(self, language: Optional[str] = None) -> Transcriber:
        """Load or get transcriber from cache for a language."""
        language = language or self.preferred_language
        stt_library = self.resolve_stt_library(language)

        streaming = self.is_streaming(stt_library, language)

        # Select model
        model = self.model
        if model is None:  # auto
            machine = platform.machine().lower()
            is_arm = ("arm" in machine) or ("aarch" in machine)
            model = guess_model(
                stt_library,
                language,
                is_arm,
                streaming=streaming,
                gpu=is_gpu(self.device),
            )

        _LOGGER.debug(
            "Selected stt-library '%s' with model '%s' (streaming=%s, device=%s)",
            stt_library.value,
            model,
            streaming,
            self.device,
        )

        # Load transcriber
        assert stt_library != SttLibrary.AUTO
        assert model

        key = (stt_library, model, streaming)

        async with self._transcriber_lock[key]:
            transcriber = self._transcriber.get(key)
            if transcriber is not None:
                return transcriber

            transcriber = self._load_cache_first(stt_library, model, streaming)
            self._transcriber[key] = transcriber

        return transcriber

    def _load_cache_first(
        self, stt_library: SttLibrary, model: str, streaming: bool
    ) -> Transcriber:
        """Build a transcriber, preferring the cache over the network.

        The hub check is what breaks when there is no internet, not the model
        load: everything a cached model needs is already on disk. On a network
        that blackholes outbound traffic (a Docker bridge marked `internal`) that
        check stalls for the full TCP timeout on every start rather than failing
        fast, which boot-loops the container. So try the cache first and only
        reach for the network when a file is genuinely missing.

        --local-files-only stays strict: no fallback, so a model that isn't
        cached is an error instead of a surprise download.
        """
        if self.local_files_only:
            return self._build_transcriber(
                stt_library, model, streaming, local_files_only=True
            )

        try:
            return self._build_transcriber(
                stt_library, model, streaming, local_files_only=True
            )
        except OSError as exc:
            # Every backend reports a cache miss as an OSError:
            # huggingface_hub raises LocalEntryNotFoundError (a FileNotFoundError
            # subclass), transformers raises a bare OSError, and the sherpa
            # handler raises FileNotFoundError itself. A corrupt cache lands here
            # too, and the retry below surfaces it as the download failing.
            _LOGGER.debug("Model '%s' is not cached (%s), downloading", model, exc)

        return self._build_transcriber(
            stt_library, model, streaming, local_files_only=False
        )

    def _build_transcriber(
        self,
        stt_library: SttLibrary,
        model: str,
        streaming: bool,
        local_files_only: bool,
    ) -> Transcriber:
        """Construct the transcriber for a backend."""
        if stt_library == SttLibrary.SHERPA:
            if streaming:
                from .sherpa_handler import SherpaStreamingTranscriber  # noqa: F811

                return SherpaStreamingTranscriber(
                    model,
                    self.download_dir,
                    local_files_only=local_files_only,
                    cpu_threads=self.cpu_threads,
                    beam_size=self.beam_size,
                    device=self.device,
                )

            from .sherpa_handler import SherpaTranscriber  # noqa: F811

            return SherpaTranscriber(
                model,
                self.download_dir,
                local_files_only=local_files_only,
                cpu_threads=self.cpu_threads,
                device=self.device,
                revision=FLUID_REVISION if model == FLUID_MODEL else None,
            )

        if stt_library == SttLibrary.ONNX_ASR:
            from .onnx_asr_handler import OnnxAsrTranscriber  # noqa: F811

            # An explicit --onnx-quantization wins. Otherwise LT_ausys loads its
            # int8 files (MatMul-only quantization) on a CPU: the same accuracy
            # as fp32 on a 119-command intent exam, 1.7x faster and 0.7 GB
            # instead of 2.5 GB. A GPU keeps fp32, as the sherpa backend does
            # with its int8 preference.
            #
            # Canary likewise: its int8 files are the ones that were measured
            # (a 1 GB download, 1.8 GB peak on a Raspberry Pi 5); the fp32
            # encoder alone is 3.3 GB.
            quantization = self.onnx_quantization
            if (
                (quantization is None)
                and (model in (LT_AUSYS_MODEL, CANARY_MODEL))
                and not is_gpu(self.device)
            ):
                quantization = "int8"

            return OnnxAsrTranscriber(
                model,
                cache_dir=self.download_dir,
                local_files_only=local_files_only,
                device=self.device,
                quantization=quantization,
                revision=LT_AUSYS_REVISION if model == LT_AUSYS_MODEL else None,
            )

        if stt_library == SttLibrary.TRANSFORMERS:
            from .transformers_whisper import TransformersTranscriber  # noqa: F811

            return TransformersTranscriber(
                model,
                cache_dir=self.download_dir,
                local_files_only=local_files_only,
                device=self.device,
            )

        if stt_library == SttLibrary.QWEN3_ASR:
            if streaming:
                from .qwen3_asr_handler import (  # noqa: F811
                    Qwen3AsrStreamingTranscriber,
                )

                return Qwen3AsrStreamingTranscriber(
                    model,
                    cache_dir=self.download_dir,
                    local_files_only=local_files_only,
                    revision=QWEN3_ASR_REVISION if model == QWEN3_ASR_MODEL else None,
                    cpu_threads=self.cpu_threads,
                    device=self.device,
                    # The dispatcher clips only batch WAVs, so a streaming
                    # session has to apply --vad-clip itself.
                    vad_clip=vad_clip_enabled(
                        stt_library, self.vad_clip, self.vad_clip_libraries
                    ),
                    vad_clip_threshold=self.vad_clip_threshold,
                    vad_clip_pad_ms=self.vad_clip_pad_ms,
                )

            from .qwen3_asr_handler import Qwen3AsrTranscriber  # noqa: F811

            return Qwen3AsrTranscriber(
                model,
                cache_dir=self.download_dir,
                local_files_only=local_files_only,
                revision=QWEN3_ASR_REVISION if model == QWEN3_ASR_MODEL else None,
                cpu_threads=self.cpu_threads,
                device=self.device,
            )

        if stt_library == SttLibrary.FUNASR:
            from .funasr_handler import FunASRTranscriber  # noqa: F811

            return FunASRTranscriber(
                model,
                cache_dir=self.download_dir,
                local_files_only=local_files_only,
                device=self.device,
            )

        return FasterWhisperTranscriber(
            model,
            cache_dir=self.download_dir,
            local_files_only=local_files_only,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
            vad_parameters=self.vad_parameters,
            task=self.whisper_task,
            avg_logprob_cutoff=self.avg_logprob_cutoff,
            min_words=self.min_words,
        )

    async def transcribe(
        self, wav_path: Union[str, Path], language: Optional[str]
    ) -> str:
        """Transcribe WAV file using appropriate transcriber.

        Assume WAV file is 16Khz 16-bit mono PCM.
        """
        transcriber = await self.load_transcriber(language)
        text = await asyncio.to_thread(
            transcriber.transcribe,
            wav_path,
            language=language,
            beam_size=self.beam_size,
            initial_prompt=self.initial_prompt,
        )
        _LOGGER.debug("Transcribed audio: %s", text)

        return text


def vad_clip_enabled(
    stt_library: SttLibrary,
    vad_clip: bool,
    vad_clip_libraries: Optional[Set[SttLibrary]] = None,
) -> bool:
    """Report whether --vad-clip applies to a resolved speech-to-text library.

    `--vad-clip` with no values enables clipping for every library
    (vad_clip_libraries is None); naming libraries restricts it to those, which is
    useful because the benefit is backend-specific. Clipping is a clear win for
    length-proportional backends (qwen3-asr, sherpa, funasr) and a wash for
    faster-whisper, which pads audio to 30s internally regardless.
    """
    if not vad_clip:
        return False

    if vad_clip_libraries is None:
        return True

    return stt_library in vad_clip_libraries


def is_distil_whisper(model: Optional[str]) -> bool:
    """Report whether a model id names a Distil-Whisper checkpoint.

    Distil-Whisper was distilled without previous-text conditioning, so prompt
    context never helps it. `distil-small.en` is actively damaged: a 52-token
    prompt pushes avg_logprob below -1.0 and yields truncated or looping output
    on audio it transcribes perfectly unprompted. `distil-large-v3` is instead
    inert -- stable at every prompt size, but with no biasing effect either.
    Nothing in the CTranslate2 config identifies a distilled checkpoint, so the
    model id is the only signal available.
    """
    return (model is not None) and ("distil" in model.lower())


# Every code any backend might claim. supported_languages() filters this down to
# the ones the configured backend really handles. The non-Whisper entries are the
# region-qualified and out-of-Whisper codes (zh-HK, fil) that would otherwise
# never be considered.
ALL_LANGUAGES = (
    WHISPER_LANGUAGES
    | PARAKEET_LANGUAGES
    | KROKO_STREAMING_LANGUAGES
    | GIGAAM_LANGUAGES
    | SENSE_VOICE_LANGUAGES
    | QWEN3_ASR_LANGUAGES
)


def library_languages(
    stt_library: SttLibrary, *, streaming: bool = False
) -> AbstractSet[str]:
    """Report the languages a backend's default model can transcribe."""
    if stt_library == SttLibrary.SHERPA:
        return KROKO_STREAMING_LANGUAGES if streaming else PARAKEET_LANGUAGES

    if stt_library == SttLibrary.ONNX_ASR:
        # Default models chosen per language in guess_model: GigaAM for
        # Russian, LT_ausys for Lithuanian, Canary for the rest of its 25.
        return GIGAAM_LANGUAGES | LT_AUSYS_LANGUAGES | CANARY_LANGUAGES

    if stt_library == SttLibrary.FUNASR:
        return SENSE_VOICE_LANGUAGES

    if stt_library == SttLibrary.QWEN3_ASR:
        return QWEN3_ASR_LANGUAGES

    # faster-whisper and transformers both run Whisper checkpoints. AUTO only
    # reaches here as a fallback, which is faster-whisper.
    return WHISPER_LANGUAGES


def is_english_only_model(model: Optional[str]) -> bool:
    """Report whether a model id names an English-only Whisper checkpoint.

    Whisper publishes ".en" variants (tiny.en, base.en, distil-small.en) whose
    tokenizer has no language tokens at all, so they transcribe English whatever
    language is requested. Reporting the full multilingual list for one would
    let Home Assistant route any pipeline to it.
    """
    if model is None:
        return False

    name = model.lower().split("/")[-1]
    return name.endswith(".en") or (".en-" in name)


def guess_stt_library(
    preferred_stt_library: SttLibrary,
    model: Optional[str],
    language: Optional[str],
    *,
    has_transformers: bool,
    has_sherpa: bool,
    has_onnx_asr: bool,
    has_funasr: bool,
    has_qwen3_asr: bool = False,
    memory_bytes: Optional[int] = None,
) -> SttLibrary:
    """Resolve which speech-to-text library to use.

    When the preferred library is AUTO and no model is forced, pick the best
    available specialized backend for the language; otherwise faster-whisper.
    A non-AUTO library falls back to faster-whisper when its dependency is
    missing.

    ``memory_bytes`` is the memory this process may use (None when unknown);
    Canary is only chosen when it is at least CANARY_MIN_MEMORY_BYTES.
    """
    if preferred_stt_library == SttLibrary.AUTO:
        if model is None:  # auto-select a per-language backend
            # Compared by base language so "en-US" and "EN" route like "en".
            # Home Assistant sends back the bare code we advertised, but
            # --language is typed by hand and other Wyoming clients send
            # whatever they like; sense_voice_language below already normalizes.
            base = base_language(language) if language else None

            if (base == "ru") and has_onnx_asr:
                # Prefer GigaAM via onnx-asr
                return SttLibrary.ONNX_ASR

            if (base == "lt") and has_onnx_asr:
                # Prefer LT_ausys (a Lithuanian transducer) via onnx-asr: on a
                # CPU ~19x faster per command than the Lithuanian Whisper
                # fine-tune, and more accurate. Numbers in guess_model.
                return SttLibrary.ONNX_ASR

            if (base == "en") and has_sherpa:
                # Prefer Fluid Speech Pro via sherpa for English.
                return SttLibrary.SHERPA

            if (
                (base in CANARY_AUTO_LANGUAGES)
                and has_onnx_asr
                and (memory_bytes is not None)
                and (memory_bytes >= CANARY_MIN_MEMORY_BYTES)
            ):
                # Canary, with the language forced: Parakeet v3 (and, less
                # often, Fluid Speech Pro) transcribes these as a neighbouring
                # language. Numbers in const.
                return SttLibrary.ONNX_ASR

            if (base in (PARAKEET_AUTO_LANGUAGES | CANARY_AUTO_LANGUAGES)) and (
                has_sherpa
            ):
                # Fluid Speech Pro via sherpa, which picks the language from the
                # audio itself; only languages where that was measured to work
                # (or where it still beats Whisper, when Canary can't run).
                # --sherpa-streaming swaps in the per-language Kroko models for
                # de, es, and fr, which did about as well as Parakeet v3 on the
                # same short recordings (WER de 5.6 vs 5.1 %, es 2.9 vs 4.3 %;
                # fr 9.4 vs 8.1 % on Speech-MASSIVE, see const.py). The others
                # have no streaming model and keep offline Fluid (see
                # is_streaming) rather than falling back to Whisper, which is far
                # less accurate there (Polish: Parakeet v3 2.4-3.1 % WER against
                # 22.7-25.3 % for tiny-int8 and 10.2-11.5 % for base-int8).
                return SttLibrary.SHERPA

            if (
                sense_voice_language(language) in ("zh", "yue", "ja", "ko")
            ) and has_funasr:
                # Prefer SenseVoice via FunASR for Chinese, Cantonese, Japanese,
                # and Korean (incl. locale codes like "zh-CN").
                return SttLibrary.FUNASR

        # Default to faster-whisper
        return SttLibrary.FASTER_WHISPER

    # Explicit library: fall back to faster-whisper if its dependency is absent.
    available = {
        SttLibrary.TRANSFORMERS: has_transformers,
        SttLibrary.SHERPA: has_sherpa,
        SttLibrary.ONNX_ASR: has_onnx_asr,
        SttLibrary.FUNASR: has_funasr,
        SttLibrary.QWEN3_ASR: has_qwen3_asr,
    }
    if not available.get(preferred_stt_library, True):
        _LOGGER.debug("Falling back to faster-whisper (missing dependencies)")
        return SttLibrary.FASTER_WHISPER

    return preferred_stt_library


def guess_model(
    stt_library: SttLibrary,
    language: Optional[str],
    is_arm: bool,
    streaming: bool = False,
    gpu: bool = False,
) -> str:
    """Automatically guess STT model id.

    Only the faster-whisper defaults change on a GPU, where the int8 CTranslate2
    conversions used on the CPU are the wrong trade: they save memory a GPU has
    to spare and give up the float16 throughput it was built for. The other
    backends' default models are published in a single quantization, so there is
    nothing to switch to.
    """
    # Selected by base language, matching guess_stt_library above.
    base = base_language(language) if language else None

    if stt_library == SttLibrary.SHERPA:
        if streaming:
            # Best available streaming (OnlineRecognizer) model. The Kroko
            # streaming zipformers produce mixed-case, punctuated output with
            # much better accuracy than the older LibriSpeech models. They are
            # per-language, so warn for languages we don't have a default for.
            if base in (None, "en"):
                return "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"

            if base in ("de", "es", "fr"):
                return f"sherpa-onnx-streaming-zipformer-{base}-kroko-2025-08-06"

            _LOGGER.warning(
                "No default streaming sherpa model for language '%s'; pass "
                "--model to choose one. Falling back to English.",
                language,
            )
            return "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"

        # Fluid Speech Pro for every language, English included: it matched
        # Parakeet v2 on clean English, made fewer errors in noise, and halved
        # Parakeet v3's errors elsewhere. Numbers in const.
        return FLUID_MODEL

    if stt_library == SttLibrary.TRANSFORMERS:
        if base == "en":
            if is_arm:
                return "openai/whisper-tiny.en"

            return "openai/whisper-base.en"

        # Non-English
        if is_arm:
            return "openai/whisper-tiny"

        return "openai/whisper-base"

    if stt_library == SttLibrary.ONNX_ASR:
        if base == "lt":
            # LT_ausys: datolabs/upelis-0.6b-lt-v1 (Nemotron unified ASR 0.6B,
            # RNN-T, fine-tuned on LIEPA-3 and Common Voice, OpenMDW-1.1) exported
            # to ONNX for onnx-asr, the Lithuanian prompt built into the encoder.
            # Measured on one Ryzen 7 8845HS, 4 threads, greedy, no VAD, against
            # the same CTranslate2 int8 files this server runs for the
            # Lithuanian Whisper fine-tune (kristijonas/paprika-whisper-lt-v3):
            #
            #                     FLEURS lt WER  per 2-6 s command  peak RSS*
            #   LT_ausys int8          8.32 %         0.18 s        1.4 / 1.4 GiB
            #   Paprika CT2 int8      11.97 %         3.55 s        1.2 / 1.2 GiB
            #   * while transcribing the commands / the FLEURS sentences
            #
            # Whisper pays a fixed 30 s window per utterance, which on a CPU
            # is the 3.5 s; a transducer processes only the audio it is given.
            return LT_AUSYS_MODEL

        if (base != "ru") and (base in CANARY_LANGUAGES):
            return CANARY_MODEL

        return "gigaam-v2-rnnt"

    if stt_library == SttLibrary.QWEN3_ASR:
        # Merged decoder: same weights as qwen3-asr-0.6b-onnx-int4, but the
        # biasing prompt's KV cache is reusable and the package is 785 MB rather
        # than 1.4 GB. The split repo still works if given explicitly.
        return QWEN3_ASR_MODEL

    if stt_library == SttLibrary.FUNASR:
        return "FunAudioLLM/SenseVoiceSmall"

    # faster-whisper
    if base == "sd":
        # Generic Whisper scores >100% WER on Perso-Arabic Sindhi. Use the
        # language-specific CTranslate2 fine-tunes instead.
        if gpu:
            # FP16 Medium (1.53 GB, CC-BY-4.0); parent FLEURS sd_in test:
            # 19.97% WER / 8.60% CER all clips, 16.17% WER / 5.56% CER pure Sindhi.
            return "sahillatif0/faster-whisper-medium-sindhi"

        if is_arm:
            # INT8 Tiny (~44 MB, Apache-2.0); parent FLEURS sd_in test:
            # 32.86% WER / 14.53% CER all clips, 28.93% WER / 11.38% CER pure Sindhi.
            return "sahillatif0/faster-whisper-tiny-sindhi-int8"

        # INT8 Small (~250 MB, Apache-2.0); parent FLEURS sd_in test:
        # 22.48% WER / 9.12% CER all clips, 19.44% WER / 6.88% CER pure Sindhi.
        return "sahillatif0/faster-whisper-small-sindhi-int8"

    if gpu:
        # float16 weights, and one size up: a GPU can afford it, and small is
        # where Whisper's accuracy starts being worth the download. Larger
        # models (e.g. Systran/faster-whisper-large-v3) are a --model away.
        return "Systran/faster-whisper-small"

    if is_arm:
        return "rhasspy/faster-whisper-tiny-int8"

    return "rhasspy/faster-whisper-base-int8"
