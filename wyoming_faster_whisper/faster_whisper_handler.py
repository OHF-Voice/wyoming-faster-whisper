"""Event handler for clients of the server."""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import faster_whisper

from .const import Transcriber
from .device import ctranslate2_device
from .languages import whisper_language

_LOGGER = logging.getLogger(__name__)


class FasterWhisperTranscriber(Transcriber):
    """Event handler for clients."""

    def __init__(
        self,
        model_id: str,
        cache_dir: Union[str, Path],
        local_files_only: bool = False,
        device: str = "cpu",
        compute_type: str = "default",
        cpu_threads: int = 4,
        vad_parameters: Optional[Dict[str, Any]] = None,
        task: Optional[str] = None,
        avg_logprob_cutoff: Optional[float] = None,
        min_words: int = 1,
    ) -> None:
        self.vad_filter = vad_parameters is not None
        self.vad_parameters = vad_parameters
        self.task = task
        self.avg_logprob_cutoff = avg_logprob_cutoff
        self.min_words = min_words

        # CTranslate2 takes the GPU ordinal separately, so "cuda:1" has to be
        # split into device + device_index.
        ct2_device, ct2_device_index = ctranslate2_device(device)
        extra_args: Dict[str, Any] = {}
        if ct2_device_index is not None:
            extra_args["device_index"] = ct2_device_index

        self.model = faster_whisper.WhisperModel(
            model_id,
            download_root=str(cache_dir),
            local_files_only=local_files_only,
            device=ct2_device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            **extra_args,
        )

    def count_prompt_tokens(self, text: str) -> Optional[int]:
        tokenizer = getattr(self.model, "hf_tokenizer", None)
        if tokenizer is None:
            return None

        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    def transcribe(
        self,
        wav_path: Union[str, Path],
        language: Optional[str],
        beam_size: int = 5,
        initial_prompt: Optional[str] = None,
    ) -> str:

        kwargs = {
            "beam_size": beam_size,
            "language": whisper_language(language),
            "initial_prompt": initial_prompt,
            "vad_filter": self.vad_filter,
            "vad_parameters": self.vad_parameters,
        }
        if self.task:
            kwargs["task"] = self.task

        def transcribe_once() -> str:
            segments, _info = self.model.transcribe(str(wav_path), **kwargs)
            # Decoding is lazy, so errors can occur during iteration too.
            return " ".join(segment.text for segment in self._keep_confident(segments))

        try:
            return transcribe_once()
        except RuntimeError as exc:
            if "cuda failed with error out of memory" not in str(exc).lower():
                raise
            _LOGGER.warning("CUDA out of memory during transcription. Retrying once.")

        # Release the failed generator and traceback before retrying.
        time.sleep(0.5)
        return transcribe_once()

    def _keep_confident(self, segments: Iterable[Any]) -> Iterable[Any]:
        """Drop segments below --whisper-avg-logprob-cutoff.

        On noise, Whisper can invent fluent text that no_speech_prob does not
        catch, but its avg_logprob is low. Short segments ("OK.") also score
        low when correct, so those under --whisper-min-words are always kept.
        Words are counted by spaces, so a Chinese or Japanese sentence is one.
        """
        for segment in segments:
            if (
                (self.avg_logprob_cutoff is not None)
                and (segment.avg_logprob < self.avg_logprob_cutoff)
                and (len(segment.text.split()) >= self.min_words)
            ):
                _LOGGER.debug(
                    "Dropping segment (avg_logprob=%.2f): %s",
                    segment.avg_logprob,
                    segment.text,
                )
                continue

            yield segment
