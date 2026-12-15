"""Tests for the onnx-asr backend with a real model from Hugging Face."""

import sys
from pathlib import Path

import pytest

from . import _DIR, _LOCAL_DIR

# Skip the whole module unless onnx-asr is installed.
pytest.importorskip("onnx_asr")

_MODEL = "whisper-base"  # istupakov/whisper-base-onnx, ~110 MB as int8
_REPO_CACHE_NAME = "models--istupakov--whisper-base-onnx"


def test_a_real_model_downloads_into_the_data_dir() -> None:
    from huggingface_hub import constants

    # test_onnx_asr.py imports the handler against stand-in modules.
    sys.modules.pop("wyoming_faster_whisper.onnx_asr_handler", None)
    from wyoming_faster_whisper.onnx_asr_handler import OnnxAsrTranscriber

    transcriber = OnnxAsrTranscriber(
        _MODEL, cache_dir=_LOCAL_DIR, local_files_only=False, quantization="int8"
    )

    # onnx-asr calls huggingface_hub.snapshot_download, which the handler
    # patches so that the files go to --data-dir, not the user's hub cache.
    assert (_LOCAL_DIR / _REPO_CACHE_NAME).is_dir()
    hub_cache = Path(constants.HF_HUB_CACHE).resolve()
    if hub_cache != _LOCAL_DIR.resolve():
        assert not (hub_cache / _REPO_CACHE_NAME).exists()

    # The handler takes 16 kHz audio; the server resamples before calling it.
    text = transcriber.transcribe(_DIR / "turn-on-the-office-lamp.wav", "en")
    # Whisper base int8 hears "office lane"; this checks the backend, not it.
    assert "office" in text.lower()

    # Loading it again needs nothing from the network.
    OnnxAsrTranscriber(
        _MODEL, cache_dir=_LOCAL_DIR, local_files_only=True, quantization="int8"
    )
