"""Exact PCM silence handling in the optional FunASR backend."""

import wave
from unittest.mock import patch

import pytest

pytest.importorskip("funasr")

from wyoming_faster_whisper.funasr_handler import FunASRTranscriber  # noqa: E402


@pytest.mark.parametrize("last_sample", [0, 1, -1])
def test_funasr_skips_only_silent_pcm(tmp_path, last_sample: int) -> None:
    """A single nonzero sample at the very end must still reach the model."""
    wav_path = tmp_path / "input.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        pcm = bytearray(2 * 16000 * 2)
        pcm[-2:] = last_sample.to_bytes(2, "little", signed=True)
        wav.writeframes(pcm)

    with patch("wyoming_faster_whisper.funasr_handler.AutoModel") as model:
        engine = FunASRTranscriber(str(tmp_path), cache_dir=tmp_path)
    generate = model.return_value.generate
    generate.return_value = [{"text": "ok"}]

    text = engine.transcribe(wav_path, language="zh")
    if last_sample == 0:
        assert text == ""
        generate.assert_not_called()
    else:
        assert text == "ok"
        generate.assert_called_once()
        assert generate.call_args.kwargs["input"][-1] == last_sample / 32768
