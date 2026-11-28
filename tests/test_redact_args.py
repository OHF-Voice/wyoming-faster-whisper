"""Tests for keeping secrets out of the startup log."""

import argparse

from wyoming_faster_whisper.__main__ import redacted


def test_token_is_masked() -> None:
    args = argparse.Namespace(hass_token="eyJhbGciOi.secret", language="de")
    safe = redacted(args)

    assert safe.hass_token == "<redacted>"
    assert "secret" not in repr(safe)
    assert safe.language == "de"
    # The arguments the server runs with are left alone.
    assert args.hass_token == "eyJhbGciOi.secret"


def test_missing_token_stays_empty() -> None:
    assert redacted(argparse.Namespace(hass_token=None)).hass_token is None
    assert not hasattr(redacted(argparse.Namespace()), "hass_token")
