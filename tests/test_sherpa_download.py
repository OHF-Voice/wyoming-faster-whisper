"""Tests for downloading sherpa-onnx models into the cache."""

import io
import random
import tarfile
from fnmatch import fnmatch

import pytest

# Skip the whole module unless sherpa-onnx is installed.
pytest.importorskip("sherpa_onnx")

from wyoming_faster_whisper import sherpa_handler  # noqa: E402

_MODEL_ID = "sherpa-onnx-test-model"


def _archive() -> bytes:
    # Incompressible and several 100k bz2 blocks long, so that a download cut
    # off half-way has already written part of the model.
    noise = random.Random(0).randbytes(400_000)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2", compresslevel=1) as tar:
        for name in ("encoder.int8.onnx", "tokens.txt"):
            data = noise if name.endswith(".onnx") else name.encode() * 1000
            info = tarfile.TarInfo(f"{_MODEL_ID}/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    return buffer.getvalue()


class _Interrupted(io.BytesIO):
    """A response that dies part-way, as a killed download does."""

    def __init__(self, data: bytes, limit: int, error: BaseException) -> None:
        super().__init__(data)
        self.limit = limit
        self.error = error

    def read(self, size=-1):  # type: ignore[no-untyped-def]
        if self.tell() >= self.limit:
            raise self.error

        if (size is None) or (size < 0):
            size = self.limit - self.tell()

        return super().read(min(size, self.limit - self.tell()))


def _serve(monkeypatch, response) -> None:
    monkeypatch.setattr(sherpa_handler.urllib.request, "urlopen", lambda url: response)


def test_download_extracts_the_model(tmp_path, monkeypatch) -> None:
    _serve(monkeypatch, io.BytesIO(_archive()))
    model_dir = sherpa_handler._ensure_model(_MODEL_ID, tmp_path)

    assert model_dir == tmp_path / _MODEL_ID
    assert (model_dir / "tokens.txt").read_bytes() == b"tokens.txt" * 1000
    # Nothing but the model is left in the cache.
    assert [path.name for path in tmp_path.iterdir()] == [_MODEL_ID]


@pytest.mark.parametrize("error", [OSError("connection reset"), KeyboardInterrupt()])
def test_interrupted_download_leaves_no_model(tmp_path, monkeypatch, error) -> None:
    # KeyboardInterrupt stands in for anything that isn't an Exception: the
    # partial model must not survive to be mistaken for a complete one.
    archive = _archive()
    _serve(monkeypatch, _Interrupted(archive, len(archive) // 2, error))
    with pytest.raises(type(error)):
        sherpa_handler._ensure_model(_MODEL_ID, tmp_path)

    assert not list(tmp_path.iterdir())

    # The next attempt downloads it again.
    _serve(monkeypatch, io.BytesIO(archive))
    assert (sherpa_handler._ensure_model(_MODEL_ID, tmp_path) / "tokens.txt").exists()


def test_a_download_finished_elsewhere_is_kept(tmp_path, monkeypatch) -> None:
    other = tmp_path / _MODEL_ID

    class _Racing(io.BytesIO):
        def close(self) -> None:
            # Another process moves its copy into place first.
            other.mkdir(exist_ok=True)
            (other / "tokens.txt").write_text("theirs")
            super().close()

    _serve(monkeypatch, _Racing(_archive()))
    model_dir = sherpa_handler._ensure_model(_MODEL_ID, tmp_path)
    assert (model_dir / "tokens.txt").read_text() == "theirs"
    assert [path.name for path in tmp_path.iterdir()] == [_MODEL_ID]


def test_a_repository_comes_from_the_hub(tmp_path, monkeypatch) -> None:
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        snapshot = tmp_path / "snapshot"
        snapshot.mkdir(exist_ok=True)
        (snapshot / "tokens.txt").write_text("tokens")
        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    model_dir = sherpa_handler._ensure_model(
        "org/model", tmp_path, local_files_only=True, revision="abc123"
    )

    assert model_dir == tmp_path / "sherpa-onnx-hf" / "org--model" / "snapshot"
    assert (model_dir / "tokens.txt").read_text() == "tokens"
    assert calls[0]["repo_id"] == "org/model"
    assert calls[0]["revision"] == "abc123"
    assert calls[0]["local_files_only"] is True
    assert calls[0]["cache_dir"] == str(tmp_path.resolve())
    # Only what sherpa loads: no onnx-asr decoder_joint, no clean-mode graphs.
    assert "tokens.txt" in calls[0]["allow_patterns"]
    assert "*_joint*" in calls[0]["ignore_patterns"]


def _fake_hub(monkeypatch, tmp_path, repo_files):
    """Serve a repository holding repo_files, honoring the download's patterns."""
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        snapshot = tmp_path / "hub" / "snapshot"
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in repo_files:
            if any(fnmatch(name, p) for p in kwargs["allow_patterns"]) and not any(
                fnmatch(name, p) for p in kwargs["ignore_patterns"]
            ):
                (snapshot / name).write_text(name)

        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    return calls


def test_a_repository_with_int8_graphs_gets_only_those(tmp_path, monkeypatch) -> None:
    calls = _fake_hub(
        monkeypatch,
        tmp_path,
        [
            f"{part}.{kind}"
            for part in ("encoder", "decoder", "joiner")
            for kind in ("onnx", "onnx.data", "int8.onnx", "int8.onnx.data")
        ]
        + ["tokens.txt"],
    )

    model_dir = sherpa_handler._ensure_model("org/model", tmp_path)

    assert len(calls) == 1
    assert sorted(p.name for p in model_dir.iterdir()) == [
        "decoder.int8.onnx",
        "decoder.int8.onnx.data",
        "encoder.int8.onnx",
        "encoder.int8.onnx.data",
        "joiner.int8.onnx",
        "joiner.int8.onnx.data",
        "tokens.txt",
    ]


def test_a_repository_without_int8_graphs_gets_the_others(
    tmp_path, monkeypatch
) -> None:
    calls = _fake_hub(
        monkeypatch,
        tmp_path,
        [
            "encoder.onnx",
            "encoder.onnx.data",
            "decoder.onnx",
            "joiner.onnx",
            "decoder_joint-model.onnx",
            "tokens.txt",
            "README.md",
        ],
    )

    model_dir = sherpa_handler._ensure_model("org/model", tmp_path)

    assert len(calls) == 2
    assert sorted(p.name for p in model_dir.iterdir()) == [
        "decoder.onnx",
        "encoder.onnx",
        "encoder.onnx.data",
        "joiner.onnx",
        "tokens.txt",
    ]
    for part in ("encoder", "decoder", "joiner"):
        assert sherpa_handler._find_model_file(model_dir, part).endswith(
            f"/{part}.onnx"
        )


def test_find_model_file_skips_the_onnx_asr_decoder(tmp_path) -> None:
    # A repository laid out for both runtimes, as FLUID_MODEL is.
    for name in (
        "decoder.int8.onnx",
        "decoder.clean.int8.onnx",
        "decoder_joint-model.int8.onnx",
        "encoder-model.int8.onnx",
    ):
        (tmp_path / name).touch()

    assert sherpa_handler._find_model_file(tmp_path, "decoder").endswith(
        "/decoder.int8.onnx"
    )
    assert sherpa_handler._find_model_file(tmp_path, "encoder").endswith(
        "/encoder-model.int8.onnx"
    )


def _hub2_snapshot(cache_dir, commit: str):
    """Lay out a snapshot the way huggingface_hub 2.x does.

    The snapshot links to the repository's blobs, which link on into a store
    shared by every repository and sharded by hash prefix, so a graph and its
    external data end up in different directories.
    """
    repo = cache_dir / "models--org--model"
    snapshot = repo / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir(exist_ok=True)
    for name, digest in (
        ("encoder.int8.onnx", "aa11"),
        ("encoder.int8.onnx.data", "bb22"),
        ("tokens.txt", "cc33"),
    ):
        shard = cache_dir / "blobs" / digest[:2]
        shard.mkdir(parents=True, exist_ok=True)
        (shard / digest).write_text(f"{commit} {name}")
        (repo / "blobs" / digest).symlink_to(f"../../blobs/{digest[:2]}/{digest}")
        (snapshot / name).symlink_to(f"../../blobs/{digest}")

    return snapshot


def test_a_snapshot_gets_a_directory_of_its_own(tmp_path) -> None:
    snapshot = _hub2_snapshot(tmp_path, "rev1")
    # What onnxruntime rejects: the graph and its data resolve apart.
    graph = (snapshot / "encoder.int8.onnx").resolve()
    data = (snapshot / "encoder.int8.onnx.data").resolve()
    assert graph.parent != data.parent

    model_dir = sherpa_handler._link_snapshot(snapshot, tmp_path, "org/model")

    assert model_dir == tmp_path / "sherpa-onnx-hf" / "org--model" / "rev1"
    for name in ("encoder.int8.onnx", "encoder.int8.onnx.data", "tokens.txt"):
        path = model_dir / name
        assert not path.is_symlink()
        assert path.resolve().parent == model_dir.resolve()
        assert path.read_text() == f"rev1 {name}"
        # A hardlink, not a copy.
        assert path.samefile((snapshot / name).resolve())

    # Linking again (every start) changes nothing.
    assert sherpa_handler._link_snapshot(snapshot, tmp_path, "org/model") == model_dir
    assert sorted(p.name for p in model_dir.iterdir()) == [
        "encoder.int8.onnx",
        "encoder.int8.onnx.data",
        "tokens.txt",
    ]


def test_a_new_revision_replaces_the_old_links(tmp_path) -> None:
    old = sherpa_handler._link_snapshot(
        _hub2_snapshot(tmp_path / "a", "rev1"), tmp_path, "org/model"
    )
    new = sherpa_handler._link_snapshot(
        _hub2_snapshot(tmp_path / "b", "rev2"), tmp_path, "org/model"
    )

    assert not old.exists()
    assert (new / "tokens.txt").read_text() == "rev2 tokens.txt"


def test_a_snapshot_on_another_file_system_is_copied(tmp_path, monkeypatch) -> None:
    def no_link(src, dst):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(sherpa_handler.os, "link", no_link)
    model_dir = sherpa_handler._link_snapshot(
        _hub2_snapshot(tmp_path, "rev1"), tmp_path, "org/model"
    )

    assert (model_dir / "encoder.int8.onnx.data").read_text() == (
        "rev1 encoder.int8.onnx.data"
    )
    assert not list(model_dir.glob(".*.partial"))
