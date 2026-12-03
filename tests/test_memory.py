"""Tests for reading the memory available to this process."""

from pathlib import Path

from wyoming_faster_whisper.memory import total_memory_bytes

_GIB = 1024**3


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _meminfo(root: Path, kib: int) -> None:
    _write(
        root,
        "proc/meminfo",
        f"MemTotal:       {kib} kB\nMemFree:         1234 kB\nMemAvailable:    5678 kB\n",
    )


def test_reads_memtotal(tmp_path) -> None:
    # What an 8 GB Raspberry Pi 5 reports.
    _meminfo(tmp_path, 8255488)
    assert total_memory_bytes(tmp_path) == 8255488 * 1024


def test_cgroup_v2_limit_narrows_it(tmp_path) -> None:
    _meminfo(tmp_path, 16 * 1024 * 1024)
    _write(tmp_path, "sys/fs/cgroup/memory.max", f"{2 * _GIB}\n")
    assert total_memory_bytes(tmp_path) == 2 * _GIB


def test_cgroup_v2_without_a_limit(tmp_path) -> None:
    _meminfo(tmp_path, 4 * 1024 * 1024)
    _write(tmp_path, "sys/fs/cgroup/memory.max", "max\n")
    assert total_memory_bytes(tmp_path) == 4 * _GIB


def test_cgroup_v1_limit_and_its_no_limit_value(tmp_path) -> None:
    _meminfo(tmp_path, 16 * 1024 * 1024)
    _write(tmp_path, "sys/fs/cgroup/memory/memory.limit_in_bytes", f"{3 * _GIB}\n")
    assert total_memory_bytes(tmp_path) == 3 * _GIB

    # cgroup v1 says "unlimited" with a huge page-aligned number.
    _write(
        tmp_path,
        "sys/fs/cgroup/memory/memory.limit_in_bytes",
        "9223372036854771712\n",
    )
    assert total_memory_bytes(tmp_path) == 16 * _GIB


def test_a_larger_cgroup_limit_does_not_raise_it(tmp_path) -> None:
    _meminfo(tmp_path, 4 * 1024 * 1024)
    _write(tmp_path, "sys/fs/cgroup/memory.max", f"{64 * _GIB}\n")
    assert total_memory_bytes(tmp_path) == 4 * _GIB


def test_unknown_without_proc_or_cgroup(tmp_path) -> None:
    assert total_memory_bytes(tmp_path) is None


def test_unreadable_values_are_skipped(tmp_path) -> None:
    _write(tmp_path, "proc/meminfo", "MemTotal: lots\n")
    _write(tmp_path, "sys/fs/cgroup/memory.max", "garbage\n")
    assert total_memory_bytes(tmp_path) is None


def test_this_machine_reports_something_plausible() -> None:
    memory = total_memory_bytes()
    assert (memory is None) or (memory > 128 * 1024**2)
