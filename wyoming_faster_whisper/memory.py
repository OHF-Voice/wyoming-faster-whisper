"""How much memory this process may use, for choosing a default model.

Read without allocating anything: /proc/meminfo for the machine, narrowed by a
cgroup memory limit on the container (docker --memory). Linux only; elsewhere
the answer is unknown and callers pick the smaller model.
"""

from pathlib import Path
from typing import Optional

# cgroup v1 reports "no limit" as a huge page-aligned number rather than "max".
_NO_LIMIT = 1 << 60


def total_memory_bytes(root: Path = Path("/")) -> Optional[int]:
    """Return the memory available to this process in bytes, or None if unknown.

    ``root`` is where /proc and /sys are looked up, for tests.
    """
    limits = []

    try:
        for line in (
            (root / "proc" / "meminfo").read_text(encoding="utf-8").splitlines()
        ):
            if line.startswith("MemTotal:"):
                limits.append(int(line.split()[1]) * 1024)  # reported in kB
                break
    except (OSError, ValueError, IndexError):
        pass

    for limit_file in (
        root / "sys" / "fs" / "cgroup" / "memory.max",  # cgroup v2
        root / "sys" / "fs" / "cgroup" / "memory" / "memory.limit_in_bytes",  # v1
    ):
        try:
            value = limit_file.read_text(encoding="utf-8").strip()
        except OSError:
            continue

        if value == "max":
            continue

        try:
            limit = int(value)
        except ValueError:
            continue

        if 0 < limit < _NO_LIMIT:
            limits.append(limit)

    return min(limits) if limits else None
