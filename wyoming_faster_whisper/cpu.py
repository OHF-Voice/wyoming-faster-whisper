"""The default for --cpu-threads: one thread per physical core we may run on.

Inference here is matrix multiplication, which saturates a core's execution
units on its own, so a second hyperthread on the same core adds contention
rather than throughput. Measured on an 8-core/16-thread Ryzen 7 5700X, every
backend was fastest at 8 threads and slower at 16 than at the old default of
4 (ms per command):

    threads   qwen3-asr   sherpa (Parakeet)   faster-whisper (medium-int8)
          4         478                 146                           2877
          8         402                 133                           2316
         16         518                 234                           2648

onnxruntime makes the same choice for its own default.
"""

import os
from pathlib import Path
from typing import Optional


def default_cpu_threads(root: Path = Path("/")) -> int:
    """Return the number of physical cores this process may run on.

    CPU affinity (taskset, docker --cpuset-cpus) and a cgroup CPU quota on
    the container (docker --cpus) narrow it. Off Linux every logical CPU counts.
    ``root`` is where /sys is looked up, for tests.
    """
    if hasattr(os, "sched_getaffinity"):
        cpus = os.sched_getaffinity(0)
    else:
        cpus = set(range(os.cpu_count() or 1))

    cpu_dir = root / "sys" / "devices" / "system" / "cpu"
    try:
        # Hyperthreads of one core share a siblings list.
        threads = len(
            {
                (cpu_dir / f"cpu{cpu}" / "topology" / "thread_siblings_list")
                .read_text(encoding="utf-8")
                .strip()
                for cpu in cpus
            }
        )
    except OSError:
        threads = len(cpus)

    quota = _cpu_quota_threads(root / "sys/fs/cgroup")
    if quota is not None:
        threads = min(threads, quota)

    return max(1, threads)


def _cpu_quota_threads(cgroup: Path) -> Optional[int]:
    """Return the whole CPUs allowed by the container's CFS quota, if set."""
    try:
        quota, period = (cgroup / "cpu.max").read_text(encoding="utf-8").split()
    except FileNotFoundError:
        # The v1 CPU controller can be mounted alone or alongside cpuacct.
        for name in ("cpu", "cpu,cpuacct"):
            controller = cgroup / name
            try:
                quota = (controller / "cpu.cfs_quota_us").read_text(encoding="utf-8")
                period = (controller / "cpu.cfs_period_us").read_text(encoding="utf-8")
                break
            except OSError:
                continue
        else:
            return None
    except (OSError, ValueError):
        return None

    try:
        quota_us, period_us = int(quota), int(period)
    except ValueError:
        return None  # includes v2's "max"

    if quota_us <= 0 or period_us <= 0:
        return None  # includes v1's unlimited quota (-1)

    return quota_us // period_us
