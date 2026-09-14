from __future__ import annotations

from datetime import datetime
import os
import sys

try:
    from memory_profiler import memory_usage
except Exception:  # pragma: no cover
    memory_usage = None

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


def timestamp() -> str:
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def current_memory_gb() -> float:
    if memory_usage is not None:
        return float(memory_usage()[0]) / 1024.0
    if psutil is not None:
        process = psutil.Process(os.getpid())
        return float(process.memory_info().rss) / (1024.0**3)
    return float('nan')


def peak_memory_gb() -> float:
    # Linux reports ru_maxrss in KiB. macOS reports it in bytes.
    try:
        import resource

        max_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return max_rss / (1024.0**3)
        return max_rss / (1024.0**2)
    except Exception:
        pass

    # Linux fallback: VmHWM is the RSS high-water mark in kB.
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / (1024.0**2)
    except Exception:
        pass

    return float('nan')


def print_peak_memory_report(rank: int, prefix: str = "total script") -> None:
    peak_gb = peak_memory_gb()
    print(
        f"[{rank}] {prefix} at {timestamp()}, peak process memory used: {peak_gb:.3f} GB",
        flush=True,
    )
    print(
        f"[{rank}] peak process memory source: ru_maxrss/VmHWM high-water mark",
        flush=True,
    )


def print_memory_report(rank: int, prefix: str) -> None:
    mem_now = current_memory_gb()
    print(f"[{rank}] {prefix} at {timestamp()}, process memory used: {mem_now:.3f} GB", flush=True)

    if psutil is None:
        print(f"[{rank}] Node memory usage: psutil unavailable", flush=True)
        return

    mem = psutil.virtual_memory()
    total_gb = mem.total / (1024**3)
    used_gb = (mem.total - mem.available) / (1024**3)
    print(f"[{rank}] Node memory usage: used = {used_gb:.2f} GB / total = {total_gb:.2f} GB", flush=True)
