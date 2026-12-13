"""Operating-system probes for the data-path measurements (macOS; ADR 0005 A7).

Every probe returns None (or an empty result) where the platform offers no such counter, so the
measurement still runs and the record says what is missing.

- `proc_rusage`: a process's resident size, physical footprint and its lifetime maximum, page-ins
  and physical disk bytes read (`proc_pid_rusage`, `rusage_info_v4`). The physical footprint
  counts the memory the process owns (anonymous and dirty pages), not clean file pages it maps,
  so it separates explicit RAM from the page cache.
- `pressure_level`, `swap_used`, `free_bytes`: system memory state (`sysctl`).
- `vm_counters`, `disk_bytes_read`: system-wide counters for before/after deltas (`vm_stat`,
  `ioreg`).
- `resident_fraction`, `evict`: how much of a file sits in the page cache (`mincore`), and its
  removal from there (`msync(MS_INVALIDATE)` over a fresh read-only mapping), so that each setting
  starts cold without root rights.
- `read_npy`: an `.npy` file read into RAM with the page cache bypassed (`F_NOCACHE`), so the
  explicit copy is the only one held.
"""

import ctypes
import fcntl
import mmap
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

DARWIN = sys.platform == "darwin"
_libc = ctypes.CDLL(None, use_errno=True) if DARWIN else None
_RUSAGE_INFO_V4 = 4
_MS_INVALIDATE = 0x0002
PRESSURE_LEVELS = {1: "normal", 2: "warning", 4: "critical"}


class _RusageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time",
            "system_time",
            "pkg_idle_wkups",
            "interrupt_wkups",
            "pageins",
            "wired_size",
            "resident_size",
            "phys_footprint",
            "proc_start_abstime",
            "proc_exit_abstime",
            "child_user_time",
            "child_system_time",
            "child_pkg_idle_wkups",
            "child_interrupt_wkups",
            "child_pageins",
            "child_elapsed_abstime",
            "diskio_bytesread",
            "diskio_byteswritten",
            "cpu_time_qos_default",
            "cpu_time_qos_maintenance",
            "cpu_time_qos_background",
            "cpu_time_qos_utility",
            "cpu_time_qos_legacy",
            "cpu_time_qos_user_initiated",
            "cpu_time_qos_user_interactive",
            "billed_system_time",
            "serviced_system_time",
            "logical_writes",
            "lifetime_max_phys_footprint",
            "instructions",
            "cycles",
            "billed_energy",
            "serviced_energy",
            "interval_max_phys_footprint",
            "runnable_time",
        )
    ]


def proc_rusage(pid: int | None = None) -> dict[str, int] | None:
    """Memory and I/O counters of a process (default: this one); None off macOS or if it ended."""
    if _libc is None:
        return None
    info = _RusageInfoV4()
    if _libc.proc_pid_rusage(
        os.getpid() if pid is None else pid, _RUSAGE_INFO_V4, ctypes.byref(info)
    ):
        return None
    return {
        name: int(getattr(info, name))
        for name in (
            "resident_size",
            "phys_footprint",
            "lifetime_max_phys_footprint",
            "pageins",
            "diskio_bytesread",
        )
    }


def _sysctl_raw(name: str, size: int) -> bytes | None:
    if _libc is None:
        return None
    buf = ctypes.create_string_buffer(size)
    length = ctypes.c_size_t(size)
    if _libc.sysctlbyname(name.encode(), buf, ctypes.byref(length), None, ctypes.c_size_t(0)):
        return None
    return buf.raw[: length.value]


def _sysctl_int(name: str) -> int | None:
    raw = _sysctl_raw(name, 8)
    return None if raw is None else int.from_bytes(raw, sys.byteorder)


def pressure_level() -> int | None:
    """The kernel's memory pressure level: 1 normal, 2 warning, 4 critical."""
    return _sysctl_int("kern.memorystatus_vm_pressure_level")


def swap_used() -> int | None:
    """Bytes of swap in use (`vm.swapusage`: total, available, used, ...)."""
    raw = _sysctl_raw("vm.swapusage", 32)
    return None if raw is None else int.from_bytes(raw[16:24], sys.byteorder)


def free_bytes() -> int | None:
    pages, size = _sysctl_int("vm.page_free_count"), _sysctl_int("hw.pagesize")
    return None if pages is None or size is None else pages * size


def vm_counters() -> dict[str, int]:
    """System-wide paging counters from `vm_stat`, in pages."""
    if not DARWIN:
        return {}
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    wanted = {"Pageins", "Pageouts", "Swapins", "Swapouts", "Compressions", "Decompressions"}
    found = {}
    for line in out.splitlines():
        name, _, value = line.partition(":")
        if name.strip() in wanted:
            found[name.strip().lower()] = int(value.strip().rstrip("."))
    return found


def disk_bytes_read() -> int | None:
    """Bytes read by every block storage device since boot (`ioreg`), system-wide."""
    if not DARWIN:
        return None
    out = subprocess.run(
        ["ioreg", "-c", "IOBlockStorageDriver", "-r", "-w0"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    values = [int(v) for v in re.findall(r'"Bytes \(Read\)"=(\d+)', out)]
    return sum(values) if values else None


def _with_mapping(path: Path, fn: Any) -> Any:
    size = path.stat().st_size
    if size == 0:
        return None
    with open(path, "rb") as f, mmap.mmap(f.fileno(), size, prot=mmap.PROT_READ) as mm:
        view = np.frombuffer(mm, np.uint8)
        try:
            return fn(view.ctypes.data, size)
        finally:
            del view


def resident_fraction(path: Path) -> float | None:
    """The fraction of the file's pages in the page cache; None off macOS or for an empty file."""
    if _libc is None:
        return None
    page = mmap.PAGESIZE

    def count(addr: int, size: int) -> float:
        n = (size + page - 1) // page
        vec = ctypes.create_string_buffer(n)
        if _libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec):
            raise OSError(ctypes.get_errno(), f"mincore {path}")
        return sum(b & 1 for b in vec.raw) / n

    return _with_mapping(Path(path), count)


def evict(path: Path) -> None:
    """Drop the file's pages from the page cache (macOS); a no-op elsewhere."""
    if _libc is None:
        return

    def invalidate(addr: int, size: int) -> None:
        if _libc.msync(ctypes.c_void_p(addr), ctypes.c_size_t(size), _MS_INVALIDATE):
            raise OSError(ctypes.get_errno(), f"msync {path}")

    _with_mapping(Path(path), invalidate)


def read_npy(path: Path) -> np.ndarray:
    """The array of an `.npy` file, read into RAM past the page cache (`F_NOCACHE` on macOS)."""
    with open(path, "rb", buffering=0) as f:
        if DARWIN:
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        if dtype.hasobject or (fortran and len(shape) > 1):
            raise ValueError(f"{path}: only plain C-ordered arrays are read")
        out = np.empty(shape, dtype)
        view = memoryview(out.reshape(-1)).cast("B")
        done = 0
        while done < len(view):
            n = f.readinto(view[done:])
            if not n:
                raise ValueError(f"{path}: the file ends before its array does")
            done += n
    return out
