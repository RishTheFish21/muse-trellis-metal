# SPDX-License-Identifier: Apache-2.0
"""System counters and a local single-model lock."""

import ctypes
import fcntl
import re
import struct
import subprocess

LIBC = ctypes.CDLL(None, use_errno=True)


def sysctl(name, fmt):
    buf = ctypes.create_string_buffer(128)
    size = ctypes.c_size_t(len(buf))
    if LIBC.sysctlbyname(name.encode(), buf, ctypes.byref(size), None, 0):
        raise OSError(ctypes.get_errno(), name)
    return struct.unpack_from(fmt, buf)[0]


def pressure():
    return sysctl("kern.memorystatus_vm_pressure_level", "=i")


def swap():
    return sysctl("vm.swapusage", "=16xQ")


def memory(pid):
    # Darwin rusage_info_v0: UUID, user/system time, wakes, pageins,
    # wired size, resident size, physical footprint. Reserve the full struct.
    buf = ctypes.create_string_buffer(512)
    if LIBC.proc_pid_rusage(pid, 0, buf):
        if ctypes.get_errno() == 3:
            return 0, 0
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return struct.unpack_from("=64xQQ", buf)


def vm():
    """Sample global counters separately, including clean mapped pages."""
    report = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+) bytes", report)[1])
    rows = dict(re.findall(r"^([^:\n]+):\s+(\d+)\.", report, re.MULTILINE))
    labels = {
        "free": "Pages free",
        "wired": "Pages wired down",
        "files": "File-backed pages",
        "anon": "Anonymous pages",
        "compressor": "Pages occupied by compressor",
    }
    return {k: int(rows[v]) * page for k, v in labels.items()}


def job_lock(folder):
    """One model at a time across chat, the browser service and evaluations."""
    folder.mkdir(exist_ok=True, parents=True)
    handle = (folder / "nanoquant.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(
            "Another local model is running. Wait for it to finish or close its chat."
        )
    return handle
