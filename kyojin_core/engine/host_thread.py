# SPDX-License-Identifier: MIT
"""What the OS is told about the thread that feeds the device."""
import ctypes
import sys

USER_INITIATED = 0x19          # <sys/qos.h>
_EXTENDED_INFO = 5             # <mach/thread_info.h> THREAD_EXTENDED_INFO


def foreground() -> bool:
    """macOS: the calling thread at quality of service user-initiated, because a request waits for every step it encodes. At the default class a busy
    machine moves it to the slower cores (eager decode step beside 16 busy loops: 17.4-18.0 ms to build it, against 12.7-13.0 at this
    class and 12.8 when quiet). A process the system holds below this class (background, utility) stays there. False = nothing was changed"""
    if sys.platform != "darwin":
        return False
    return ctypes.CDLL(None).pthread_set_qos_class_self_np(USER_INITIATED, 0) == 0


class _Info(ctypes.Structure):  # thread_extended_info
    _fields_ = ([(n, ctypes.c_uint64) for n in ("user", "system")]
                + [(n, ctypes.c_int32) for n in ("cpu", "policy", "run", "flags", "sleep", "curpri", "priority", "maxpriority")] + [("name", ctypes.c_char * 64)])


def priority() -> int | None:
    """the scheduling priority the kernel gives the calling thread (37 = user-initiated, 31 = default, 20 = utility, 4 = background), None where
    it cannot be read. foreground() succeeds in a process held lower too: only this shows it"""
    if sys.platform != "darwin":
        return None
    lib, info = ctypes.CDLL(None), _Info()
    lib.mach_thread_self.restype = ctypes.c_uint
    n = ctypes.c_uint(ctypes.sizeof(info) // 4)
    return info.priority if lib.thread_info(lib.mach_thread_self(), _EXTENDED_INFO, ctypes.byref(info), ctypes.byref(n)) == 0 else None
