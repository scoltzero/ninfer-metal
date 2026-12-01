#!/usr/bin/env python3
"""Hardware-adaptive host profiler & real-time load-aware resource guard for MIV packer/encoder.

Zero external dependencies: relies solely on Python standard library + ctypes calls into macOS
`libSystem` (`sysctlbyname`, `host_statistics64`, `host_statistics`, `task_info`), `libobjc`
(`NSProcessInfo.thermalState`), and optional `libmivfp4_encoder.dylib` device telemetry.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import resource
import struct
import sys
import threading
import time
from typing import Any, Callable, Iterator

RESOURCE_PROFILES: tuple[str, ...] = ("auto", "eco", "balanced", "max")

# macOS pthread QoS class constants (<sys/qos.h>)
QOS_CLASS_USER_INITIATED = 0x19
QOS_CLASS_UTILITY = 0x11
QOS_CLASS_BACKGROUND = 0x09
WORKER_QOS_CLASSES: dict[str, int] = {
    "user_initiated": QOS_CLASS_USER_INITIATED,
    "utility": QOS_CLASS_UTILITY,
    "background": QOS_CLASS_BACKGROUND,
}

# macOS 15+ Apple Accelerate thread-local BLAS threading enum (<vecLib/thread_api.h>)
BLAS_THREADING_MULTI_THREADED = 0
BLAS_THREADING_SINGLE_THREADED = 1
_BLAS_THREADING_BY_NAME: dict[str, int] = {
    "multi_threaded": BLAS_THREADING_MULTI_THREADED,
    "single_threaded": BLAS_THREADING_SINGLE_THREADED,
}
_BLAS_THREADING_TO_NAME: dict[int, str] = {
    BLAS_THREADING_MULTI_THREADED: "multi_threaded",
    BLAS_THREADING_SINGLE_THREADED: "single_threaded",
}

_GIB = 1 << 30
_MIB = 1 << 20

# macOS Mach constants verified against macOS ARM64 SDK headers
_HOST_CPU_LOAD_INFO = 3
_HOST_CPU_LOAD_INFO_COUNT = 4
_HOST_VM_INFO64 = 4
_HOST_VM_INFO64_COUNT = 104
_HOST_VM_INFO64_REV0_COUNT = 38
_TASK_VM_INFO = 22
_TASK_VM_INFO_COUNT = 93
_TASK_VM_INFO_REV0_COUNT = 42

# Exact byte offsets inside vm_statistics64_data_t & task_vm_info_data_t
_VM64_OFF_FREE = 0
_VM64_OFF_ACTIVE = 4
_VM64_OFF_INACTIVE = 8
_VM64_OFF_WIRE = 12
_VM64_OFF_PURGEABLE = 88
_VM64_OFF_COMPRESSOR = 128
_TASK_VM_OFF_PHYS_FOOTPRINT = 144


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else (hi if val > hi else val)


def _clamp_float(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


class _DarwinNative:
    """Lazy ctypes bindings for macOS libSystem and Objective-C thermalState (safe no-op on non-Darwin)."""

    def __init__(self) -> None:
        self.ok = False
        self.libsystem: ctypes.CDLL | None = None
        self.libobjc: ctypes.CDLL | None = None
        self._has_pthread_qos = False
        self._accel_lock = threading.Lock()
        self._accel_checked = False
        self._blas_set_threading: Any = None
        self._blas_get_threading: Any = None
        self.page_size = 16384
        if sys.platform != "darwin":
            return
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            lib.sysctlbyname.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.sysctlbyname.restype = ctypes.c_int

            lib.mach_host_self.argtypes = []
            lib.mach_host_self.restype = ctypes.c_uint32

            lib.mach_task_self.argtypes = []
            lib.mach_task_self.restype = ctypes.c_uint32

            lib.host_statistics64.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.host_statistics64.restype = ctypes.c_int

            lib.host_statistics.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.host_statistics.restype = ctypes.c_int

            lib.task_info.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.task_info.restype = ctypes.c_int

            try:
                lib.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint32, ctypes.c_int]
                lib.pthread_set_qos_class_self_np.restype = ctypes.c_int
                self._has_pthread_qos = True
            except AttributeError:
                self._has_pthread_qos = False

            self.libsystem = lib
            self.ok = True
            ps = self.sysctl_int("hw.pagesize")
            if ps and ps > 0:
                self.page_size = int(ps)
        except Exception:
            self.ok = False

        try:
            # Ensure Foundation is loaded so NSProcessInfo exists in pure Python processes
            ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            self._objc_msg_ptr = ctypes.CFUNCTYPE(
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
            )(("objc_msgSend", objc))
            self._objc_msg_int = ctypes.CFUNCTYPE(
                ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_void_p
            )(("objc_msgSend", objc))
            self._ns_proc_cls = objc.objc_getClass(b"NSProcessInfo")
            self._sel_process_info = objc.sel_registerName(b"processInfo")
            self._sel_thermal_state = objc.sel_registerName(b"thermalState")
            self.libobjc = objc
        except Exception:
            self.libobjc = None

    def sysctl_int(self, name: str) -> int | None:
        if not self.ok or self.libsystem is None:
            return None
        bname = name.encode("ascii")
        buf = ctypes.c_uint64(0)
        sz = ctypes.c_size_t(8)
        rc = self.libsystem.sysctlbyname(bname, ctypes.byref(buf), ctypes.byref(sz), None, 0)
        if rc != 0:
            return None
        if sz.value == 4:
            return int(ctypes.c_uint32.from_buffer(buf).value)
        if sz.value == 8:
            return int(buf.value)
        return None

    def sysctl_str(self, name: str) -> str:
        if not self.ok or self.libsystem is None:
            return ""
        bname = name.encode("ascii")
        sz = ctypes.c_size_t(0)
        if self.libsystem.sysctlbyname(bname, None, ctypes.byref(sz), None, 0) != 0 or sz.value <= 0:
            return ""
        buf = ctypes.create_string_buffer(sz.value)
        if self.libsystem.sysctlbyname(bname, buf, ctypes.byref(sz), None, 0) != 0:
            return ""
        return buf.value.decode("utf-8", errors="replace").strip()

    def vm_stats(self) -> tuple[int, int, int, int, int, int] | None:
        """Return (free_pages, active_pages, inactive_pages, wire_pages, purgeable_pages, compressor_pages)."""
        if not self.ok or self.libsystem is None:
            return None
        host = self.libsystem.mach_host_self()
        buf = ctypes.create_string_buffer(512)
        for req_count in (_HOST_VM_INFO64_COUNT, _HOST_VM_INFO64_REV0_COUNT):
            cnt = ctypes.c_uint32(req_count)
            kr = self.libsystem.host_statistics64(host, _HOST_VM_INFO64, buf, ctypes.byref(cnt))
            if kr == 0 and cnt.value * 4 >= _VM64_OFF_COMPRESSOR + 4:
                raw = buf.raw
                free_p = struct.unpack_from("<I", raw, _VM64_OFF_FREE)[0]
                active_p = struct.unpack_from("<I", raw, _VM64_OFF_ACTIVE)[0]
                inactive_p = struct.unpack_from("<I", raw, _VM64_OFF_INACTIVE)[0]
                wire_p = struct.unpack_from("<I", raw, _VM64_OFF_WIRE)[0]
                purgeable_p = struct.unpack_from("<I", raw, _VM64_OFF_PURGEABLE)[0]
                comp_p = struct.unpack_from("<I", raw, _VM64_OFF_COMPRESSOR)[0]
                return (free_p, active_p, inactive_p, wire_p, purgeable_p, comp_p)
        return None

    def cpu_ticks(self) -> tuple[int, int, int, int] | None:
        """Return cumulative (user, system, idle, nice) host CPU ticks."""
        if not self.ok or self.libsystem is None:
            return None
        host = self.libsystem.mach_host_self()
        arr = (ctypes.c_uint32 * _HOST_CPU_LOAD_INFO_COUNT)()
        cnt = ctypes.c_uint32(_HOST_CPU_LOAD_INFO_COUNT)
        kr = self.libsystem.host_statistics(host, _HOST_CPU_LOAD_INFO, arr, ctypes.byref(cnt))
        if kr != 0:
            return None
        return (int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3]))

    def task_phys_footprint(self) -> int:
        if not self.ok or self.libsystem is None:
            return 0
        task = self.libsystem.mach_task_self()
        buf = ctypes.create_string_buffer(512)
        for req_count in (_TASK_VM_INFO_COUNT, _TASK_VM_INFO_REV0_COUNT):
            cnt = ctypes.c_uint32(req_count)
            kr = self.libsystem.task_info(task, _TASK_VM_INFO, buf, ctypes.byref(cnt))
            if kr == 0 and cnt.value * 4 >= _TASK_VM_OFF_PHYS_FOOTPRINT + 8:
                return int(struct.unpack_from("<Q", buf.raw, _TASK_VM_OFF_PHYS_FOOTPRINT)[0])
        return 0

    def thermal_state(self) -> int:
        if self.libobjc is None or not getattr(self, "_ns_proc_cls", None):
            return 0
        try:
            proc_info = self._objc_msg_ptr(self._ns_proc_cls, self._sel_process_info)
            if not proc_info:
                return 0
            st = int(self._objc_msg_int(proc_info, self._sel_thermal_state))
            return _clamp_int(st, 0, 3)
        except Exception:
            return 0

    def set_thread_qos(self, qos_class: int, relative_priority: int = 0) -> bool:
        if not self.ok or self.libsystem is None or not self._has_pthread_qos:
            return False
        try:
            return int(
                self.libsystem.pthread_set_qos_class_self_np(
                    ctypes.c_uint32(qos_class), ctypes.c_int(relative_priority)
                )
            ) == 0
        except Exception:
            return False

    def _ensure_accelerate_blas(self) -> None:
        if self._accel_checked:
            return
        with self._accel_lock:
            if self._accel_checked:
                return
            self._accel_checked = True
            if sys.platform != "darwin":
                return
            try:
                acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
                set_fn = acc.BLASSetThreading
                set_fn.argtypes = [ctypes.c_uint32]
                set_fn.restype = ctypes.c_int
                get_fn = acc.BLASGetThreading
                get_fn.argtypes = []
                get_fn.restype = ctypes.c_uint32
                self._blas_set_threading = set_fn
                self._blas_get_threading = get_fn
            except Exception:
                self._blas_set_threading = None
                self._blas_get_threading = None

    def set_blas_threading(self, mode_code: int) -> bool:
        self._ensure_accelerate_blas()
        if self._blas_set_threading is None:
            return False
        try:
            return int(self._blas_set_threading(ctypes.c_uint32(mode_code))) == 0
        except Exception:
            return False

    def get_blas_threading(self) -> int | None:
        self._ensure_accelerate_blas()
        if self._blas_get_threading is None:
            return None
        try:
            return int(self._blas_get_threading())
        except Exception:
            return None


_NATIVE: _DarwinNative | None = None
_NATIVE_LOCK = threading.Lock()


def _native() -> _DarwinNative:
    global _NATIVE
    if _NATIVE is None:
        with _NATIVE_LOCK:
            if _NATIVE is None:
                _NATIVE = _DarwinNative()
    return _NATIVE


_METAL_PROBE_CACHE: dict[str, tuple[bool, str, int]] = {}
_HW_PROBE_CACHE: dict[str, HostHardware] = {}
_PROBE_CACHE_LOCK = threading.Lock()


def _probe_metal_via_bridge(metal_encoder_dir: Path | str | None = None) -> tuple[bool, str, int]:
    """Query Metal device name & recommendedMaxWorkingSetSize via bridge.mm dylib if available."""
    key = str(Path(metal_encoder_dir).resolve()) if metal_encoder_dir is not None else ""
    with _PROBE_CACHE_LOCK:
        cached = _METAL_PROBE_CACHE.get(key)
        if cached is not None:
            return cached
    result = (False, "", 0)
    try:
        # Locate m5_mivfp4_metal next to encoder/ or co-located miv_tools/
        here = Path(__file__).resolve().parent
        search_dirs = [here, here.parent / "encoder"]
        for d in search_dirs:
            if d.is_dir() and str(d) not in sys.path:
                sys.path.append(str(d))
        import m5_mivfp4_metal as mm  # type: ignore

        info = mm.probe_metal_device_info(metal_encoder_dir)
        if info is not None and info.get("available"):
            result = (
                True,
                str(info.get("device_name", "")),
                int(info.get("recommended_max_working_set_bytes", 0)),
            )
    except Exception:
        pass
    with _PROBE_CACHE_LOCK:
        _METAL_PROBE_CACHE[key] = result
    return result


@dataclass(frozen=True)
class HostHardware:
    total_mem_bytes: int
    p_cores: int
    e_cores: int
    total_cores: int
    cpu_brand: str
    s_cores: int = 0
    perf_levels: tuple[tuple[str, int], ...] = ()
    metal_available: bool = False
    metal_device_name: str = ""
    metal_recommended_working_set_bytes: int = 0
    page_size: int = 16384

    @property
    def total_mem_gib(self) -> float:
        return self.total_mem_bytes / float(_GIB)

    @property
    def compute_cores(self) -> int:
        return int(self.s_cores) + int(self.p_cores)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_mem_bytes": int(self.total_mem_bytes),
            "total_mem_gib": round(self.total_mem_gib, 2),
            "s_cores": int(self.s_cores),
            "p_cores": int(self.p_cores),
            "e_cores": int(self.e_cores),
            "compute_cores": int(self.compute_cores),
            "total_cores": int(self.total_cores),
            "perf_levels": [
                {"name": str(name), "physicalcpu": int(cnt)} for name, cnt in self.perf_levels
            ],
            "cpu_brand": self.cpu_brand,
            "metal_available": bool(self.metal_available),
            "metal_device_name": self.metal_device_name,
            "metal_recommended_working_set_bytes": int(self.metal_recommended_working_set_bytes),
            "metal_recommended_working_set_gib": round(
                self.metal_recommended_working_set_bytes / float(_GIB), 2
            ),
            "page_size": int(self.page_size),
        }


def _classify_perflevel_name(name: str, level_idx: int, num_levels: int) -> str:
    low = name.strip().lower()
    if "super" in low:
        return "super"
    if "performance" in low:
        return "performance"
    if "efficiency" in low:
        return "efficiency"
    if num_levels >= 3:
        if level_idx == 0:
            return "super"
        if level_idx == 1:
            return "performance"
        return "efficiency"
    return "performance" if level_idx == 0 else "efficiency"


def probe_host_hardware(
    metal_encoder_dir: Path | str | None = None,
    *,
    probe_metal: bool = True,
    bridge_probe_fn: Callable[[Path | str | None], tuple[bool, str, int]] | None = None,
    sysctl_int_fn: Callable[[str], int | None] | None = None,
    sysctl_str_fn: Callable[[str], str] | None = None,
) -> HostHardware:
    """Probe static host CPU/RAM/Metal topology with zero third-party dependencies."""
    use_cache = (
        bridge_probe_fn is None and sysctl_int_fn is None and sysctl_str_fn is None
    )
    cache_key: str | None = None
    if use_cache:
        dir_key = str(Path(metal_encoder_dir).resolve()) if metal_encoder_dir is not None else ""
        cache_key = f"{int(probe_metal)}:{dir_key}"
        with _PROBE_CACHE_LOCK:
            cached_hw = _HW_PROBE_CACHE.get(cache_key)
            if cached_hw is not None:
                return cached_hw

    nat = _native()
    get_int = sysctl_int_fn or nat.sysctl_int
    get_str = sysctl_str_fn or nat.sysctl_str

    total_cores = max(1, int(get_int("hw.physicalcpu") or os.cpu_count() or 4))
    nperf = int(get_int("hw.nperflevels") or 0)
    s_cores = 0
    p_cores = 0
    e_cores = 0
    levels_list: list[tuple[str, int]] = []

    if nperf > 0:
        for i in range(nperf):
            cnt = int(get_int(f"hw.perflevel{i}.physicalcpu") or 0)
            if cnt <= 0:
                continue
            raw_name = (get_str(f"hw.perflevel{i}.name") or "").strip()
            bucket = _classify_perflevel_name(raw_name, i, nperf)
            if bucket == "super":
                s_cores += cnt
                disp_name = raw_name or "Super"
            elif bucket == "performance":
                p_cores += cnt
                disp_name = raw_name or "Performance"
            else:
                e_cores += cnt
                disp_name = raw_name or "Efficiency"
            levels_list.append((disp_name, cnt))
    else:
        # Legacy fallback when hw.nperflevels is absent (non-Darwin or older kernels)
        for i in (0, 1):
            cnt = int(get_int(f"hw.perflevel{i}.physicalcpu") or 0)
            if cnt <= 0:
                continue
            raw_name = (get_str(f"hw.perflevel{i}.name") or "").strip()
            bucket = _classify_perflevel_name(raw_name, i, 2)
            if bucket == "super":
                s_cores += cnt
                disp_name = raw_name or "Super"
            elif bucket == "performance":
                p_cores += cnt
                disp_name = raw_name or "Performance"
            else:
                e_cores += cnt
                disp_name = raw_name or "Efficiency"
            levels_list.append((disp_name, cnt))

    if (s_cores + p_cores + e_cores) <= 0:
        p_cores = total_cores
        levels_list = [("Performance", total_cores)]
    elif (s_cores + p_cores + e_cores) > total_cores:
        total_cores = s_cores + p_cores + e_cores

    mem_bytes = get_int("hw.memsize")
    if not mem_bytes or mem_bytes <= 0:
        try:
            mem_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except Exception:
            mem_bytes = 16 * _GIB
    brand = get_str("machdep.cpu.brand_string") or f"{sys.platform}-cpu"
    if probe_metal or bridge_probe_fn is not None:
        probe_fn = bridge_probe_fn or _probe_metal_via_bridge
        metal_ok, metal_name, metal_ws = probe_fn(metal_encoder_dir)
    else:
        metal_ok, metal_name, metal_ws = (False, "", 0)
    hw = HostHardware(
        total_mem_bytes=int(mem_bytes),
        s_cores=int(s_cores),
        p_cores=int(p_cores),
        e_cores=int(e_cores),
        total_cores=int(total_cores),
        perf_levels=tuple(levels_list),
        cpu_brand=brand,
        metal_available=bool(metal_ok),
        metal_device_name=str(metal_name),
        metal_recommended_working_set_bytes=int(max(0, metal_ws)),
        page_size=int(nat.page_size),
    )
    if cache_key is not None:
        with _PROBE_CACHE_LOCK:
            _HW_PROBE_CACHE[cache_key] = hw
    return hw


def set_current_thread_qos(qos_name: str, relative_priority: int = 0) -> bool:
    """Set macOS pthread QoS class on the calling thread (silent no-op on non-macOS)."""
    code = WORKER_QOS_CLASSES.get(str(qos_name or "").strip().lower())
    if code is None:
        return False
    return _native().set_thread_qos(code, int(relative_priority))


def set_current_thread_blas_threading(mode: str) -> bool:
    """Set Apple Accelerate thread-local BLAS threading mode (`single_threaded` | `multi_threaded`)."""
    code = _BLAS_THREADING_BY_NAME.get(str(mode or "").strip().lower())
    if code is None:
        return False
    return _native().set_blas_threading(code)


def get_current_thread_blas_threading() -> str | None:
    """Query Apple Accelerate thread-local BLAS threading mode (`single_threaded` | `multi_threaded` | None)."""
    code = _native().get_blas_threading()
    if code is None:
        return None
    return _BLAS_THREADING_TO_NAME.get(code)


@contextlib.contextmanager
def blas_threading_scope(mode: str) -> Iterator[bool]:
    """Thread-local context manager to switch Accelerate BLAS threading and restore on exit."""
    prev = get_current_thread_blas_threading()
    applied = set_current_thread_blas_threading(mode)
    try:
        yield applied
    finally:
        if applied and prev is not None:
            set_current_thread_blas_threading(prev)


def make_worker_initializer(
    worker_qos: str,
    *,
    blas_threading: str | None = None,
) -> Callable[[], None]:
    """Return a ThreadPoolExecutor initializer that applies macOS QoS and optional BLAS threading."""
    def _init_worker() -> None:
        set_current_thread_qos(worker_qos)
        if blas_threading is not None:
            set_current_thread_blas_threading(blas_threading)

    return _init_worker


def sample_process_rss_bytes() -> int:
    """Return process peak RSS in bytes (macOS `ru_maxrss` is bytes; Linux is KiB)."""
    val = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return val if sys.platform == "darwin" else val * 1024


def sample_process_phys_footprint_bytes() -> int:
    """Return macOS real physical footprint (`task_vm_info.phys_footprint`, excluding clean mmap)."""
    fp = _native().task_phys_footprint()
    return fp if fp > 0 else sample_process_rss_bytes()


def sample_thermal_state() -> int:
    """Return thermal state: 0=nominal, 1=fair, 2=serious, 3=critical."""
    return _native().thermal_state()


@dataclass(frozen=True)
class HostMetrics:
    timestamp_s: float
    vm_pressure_level: int  # 1=normal, 2=warn, 4=critical
    available_mem_bytes: int
    total_mem_bytes: int
    compressor_bytes: int
    cpu_busy_ratio: float  # [0, 1] overall host CPU busy
    external_cpu_busy_ratio: float  # [0, 1] host CPU busy attributable to OTHER processes
    load_1m_per_core: float
    thermal_state: int  # 0=nominal, 1=fair, 2=serious, 3=critical
    process_rss_bytes: int
    process_phys_footprint_bytes: int

    @property
    def available_ratio(self) -> float:
        return self.available_mem_bytes / float(max(1, self.total_mem_bytes))

    @property
    def compressor_ratio(self) -> float:
        return self.compressor_bytes / float(max(1, self.total_mem_bytes))


class HostMetricsSampler:
    """Stateful lightweight OS sampler (~0.05 ms/call, zero hot locks)."""

    def __init__(self, hw: HostHardware):
        self.hw = hw
        self._prev_ticks: tuple[int, int, int, int] | None = None
        self._prev_wall: float | None = None
        self._prev_proc_cpu: float | None = None

    def sample(self) -> HostMetrics:
        nat = _native()
        now = time.monotonic()
        pressure = int(nat.sysctl_int("kern.memorystatus_vm_pressure_level") or 1)
        vm = nat.vm_stats()
        if vm is not None:
            free_p, _active_p, inactive_p, _wire_p, purgeable_p, comp_p = vm
            avail_b = int(free_p + inactive_p + purgeable_p) * int(self.hw.page_size)
            comp_b = int(comp_p) * int(self.hw.page_size)
        else:
            avail_b = int(self.hw.total_mem_bytes * 0.5)
            comp_b = 0

        cpu_busy = 0.0
        ext_busy = 0.0
        ticks = nat.cpu_ticks()
        proc_cpu = time.process_time()
        if ticks is not None and self._prev_ticks is not None and self._prev_wall is not None:
            du = (ticks[0] - self._prev_ticks[0]) & 0xFFFFFFFF
            ds = (ticks[1] - self._prev_ticks[1]) & 0xFFFFFFFF
            di = (ticks[2] - self._prev_ticks[2]) & 0xFFFFFFFF
            dn = (ticks[3] - self._prev_ticks[3]) & 0xFFFFFFFF
            tot = du + ds + di + dn
            if tot > 0:
                cpu_busy = _clamp_float((du + ds + dn) / float(tot), 0.0, 1.0)
                dt_wall = max(now - self._prev_wall, 1e-3)
                d_proc = max(0.0, proc_cpu - (self._prev_proc_cpu or proc_cpu))
                self_share = _clamp_float(
                    d_proc / (dt_wall * max(1, self.hw.total_cores)), 0.0, 1.0
                )
                ext_busy = _clamp_float(cpu_busy - self_share, 0.0, 1.0)
        self._prev_ticks = ticks
        self._prev_wall = now
        self._prev_proc_cpu = proc_cpu

        try:
            load_1m = float(os.getloadavg()[0]) / float(max(1, self.hw.total_cores))
        except OSError:
            load_1m = 0.0

        return HostMetrics(
            timestamp_s=now,
            vm_pressure_level=pressure,
            available_mem_bytes=max(0, min(avail_b, self.hw.total_mem_bytes)),
            total_mem_bytes=self.hw.total_mem_bytes,
            compressor_bytes=max(0, comp_b),
            cpu_busy_ratio=cpu_busy,
            external_cpu_busy_ratio=ext_busy,
            load_1m_per_core=load_1m,
            thermal_state=nat.thermal_state(),
            process_rss_bytes=sample_process_rss_bytes(),
            process_phys_footprint_bytes=sample_process_phys_footprint_bytes(),
        )


@dataclass(frozen=True)
class HostResourcePlan:
    hardware: HostHardware
    tier: str  # "compact" | "pro" | "max" | "ultra"
    resource_profile: str  # "auto" | "eco" | "balanced" | "max"
    workload: str  # "encode" | "pack" | "transcode"
    source_bytes: int
    mem_budget_bytes: int
    windowed: bool
    packer_window_budget_bytes: int
    target_workers: int
    min_workers: int
    prefetch_depth: int
    metal_slots: int
    ple_workers: int
    max_layer_fp32_bytes: int
    max_object_bytes: int
    worker_qos: str = "user_initiated"  # "user_initiated" | "utility" | "background"
    blas_threading_mode: str = "multi_threaded"  # "multi_threaded" | "single_threaded_workers"

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware.to_dict(),
            "tier": self.tier,
            "resource_profile": self.resource_profile,
            "workload": self.workload,
            "source_bytes": int(self.source_bytes),
            "source_gib": round(self.source_bytes / float(_GIB), 3),
            "mem_budget_bytes": int(self.mem_budget_bytes),
            "mem_budget_gib": round(self.mem_budget_bytes / float(_GIB), 2),
            "windowed": bool(self.windowed),
            "packer_window_budget_bytes": int(self.packer_window_budget_bytes),
            "packer_window_budget_gib": round(self.packer_window_budget_bytes / float(_GIB), 2),
            "target_workers": int(self.target_workers),
            "min_workers": int(self.min_workers),
            "prefetch_depth": int(self.prefetch_depth),
            "metal_slots": int(self.metal_slots),
            "ple_workers": int(self.ple_workers),
            "worker_qos": self.worker_qos,
            "blas_threading_mode": self.blas_threading_mode,
            "max_layer_fp32_bytes": int(self.max_layer_fp32_bytes),
            "max_object_bytes": int(self.max_object_bytes),
        }


def _classify_host_tier(total_mem_bytes: int) -> str:
    mem_gib = total_mem_bytes / float(_GIB)
    if mem_gib < 36.0:
        return "compact"
    if mem_gib < 96.0:
        return "pro"
    if mem_gib < 192.0:
        return "max"
    return "ultra"


def plan_host_resources(
    hw: HostHardware,
    *,
    source_bytes: int = 0,
    max_layer_fp32_bytes: int = 0,
    max_object_bytes: int = 0,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
    jobs: int | None = None,
    windowed_override: bool | None = None,
    workload: str = "encode",
) -> HostResourcePlan:
    """Compute hardware-adapted memory budget, windowing, concurrency, prefetch depth, and Metal slots."""
    prof = str(resource_profile or "auto").strip().lower()
    if prof not in RESOURCE_PROFILES:
        raise ValueError(
            f"Unsupported resource_profile {resource_profile!r}; expected one of {RESOURCE_PROFILES}"
        )
    tier = _classify_host_tier(hw.total_mem_bytes)

    if memory_budget_gib is not None:
        if memory_budget_gib <= 0:
            raise ValueError(f"memory_budget_gib must be positive, got {memory_budget_gib}")
        mem_budget = int(memory_budget_gib * _GIB)
        mem_budget = _clamp_int(mem_budget, 1 * _GIB, max(1 * _GIB, int(hw.total_mem_bytes * 0.92)))
    else:
        if prof == "eco":
            frac = 0.40
        elif prof == "max":
            frac = 0.85
        else:
            frac = {"compact": 0.55, "pro": 0.65, "max": 0.72, "ultra": 0.78}[tier]
        mem_budget = max(1 * _GIB, int(hw.total_mem_bytes * frac))

    # Auto-enable windowed mmap when source checkpoint exceeds 45% of memory budget
    if windowed_override is not None:
        windowed = bool(windowed_override)
    else:
        windowed = int(source_bytes) > int(0.45 * mem_budget)

    # Dynamic packer window budget: clamp(0.15 * mem_budget, 1 GiB, 64 GiB)
    packer_window_budget = _clamp_int(int(0.15 * mem_budget), 1 * _GIB, 64 * _GIB)

    # CPU-derived concurrency from true S / P / E topology (leaving 1-2 cores for macOS/UI/foreground)
    total_c = max(1, int(hw.total_cores))
    s_c = max(0, int(hw.s_cores))
    p_c = max(0, int(hw.p_cores))
    e_c = max(0, int(hw.e_cores))
    compute_c = max(1, s_c + p_c if (s_c + p_c) > 0 else total_c)
    reserve = 2 if total_c >= 8 else (1 if total_c >= 4 else 0)
    usable_total = max(1, total_c - reserve)

    if prof == "max":
        cpu_workers = min(32, max(1, total_c - (1 if total_c >= 4 else 0)))
    elif prof == "eco":
        if s_c > 0 and p_c > 0:
            # Keep Super cores completely free for foreground; scale within Performance cluster
            cpu_workers = min(32, max(2, p_c // 2))
        else:
            cpu_workers = max(1, compute_c // 2)
    else:
        # auto / balanced
        if s_c > 0:
            # S+P (and future S+P+E) chips: scale by high-throughput compute_cores minus system reserve
            cpu_workers = min(32, usable_total, max(2 if usable_total >= 2 else 1, compute_c - reserve))
        else:
            # Classic P+E chips (e.g. M4 4P+6E -> 6, M4 Max 12P+4E -> 13)
            cpu_workers = min(32, usable_total, max(1, p_c + min(2, e_c // 3)))

    # macOS pthread QoS hint (never hard-pin cores; let XNU place workers on the right cluster)
    if prof == "max":
        worker_qos = "user_initiated"
    elif prof == "eco":
        worker_qos = "background" if e_c > 0 else "utility"
    else:
        # auto / balanced: Utility on chips with Super cores protects S-cores for UI & ninfer-metal-serve
        worker_qos = "utility" if s_c > 0 else "user_initiated"

    # Memory-derived worker cap
    if workload in ("pack", "transcode"):
        obj_ws = max(int(max_object_bytes), 16 * _MIB)
        mem_workers = max(1, packer_window_budget // obj_ws) if windowed else max(1, mem_budget // (2 * obj_ws))
    else:
        # Encode working set: 1 active FP32 layer + per-worker quantization scratch (~1/6 of layer or 96 MiB)
        layer_ws = max(int(max_layer_fp32_bytes), 64 * _MIB)
        headroom = max(512 * _MIB, mem_budget - layer_ws)
        per_worker_ws = max(96 * _MIB, min(512 * _MIB, layer_ws // 6))
        mem_workers = max(1, headroom // per_worker_ws)

    if jobs is not None and int(jobs) > 0:
        req = int(jobs)
        target_workers = max(1, min(req, max(1, mem_workers))) if windowed and workload != "encode" else max(1, req)
        if workload == "encode":
            target_workers = max(1, min(req, max(2, mem_workers)))
    else:
        target_workers = max(1, min(cpu_workers, mem_workers))
        # Avoid spawning excessive threads for very small checkpoints (< 64 MiB)
        if 0 < int(source_bytes) < 64 * _MIB:
            target_workers = min(target_workers, max(1, min(compute_c, 8)))

    # Prevent outer ThreadPool x Apple Accelerate inner BLAS thread oversubscription
    blas_threading_mode = (
        "single_threaded_workers"
        if (workload == "encode" and target_workers > 1)
        else "multi_threaded"
    )

    # PLE Engram shard quantization concurrency (each shard chunk is ~10 MiB FP32 + optional 800 MiB mmap window)
    if workload == "encode":
        ple_unit = 1 * _GIB if windowed else 128 * _MIB
        ple_mem_cap = max(1, max(packer_window_budget, mem_budget // 4) // ple_unit)
        ple_workers = max(1, min(target_workers, ple_mem_cap))
    else:
        ple_workers = target_workers

    # Layer background prefetch depth for Pass 2 encoding
    if workload != "encode" or prof == "eco":
        prefetch_depth = 0
    else:
        layer_ws = max(int(max_layer_fp32_bytes), 64 * _MIB)
        if tier == "compact":
            # 16-32 GiB M5: strict single-layer streaming
            prefetch_depth = 0
        elif tier == "pro":
            # 48-64 GiB M5 Pro: 1-layer double-buffering when layer fits comfortably
            prefetch_depth = 1 if (2 * layer_ws <= int(0.30 * mem_budget)) else 0
        elif tier == "max":
            # 96-128 GiB M5 Max: 1-2 layers double/triple buffering
            if 3 * layer_ws <= int(0.25 * mem_budget):
                prefetch_depth = 2
            elif 2 * layer_ws <= int(0.35 * mem_budget):
                prefetch_depth = 1
            else:
                prefetch_depth = 0
        else:
            # 256-512 GiB M5 Ultra: deeper prefetch pipeline
            if 4 * layer_ws <= int(0.25 * mem_budget):
                prefetch_depth = 3
            elif 3 * layer_ws <= int(0.32 * mem_budget):
                prefetch_depth = 2
            elif 2 * layer_ws <= int(0.40 * mem_budget):
                prefetch_depth = 1
            else:
                prefetch_depth = 0

    # Concurrent Metal encoder buffer slots (2-4 slots scaled by GPU/RAM tier)
    if not hw.metal_available:
        metal_slots = 0
    else:
        tier_slots = {"compact": 2, "pro": 3, "max": 4, "ultra": 4}[tier]
        if prof == "eco":
            tier_slots = 2
        metal_slots = _clamp_int(min(tier_slots, max(2, target_workers)), 2, 4)

    min_workers = 1 if (tier == "compact" or target_workers <= 2) else 2
    return HostResourcePlan(
        hardware=hw,
        tier=tier,
        resource_profile=prof,
        workload=workload,
        source_bytes=int(source_bytes),
        mem_budget_bytes=int(mem_budget),
        windowed=bool(windowed),
        packer_window_budget_bytes=int(packer_window_budget),
        target_workers=int(target_workers),
        min_workers=int(min_workers),
        prefetch_depth=int(prefetch_depth),
        metal_slots=int(metal_slots),
        ple_workers=int(ple_workers),
        max_layer_fp32_bytes=int(max_layer_fp32_bytes),
        max_object_bytes=int(max_object_bytes),
        worker_qos=worker_qos,
        blas_threading_mode=blas_threading_mode,
    )


class AdaptiveResourceGuard:
    """Real-time hysteresis concurrency token bucket driven by macOS VM pressure, CPU load & thermal state."""

    def __init__(
        self,
        plan: HostResourcePlan,
        *,
        poll_interval_s: float = 0.75,
        cooldown_s: float = 2.0,
        metrics_fn: Callable[[], HostMetrics] | None = None,
        clock_fn: Callable[[], float] | None = None,
        enable_background_poller: bool = True,
    ) -> None:
        self.plan = plan
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._clock = clock_fn or time.monotonic
        self._sampler = HostMetricsSampler(plan.hardware)
        self._metrics_fn = metrics_fn or self._sampler.sample
        self._enable_bg = bool(enable_background_poller)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._state = "normal"  # "normal" | "warn" | "critical"
        self._target_workers = max(1, int(plan.target_workers))
        self._effective_limit = self._target_workers
        self._in_flight = 0
        self._recovery_since: float | None = None
        self._last_ramp_ts: float = self._clock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Telemetry
        self._samples = 0
        self._warn_transitions = 0
        self._critical_transitions = 0
        self._total_pause_s = 0.0
        self._peak_rss = 0
        self._peak_phys = 0
        self._min_avail = plan.hardware.total_mem_bytes
        self._max_comp_ratio = 0.0
        self._eff_min = self._target_workers
        self._eff_max = self._target_workers
        self._eff_sum = 0.0
        self._last_metrics: HostMetrics | None = None

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def effective_workers(self) -> int:
        with self._lock:
            return self._effective_limit

    @property
    def prefetch_paused(self) -> bool:
        with self._lock:
            return self._state != "normal"

    def start(self) -> AdaptiveResourceGuard:
        self.poll_now()
        if self._enable_bg and self._thread is None:
            self._stop_event.clear()
            th = threading.Thread(
                target=self._poll_loop, name="miv-resource-guard", daemon=True
            )
            th.start()
            self._thread = th
        return self

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        th = self._thread
        self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=2.0)

    def __enter__(self) -> AdaptiveResourceGuard:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            try:
                self.poll_now()
            except Exception:
                pass

    def _is_critical(self, m: HostMetrics) -> bool:
        return (
            m.vm_pressure_level >= 4
            or m.available_ratio < 0.06
            or m.compressor_ratio > 0.45
            or m.thermal_state >= 3
        )

    def _can_leave_critical(self, m: HostMetrics) -> bool:
        return (
            m.vm_pressure_level < 4
            and m.available_ratio >= 0.10
            and m.compressor_ratio <= 0.38
            and m.thermal_state < 3
        )

    def _is_warn(self, m: HostMetrics) -> bool:
        return (
            m.vm_pressure_level >= 2
            or m.available_ratio < 0.15
            or m.compressor_ratio > 0.28
            or m.external_cpu_busy_ratio > 0.65
            or (m.load_1m_per_core > 1.35 and m.external_cpu_busy_ratio > 0.25)
            or m.thermal_state >= 2
        )

    def _can_leave_warn(self, m: HostMetrics) -> bool:
        return (
            m.vm_pressure_level <= 1
            and m.available_ratio >= 0.22
            and m.compressor_ratio <= 0.22
            and m.external_cpu_busy_ratio <= 0.45
            and m.load_1m_per_core <= 1.05
            and m.thermal_state <= 1
        )

    def poll_now(self) -> str:
        """Sample host metrics and update state + concurrency token budget with hysteresis."""
        m = self._metrics_fn()
        now = float(m.timestamp_s) if m.timestamp_s > 0 else float(self._clock())
        trigger_gc = False

        with self._cond:
            self._last_metrics = m
            self._samples += 1
            if m.process_rss_bytes > self._peak_rss:
                self._peak_rss = m.process_rss_bytes
            if m.process_phys_footprint_bytes > self._peak_phys:
                self._peak_phys = m.process_phys_footprint_bytes
            if m.available_mem_bytes < self._min_avail:
                self._min_avail = m.available_mem_bytes
            if m.compressor_ratio > self._max_comp_ratio:
                self._max_comp_ratio = m.compressor_ratio

            prev_state = self._state
            warn_cap = max(1, min(self.plan.min_workers, max(1, self._target_workers // 2)))

            if self._is_critical(m):
                if self._state != "critical":
                    self._state = "critical"
                    self._critical_transitions += 1
                    trigger_gc = True
                self._recovery_since = None
                self._effective_limit = 0
            elif self._state == "critical":
                if self._can_leave_critical(m):
                    if self._recovery_since is None:
                        self._recovery_since = now
                    elif (now - self._recovery_since) >= self.cooldown_s:
                        self._state = "warn"
                        self._warn_transitions += 1
                        self._recovery_since = None
                        self._effective_limit = warn_cap
                else:
                    self._recovery_since = None
                    self._effective_limit = 0
            elif self._is_warn(m):
                if self._state != "warn":
                    self._state = "warn"
                    self._warn_transitions += 1
                    trigger_gc = True
                self._recovery_since = None
                # Step down smoothly rather than snapping abruptly when already mid-flight
                if self._effective_limit > warn_cap:
                    self._effective_limit = max(warn_cap, self._effective_limit // 2)
                else:
                    self._effective_limit = warn_cap
            elif self._state == "warn":
                if self._can_leave_warn(m):
                    if self._recovery_since is None:
                        self._recovery_since = now
                    elif (now - self._recovery_since) >= self.cooldown_s:
                        self._state = "normal"
                        self._recovery_since = None
                        self._last_ramp_ts = now
                        self._effective_limit = min(
                            self._target_workers, max(warn_cap + 1, self._effective_limit + 1)
                        )
                else:
                    self._recovery_since = None
                    self._effective_limit = min(self._effective_limit, warn_cap)
            else:
                # Normal state: smoothly ramp effective_limit back up to target_workers
                self._recovery_since = None
                if self._effective_limit < self._target_workers:
                    step = max(1, (self._target_workers - self._effective_limit + 1) // 2)
                    self._effective_limit = min(self._target_workers, self._effective_limit + step)
                    self._last_ramp_ts = now

            if self._effective_limit < self._eff_min:
                self._eff_min = self._effective_limit
            if self._effective_limit > self._eff_max:
                self._eff_max = self._effective_limit
            self._eff_sum += float(self._effective_limit)

            if self._state != prev_state or self._effective_limit > 0:
                self._cond.notify_all()
            cur_state = self._state

        if trigger_gc:
            gc.collect()
        return cur_state

    def acquire(self, *, cancel_check: Callable[[], bool] | None = None) -> None:
        """Block until a concurrency token is available (pauses during Critical pressure)."""
        pause_start: float | None = None
        with self._cond:
            while True:
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("Cancelled while waiting for host resource token")
                if self._effective_limit > 0 and self._in_flight < self._effective_limit:
                    self._in_flight += 1
                    if pause_start is not None:
                        self._total_pause_s += max(0.0, float(self._clock()) - pause_start)
                    return
                if pause_start is None and self._state == "critical":
                    pause_start = float(self._clock())
                self._cond.wait(timeout=self.poll_interval_s)
                if not self._enable_bg and self._effective_limit == 0:
                    # Synchronous/test mode without background thread: poll inline to avoid hang
                    self._cond.release()
                    try:
                        self.poll_now()
                    finally:
                        self._cond.acquire()

    def release(self) -> None:
        with self._cond:
            if self._in_flight > 0:
                self._in_flight -= 1
            self._cond.notify_all()

    class _SlotCtx:
        def __init__(
            self, guard: AdaptiveResourceGuard, cancel_check: Callable[[], bool] | None
        ) -> None:
            self._guard = guard
            self._cancel = cancel_check

        def __enter__(self) -> AdaptiveResourceGuard:
            self._guard.acquire(cancel_check=self._cancel)
            return self._guard

        def __exit__(self, *_exc: object) -> None:
            self._guard.release()

    def slot(self, *, cancel_check: Callable[[], bool] | None = None) -> _SlotCtx:
        return self._SlotCtx(self, cancel_check)

    def telemetry_dict(self) -> dict[str, Any]:
        with self._lock:
            avg_eff = (
                round(self._eff_sum / float(self._samples), 2)
                if self._samples > 0
                else float(self._effective_limit)
            )
            return {
                "samples_collected": int(self._samples),
                "final_state": self._state,
                "warn_transitions": int(self._warn_transitions),
                "critical_transitions": int(self._critical_transitions),
                "total_pause_seconds": round(self._total_pause_s, 3),
                "target_workers": int(self._target_workers),
                "effective_workers_min": int(self._eff_min),
                "effective_workers_max": int(self._eff_max),
                "effective_workers_avg": avg_eff,
                "peak_process_rss_bytes": int(self._peak_rss),
                "peak_process_rss_gib": round(self._peak_rss / float(_GIB), 3),
                "peak_process_phys_footprint_bytes": int(self._peak_phys),
                "peak_process_phys_footprint_gib": round(self._peak_phys / float(_GIB), 3),
                "min_available_mem_bytes": int(self._min_avail),
                "min_available_mem_gib": round(self._min_avail / float(_GIB), 3),
                "max_compressor_ratio": round(self._max_comp_ratio, 4),
            }
