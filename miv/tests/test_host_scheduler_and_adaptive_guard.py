#!/usr/bin/env python3
"""Unit & integration tests for hardware-adaptive scheduling, real-time load throttling,
streaming object SHA-256, multi-slot Metal Gaussian fitting, and 3D-skip sensitivity parity."""

from __future__ import annotations

import concurrent.futures
import json
import os
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "packer", REPO_ROOT / "encoder"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_artifact as ma  # noqa: E402
import m5_host_scheduler as hs  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20


def _hw(
    mem_gib: int,
    p_cores: int,
    e_cores: int,
    brand: str,
    *,
    s_cores: int = 0,
    metal: bool = True,
) -> hs.HostHardware:
    levels: list[tuple[str, int]] = []
    if s_cores > 0:
        levels.append(("Super", s_cores))
    if p_cores > 0:
        levels.append(("Performance", p_cores))
    if e_cores > 0:
        levels.append(("Efficiency", e_cores))
    return hs.HostHardware(
        total_mem_bytes=mem_gib * GIB,
        s_cores=s_cores,
        p_cores=p_cores,
        e_cores=e_cores,
        total_cores=s_cores + p_cores + e_cores,
        perf_levels=tuple(levels),
        cpu_brand=brand,
        metal_available=metal,
        metal_device_name=brand if metal else "",
        metal_recommended_working_set_bytes=int(mem_gib * 0.75 * GIB) if metal else 0,
        page_size=16384,
    )


def test_sysctl_perflevel_topology_qos_and_blas_threading() -> None:
    """Verify exact S/P/E sysctl probing across 4 chip topologies, QoS mapping, and thread-local BLAS control."""

    def _probe_mock(
        mem_gib: int,
        brand: str,
        levels: list[tuple[str, int]],
    ) -> hs.HostHardware:
        total = sum(c for _, c in levels)
        ints: dict[str, int] = {
            "hw.memsize": mem_gib * GIB,
            "hw.physicalcpu": total,
            "hw.nperflevels": len(levels),
        }
        strs: dict[str, str] = {"machdep.cpu.brand_string": brand}
        for idx, (lname, cnt) in enumerate(levels):
            ints[f"hw.perflevel{idx}.physicalcpu"] = cnt
            strs[f"hw.perflevel{idx}.name"] = lname
        return hs.probe_host_hardware(
            bridge_probe_fn=lambda _d: (True, brand, int(mem_gib * 0.8 * GIB)),
            sysctl_int_fn=lambda k: ints.get(k),
            sysctl_str_fn=lambda k: strs.get(k, ""),
        )

    # 1. M5 Ultra (hw.nperflevels=2: 12 Super + 24 Performance, 256 GiB)
    hw_ultra = _probe_mock(256, "Apple M5 Ultra", [("Super", 12), ("Performance", 24)])
    assert (hw_ultra.s_cores, hw_ultra.p_cores, hw_ultra.e_cores) == (12, 24, 0)
    assert hw_ultra.compute_cores == 36
    assert hw_ultra.total_cores == 36
    assert hw_ultra.perf_levels == (("Super", 12), ("Performance", 24))
    p_u_auto = hs.plan_host_resources(
        hw_ultra, source_bytes=67 * GIB, max_layer_fp32_bytes=3 * GIB, resource_profile="auto", workload="encode"
    )
    p_u_max = hs.plan_host_resources(
        hw_ultra, source_bytes=67 * GIB, max_layer_fp32_bytes=3 * GIB, resource_profile="max", workload="encode"
    )
    p_u_eco = hs.plan_host_resources(
        hw_ultra, source_bytes=67 * GIB, max_layer_fp32_bytes=3 * GIB, resource_profile="eco", workload="encode"
    )
    assert p_u_auto.worker_qos == "utility"
    assert p_u_max.worker_qos == "user_initiated"
    assert p_u_eco.worker_qos == "utility"
    assert 28 <= p_u_auto.target_workers <= 32
    assert p_u_max.target_workers == 32
    assert p_u_eco.target_workers == 12  # max(2, 24 // 2), leaving all 12 S-cores untouched
    assert p_u_auto.blas_threading_mode == "single_threaded_workers"

    # 2. M5 Pro (hw.nperflevels=2: 5 Super + 10 Performance, 48 GiB)
    hw_pro = _probe_mock(48, "Apple M5 Pro", [("Super", 5), ("Performance", 10)])
    assert (hw_pro.s_cores, hw_pro.p_cores, hw_pro.e_cores, hw_pro.compute_cores) == (5, 10, 0, 15)
    p_pro = hs.plan_host_resources(
        hw_pro, source_bytes=16 * GIB, max_layer_fp32_bytes=1 * GIB, resource_profile="auto", workload="encode"
    )
    assert p_pro.target_workers == 13
    assert p_pro.worker_qos == "utility"

    # 3. Future 3-level chip (hw.nperflevels=3: 6 Super + 8 Performance + 4 Efficiency, 64 GiB)
    hw_3lvl = _probe_mock(
        64, "Apple M6 Max", [("Super", 6), ("Performance", 8), ("Efficiency", 4)]
    )
    assert (hw_3lvl.s_cores, hw_3lvl.p_cores, hw_3lvl.e_cores) == (6, 8, 4)
    assert hw_3lvl.compute_cores == 14
    assert hw_3lvl.total_cores == 18
    assert len(hw_3lvl.perf_levels) == 3
    p_3_auto = hs.plan_host_resources(
        hw_3lvl, source_bytes=20 * GIB, max_layer_fp32_bytes=1 * GIB, resource_profile="auto", workload="encode"
    )
    p_3_eco = hs.plan_host_resources(
        hw_3lvl, source_bytes=20 * GIB, max_layer_fp32_bytes=1 * GIB, resource_profile="eco", workload="encode"
    )
    assert p_3_auto.target_workers == 12
    assert p_3_auto.worker_qos == "utility"
    assert p_3_eco.worker_qos == "background"  # has E-cores -> background QoS
    assert p_3_eco.target_workers == 4  # max(2, 8 // 2)

    # 4. M4 (hw.nperflevels=2: 4 Performance + 6 Efficiency, 24 GiB)
    hw_m4 = _probe_mock(24, "Apple M4", [("Performance", 4), ("Efficiency", 6)])
    assert (hw_m4.s_cores, hw_m4.p_cores, hw_m4.e_cores, hw_m4.compute_cores) == (0, 4, 6, 4)
    p_m4_auto = hs.plan_host_resources(
        hw_m4, source_bytes=8 * GIB, max_layer_fp32_bytes=512 * MIB, resource_profile="auto", workload="encode"
    )
    p_m4_eco = hs.plan_host_resources(
        hw_m4, source_bytes=8 * GIB, max_layer_fp32_bytes=512 * MIB, resource_profile="eco", workload="encode"
    )
    assert p_m4_auto.target_workers == 6  # 4 + min(2, 6 // 3)
    assert p_m4_auto.worker_qos == "user_initiated"
    assert p_m4_eco.worker_qos == "background"
    assert p_m4_eco.target_workers == 2
    d_hw = hw_ultra.to_dict()
    for key in ("s_cores", "p_cores", "e_cores", "compute_cores", "total_cores", "perf_levels"):
        assert key in d_hw

    # 5. Thread-local Accelerate BLAS threading & pthread QoS isolation across main vs worker threads
    if sys.platform == "darwin":
        with hs.blas_threading_scope("multi_threaded"):
            main_mode_before = hs.get_current_thread_blas_threading()
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=2,
                initializer=hs.make_worker_initializer(
                    "utility", blas_threading="single_threaded"
                ),
            ) as pool:
                worker_modes = list(
                    pool.map(lambda _: hs.get_current_thread_blas_threading(), range(2))
                )
            main_mode_after = hs.get_current_thread_blas_threading()
            if main_mode_before is not None:
                assert main_mode_before == "multi_threaded"
                assert main_mode_after == "multi_threaded"
                assert worker_modes == ["single_threaded", "single_threaded"]


def test_hardware_tiering_matrix_and_overrides() -> None:
    hosts = {
        "m5_16g": _hw(16, 4, 6, "Apple M5"),
        "m5_pro_48g": _hw(48, 10, 0, "Apple M5 Pro", s_cores=5),
        "m5_max_128g": _hw(128, 12, 0, "Apple M5 Max", s_cores=6),
        "m5_ultra_256g": _hw(256, 24, 0, "Apple M5 Ultra", s_cores=12),
        "m5_ultra_512g": _hw(512, 24, 0, "Apple M5 Ultra", s_cores=12),
        "cpu_only_32g": _hw(32, 8, 0, "Generic CPU", metal=False),
    }

    # 1. Verify windowing threshold (source_bytes > 0.45 * mem_budget) across 4 / 56 / 360 GiB models
    for name, hw in hosts.items():
        for model_gib in (4, 56, 360):
            layer_fp32 = int(min(model_gib, 80) * 0.05 * GIB)
            plan = hs.plan_host_resources(
                hw,
                source_bytes=model_gib * GIB,
                max_layer_fp32_bytes=layer_fp32,
                max_object_bytes=256 * MIB,
                workload="encode",
            )
            expected_windowed = (model_gib * GIB) > int(0.45 * plan.mem_budget_bytes)
            assert plan.windowed is expected_windowed, f"{name}@{model_gib}G windowed mismatch"
            expected_pwb = max(1 * GIB, min(64 * GIB, int(0.15 * plan.mem_budget_bytes)))
            assert plan.packer_window_budget_bytes == expected_pwb

    # 2. Compact 16G M5: strict single-layer streaming (prefetch=0), 2 Metal slots, windowed for 56G
    p16 = hs.plan_host_resources(
        hosts["m5_16g"], source_bytes=56 * GIB, max_layer_fp32_bytes=1 * GIB, workload="encode"
    )
    assert p16.tier == "compact"
    assert p16.windowed is True
    assert p16.prefetch_depth == 0
    assert p16.metal_slots == 2
    assert 1 <= p16.target_workers <= 8

    # 3. 48G M5 Pro: double-buffered prefetch when layer fits comfortably, 3 Metal slots
    p48 = hs.plan_host_resources(
        hosts["m5_pro_48g"], source_bytes=24 * GIB, max_layer_fp32_bytes=1 * GIB, workload="encode"
    )
    assert p48.tier == "pro"
    assert p48.prefetch_depth == 1
    assert p48.metal_slots == 3
    assert p48.target_workers >= 10

    # 4. 128G M5 Max: 1-2 layer prefetch, 4 Metal slots, >8 workers (old cap removed)
    p128 = hs.plan_host_resources(
        hosts["m5_max_128g"], source_bytes=56 * GIB, max_layer_fp32_bytes=2 * GIB, workload="encode"
    )
    assert p128.tier == "max"
    assert p128.prefetch_depth == 2
    assert p128.metal_slots == 4
    assert p128.target_workers >= 12

    # 5. 256G M5 Ultra (12 Super + 24 Perf = 36 cores): unwindowed for 56G, windowed for 360G, >=20 workers
    p256_56 = hs.plan_host_resources(
        hosts["m5_ultra_256g"], source_bytes=56 * GIB, max_layer_fp32_bytes=3 * GIB, workload="encode"
    )
    p256_360 = hs.plan_host_resources(
        hosts["m5_ultra_256g"], source_bytes=360 * GIB, max_layer_fp32_bytes=6 * GIB, workload="encode"
    )
    assert p256_56.tier == "ultra"
    assert p256_56.windowed is False
    assert p256_360.windowed is True
    assert p256_56.target_workers >= 20
    assert p256_56.prefetch_depth >= 2
    assert p256_56.metal_slots == 4

    # 6. 512G M5 Ultra: high window budget (<=64 GiB clamp) & deep prefetch
    p512 = hs.plan_host_resources(
        hosts["m5_ultra_512g"], source_bytes=360 * GIB, max_layer_fp32_bytes=8 * GIB, workload="encode"
    )
    assert p512.tier == "ultra"
    assert p512.windowed is True
    assert p512.packer_window_budget_bytes == min(64 * GIB, int(0.15 * p512.mem_budget_bytes))
    assert p512.prefetch_depth >= 2
    assert p512.target_workers >= 20

    # 7. CPU-only safe degradation
    p_cpu = hs.plan_host_resources(hosts["cpu_only_32g"], source_bytes=4 * GIB, workload="encode")
    assert p_cpu.metal_slots == 0
    assert p_cpu.target_workers >= 1

    # 8. Profile & explicit overrides (`eco`, `max`, `--memory-budget-gib`, `--jobs`, `windowed_override`)
    p_eco = hs.plan_host_resources(
        hosts["m5_ultra_256g"],
        source_bytes=56 * GIB,
        max_layer_fp32_bytes=3 * GIB,
        resource_profile="eco",
        workload="encode",
    )
    p_max = hs.plan_host_resources(
        hosts["m5_ultra_256g"],
        source_bytes=56 * GIB,
        max_layer_fp32_bytes=3 * GIB,
        resource_profile="max",
        workload="encode",
    )
    assert p_eco.prefetch_depth == 0
    assert p_eco.target_workers < p256_56.target_workers <= p_max.target_workers
    p_override = hs.plan_host_resources(
        hosts["m5_ultra_256g"],
        source_bytes=40 * GIB,
        memory_budget_gib=32.0,
        jobs=5,
        workload="pack",
    )
    assert p_override.mem_budget_bytes == 32 * GIB
    assert p_override.windowed is True
    assert p_override.target_workers == 5


def test_adaptive_resource_guard_hysteresis_and_non_deadlock() -> None:
    hw = _hw(64, 10, 4, "Apple M5 Pro")
    plan = hs.plan_host_resources(hw, source_bytes=16 * GIB, max_layer_fp32_bytes=1 * GIB, workload="encode")
    assert plan.target_workers >= 8

    clock = [100.0]

    def _mk_metrics(
        *,
        pressure: int = 1,
        avail_frac: float = 0.50,
        comp_frac: float = 0.05,
        ext_cpu: float = 0.10,
        load_pc: float = 0.40,
        thermal: int = 0,
    ) -> hs.HostMetrics:
        return hs.HostMetrics(
            timestamp_s=clock[0],
            vm_pressure_level=pressure,
            available_mem_bytes=int(hw.total_mem_bytes * avail_frac),
            total_mem_bytes=hw.total_mem_bytes,
            compressor_bytes=int(hw.total_mem_bytes * comp_frac),
            cpu_busy_ratio=min(1.0, ext_cpu + 0.2),
            external_cpu_busy_ratio=ext_cpu,
            load_1m_per_core=load_pc,
            thermal_state=thermal,
            process_rss_bytes=2 * GIB,
            process_phys_footprint_bytes=1 * GIB,
        )

    cur_m = [_mk_metrics()]
    guard = hs.AdaptiveResourceGuard(
        plan,
        poll_interval_s=0.05,
        cooldown_s=2.0,
        metrics_fn=lambda: cur_m[0],
        clock_fn=lambda: clock[0],
        enable_background_poller=False,
    )

    # Normal state
    assert guard.poll_now() == "normal"
    assert guard.effective_workers == plan.target_workers
    assert guard.prefetch_paused is False

    # External high CPU load -> Warn (smooth step down + prefetch paused)
    clock[0] += 1.0
    cur_m[0] = _mk_metrics(ext_cpu=0.80)
    assert guard.poll_now() == "warn"
    assert guard.prefetch_paused is True
    assert 1 <= guard.effective_workers < plan.target_workers

    # Escalate to Critical (VM pressure = 4) -> effective_workers == 0
    clock[0] += 1.0
    cur_m[0] = _mk_metrics(pressure=4, avail_frac=0.04)
    assert guard.poll_now() == "critical"
    assert guard.effective_workers == 0
    assert guard.prefetch_paused is True

    # Brief recovery shorter than cooldown_s (1.0s < 2.0s) must stay Critical (hysteresis anti-oscillation)
    clock[0] += 0.5
    cur_m[0] = _mk_metrics(pressure=1, avail_frac=0.45, ext_cpu=0.05)
    assert guard.poll_now() == "critical"
    clock[0] += 1.0
    cur_m[0] = _mk_metrics(pressure=1, avail_frac=0.45, ext_cpu=0.05)
    assert guard.poll_now() == "critical"

    # Spawn a worker blocked on acquire() during Critical, then recover after cooldown -> must unblock cleanly
    acquired_event = threading.Event()
    worker_errors: list[BaseException] = []

    def _blocked_worker() -> None:
        try:
            with guard.slot():
                acquired_event.set()
        except BaseException as exc:
            worker_errors.append(exc)

    # Temporarily enable manual wakeup (bg=True style wait while test thread calls poll_now)
    guard._enable_bg = True
    th = threading.Thread(target=_blocked_worker, daemon=True)
    th.start()
    time.sleep(0.08)
    assert not acquired_event.is_set(), "Worker must remain paused while guard is Critical"

    # Cross cooldown_s -> Critical -> Warn (effective_workers > 0 -> worker unblocks!)
    clock[0] += 1.2
    cur_m[0] = _mk_metrics(pressure=1, avail_frac=0.45, ext_cpu=0.05)
    assert guard.poll_now() == "warn"
    assert acquired_event.wait(timeout=2.0), "Worker failed to unblock after Critical -> Warn recovery"
    th.join(timeout=2.0)
    assert not worker_errors

    # Warn -> Normal requires cooldown_s as well
    clock[0] += 0.5
    cur_m[0] = _mk_metrics(pressure=1, avail_frac=0.45, ext_cpu=0.05)
    assert guard.poll_now() == "warn"
    clock[0] += 2.1
    cur_m[0] = _mk_metrics(pressure=1, avail_frac=0.45, ext_cpu=0.05)
    assert guard.poll_now() == "normal"
    assert guard.prefetch_paused is False

    # Ramp back up to full target_workers over subsequent normal polls
    for _ in range(8):
        clock[0] += 0.5
        cur_m[0] = _mk_metrics()
        guard.poll_now()
    assert guard.effective_workers == plan.target_workers

    # Cancellation during Critical must exit immediately without deadlock
    clock[0] += 1.0
    cur_m[0] = _mk_metrics(thermal=3)
    assert guard.poll_now() == "critical"
    cancelled = False
    try:
        guard.acquire(cancel_check=lambda: True)
    except InterruptedError:
        cancelled = True
    assert cancelled, "acquire() must raise InterruptedError immediately when cancel_check triggers"

    tel = guard.telemetry_dict()
    assert tel["warn_transitions"] >= 2
    assert tel["critical_transitions"] >= 2
    assert tel["samples_collected"] >= 10
    assert tel["effective_workers_min"] == 0
    assert tel["effective_workers_max"] == plan.target_workers


def test_object_stream_writer_bit_exact_sha256_parity() -> None:
    rng = np.random.default_rng(20261201)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "payload.bin"
        fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            # Test 4 distinct write patterns with non-256-aligned plane sizes (padded alignment gaps!):
            # 1) Single exact plane (0 B readback)
            # 2) Sequential multi-plane with gaps (0 B readback)
            # 3) Interleaved multi-plane within buffer cap (0 B readback)
            # 4) Interleaved multi-plane with forced overflow cap (small readback, bit-exact hash)
            cases = [
                ("single_exact", [("data", 333)], "seq", 16 * MIB),
                ("seq_multi_padded", [("p0", 300), ("p1", 17), ("p2", 513)], "seq", 16 * MIB),
                ("interleaved_in_cap", [("base", 4099), ("scale", 777), ("bias", 777)], "interleaved", 16 * MIB),
                ("interleaved_overflow", [("base", 4099), ("scale", 777), ("bias", 777)], "interleaved", 128),
                ("reverse_order", [("p0", 515), ("p1", 260)], "reverse", 16 * MIB),
            ]
            cursor = 0
            for label, specs, mode, cap in cases:
                cursor = ma.align_up(cursor, ma.OBJECT_ALIGNMENT)
                obj_begin = cursor
                plane_layouts: list[tuple[str, int, int, int]] = []
                payloads: dict[str, bytes] = {}
                for kind, nb in specs:
                    cursor = ma.align_up(cursor, ma.PLANE_ALIGNMENT)
                    plane_layouts.append((kind, cursor, nb, ma.PLANE_ALIGNMENT))
                    payloads[kind] = rng.integers(0, 256, size=nb, dtype=np.uint8).tobytes()
                    cursor += nb
                # Also add a trailing padding gap on one case to test tail-zero hashing
                if label == "seq_multi_padded":
                    cursor += 37
                obj_bytes = cursor - obj_begin
                os.ftruncate(fd, cursor)

                sw = ma._ObjectStreamWriter(fd, obj_begin, obj_bytes, plane_layouts, max_buffer_bytes=cap)
                if mode == "seq":
                    for kind, _ in specs:
                        raw = payloads[kind]
                        sw[kind].write(raw[: len(raw) // 2])
                        sw[kind].write(raw[len(raw) // 2 :])
                elif mode == "interleaved":
                    steps = 5
                    for s in range(steps):
                        for kind, _ in specs:
                            raw = payloads[kind]
                            a = (len(raw) * s) // steps
                            b = (len(raw) * (s + 1)) // steps
                            if b > a:
                                sw[kind].write(raw[a:b])
                elif mode == "reverse":
                    for kind, _ in reversed(specs):
                        sw[kind].write(payloads[kind])

                plane_recs, stream_sha = sw.finish(label)
                ref_sha = ma._sha256_fd_range(fd, obj_begin, obj_bytes)
                assert stream_sha == ref_sha, f"{label}: stream SHA != fd read-back SHA"
                assert [r["kind"] for r in plane_recs] == [k for k, _ in specs]
                if mode != "interleaved" or cap >= 4096:
                    assert sw.readback_bytes == 0, f"{label}: unexpected readback {sw.readback_bytes}"
                else:
                    assert sw.readback_bytes > 0, f"{label}: expected overflow fallback readback"
        finally:
            os.close(fd)


def test_metal_multi_slot_concurrent_parity() -> None:
    import m5_mivfp4_metal as mm

    enc_dir = mm.discover_metal_encoder_dir(None)
    if enc_dir is None:
        return  # Skip gracefully on CPU-only environments without compiled Metal bundle

    info = mm.probe_metal_device_info(enc_dir)
    assert info is not None and info["available"] is True
    assert len(info["device_name"]) > 0
    assert info["recommended_max_working_set_bytes"] > 0

    rng = np.random.default_rng(77)
    mats = [rng.standard_normal((256, 256), dtype=np.float32) for _ in range(12)]
    refs = [ma.quantize_mivfp4_f32(w, codebook="gauss") for w in mats]

    enc = mm.MetalGaussEncoder(enc_dir, slots=3)
    try:
        assert enc.slot_count >= 2
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            got = list(pool.map(enc.quantize, mats))
        assert enc.reference_fallbacks == 0
        for idx, ((c_m, m_m, e_m, s_m), (c_r, m_r, e_r, s_r)) in enumerate(zip(got, refs)):
            assert np.array_equal(c_m, c_r), f"Matrix {idx} codes mismatch"
            assert np.array_equal(m_m, m_r), f"Matrix {idx} ms mismatch"
            assert abs(e_m - e_r) / max(e_r, 1e-6) < 1e-4
            assert abs(s_m - s_r) / max(s_r, 1e-6) < 1e-4
    finally:
        enc.close()


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    off = 0
    for name, (dt, arr) in sorted(tensors.items()):
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hdr_b = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hdr_b += b" " * (-len(hdr_b) % 8)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_b)))
        fh.write(hdr_b)
        for b in blobs:
            fh.write(b)


def _make_mini_moe_bf16_checkpoint(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    h = 64
    head_dim = 32
    q_heads = 2
    kv_heads = 2
    vocab = 128
    inter = 64
    num_experts = 4
    num_layers = 2
    cfg = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": h,
            "vocab_size": vocab,
            "num_hidden_layers": num_layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": inter,
            "moe_intermediate_size": inter,
            "shared_expert_intermediate_size": inter,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "tie_word_embeddings": False,
            "rms_norm_eps": 1e-6,
            "layer_types": ["full_attention"] * num_layers,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _bf16(shape: tuple[int, ...], scale: float = 0.05) -> tuple[str, np.ndarray]:
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        return ("BF16", ma._float32_to_bf16_u16(arr))

    def _ones(n: int) -> tuple[str, np.ndarray]:
        return ("BF16", ma._float32_to_bf16_u16(np.ones((n,), dtype=np.float32)))

    tensors: dict[str, tuple[str, np.ndarray]] = {
        "model.embed_tokens.weight": _bf16((vocab, h)),
        "model.norm.weight": _ones(h),
        "lm_head.weight": _bf16((vocab, h)),
    }
    for l_idx in range(num_layers):
        lp = f"model.layers.{l_idx}."
        tensors[lp + "input_layernorm.weight"] = _ones(h)
        tensors[lp + "post_attention_layernorm.weight"] = _ones(h)
        tensors[lp + "self_attn.q_proj.weight"] = _bf16((q_heads * head_dim, h))
        tensors[lp + "self_attn.k_proj.weight"] = _bf16((kv_heads * head_dim, h))
        tensors[lp + "self_attn.v_proj.weight"] = _bf16((kv_heads * head_dim, h))
        tensors[lp + "self_attn.o_proj.weight"] = _bf16((h, q_heads * head_dim))
        tensors[lp + "mlp.gate.weight"] = _bf16((num_experts, h))
        tensors[lp + "mlp.shared_expert_gate.weight"] = _bf16((1, h))
        tensors[lp + "mlp.shared_expert.gate_proj.weight"] = _bf16((inter, h))
        tensors[lp + "mlp.shared_expert.up_proj.weight"] = _bf16((inter, h))
        tensors[lp + "mlp.shared_expert.down_proj.weight"] = _bf16((h, inter))
        tensors[lp + "mlp.switch_mlp.gate_proj.weight"] = _bf16((num_experts, inter, h))
        tensors[lp + "mlp.switch_mlp.up_proj.weight"] = _bf16((num_experts, inter, h))
        tensors[lp + "mlp.switch_mlp.down_proj.weight"] = _bf16((num_experts, h, inter))
    _write_safetensors(model_dir / "model.safetensors", tensors)


def _make_mini_oq_affine_checkpoint(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5678)
    h = 128
    head_dim = 64
    q_heads = 2
    kv_heads = 2
    vocab = 128
    inter = 128
    cfg = {
        "model_type": "qwen3",
        "hidden_size": h,
        "vocab_size": vocab,
        "num_hidden_layers": 1,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": inter,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "quantization": {"bits": 4, "group_size": 64},
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _bf16(shape: tuple[int, ...], scale: float = 0.05) -> tuple[str, np.ndarray]:
        return ("BF16", ma._float32_to_bf16_u16((rng.standard_normal(shape) * scale).astype(np.float32)))

    def _ones(n: int) -> tuple[str, np.ndarray]:
        return ("BF16", ma._float32_to_bf16_u16(np.ones((n,), dtype=np.float32)))

    tensors: dict[str, tuple[str, np.ndarray]] = {
        "model.embed_tokens.weight": _bf16((vocab, h)),
        "model.norm.weight": _ones(h),
        "lm_head.weight": _bf16((vocab, h)),
        "model.layers.0.input_layernorm.weight": _ones(h),
        "model.layers.0.post_attention_layernorm.weight": _ones(h),
    }

    def _add_q4(mod: str, rows: int, cols: int) -> None:
        w = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
        codes, sc, bi, _, _ = ma.quantize_oq_affine_f32(w, 4, 64)
        packed = (codes[:, 0::2] | (codes[:, 1::2] << np.uint8(4))).view(np.uint32).reshape(rows, cols // 8)
        tensors[mod + ".weight"] = ("U32", np.ascontiguousarray(packed))
        tensors[mod + ".scales"] = ("BF16", np.ascontiguousarray(sc))
        tensors[mod + ".biases"] = ("BF16", np.ascontiguousarray(bi))

    lp = "model.layers.0."
    _add_q4(lp + "self_attn.q_proj", q_heads * head_dim, h)
    _add_q4(lp + "self_attn.k_proj", kv_heads * head_dim, h)
    _add_q4(lp + "self_attn.v_proj", kv_heads * head_dim, h)
    _add_q4(lp + "self_attn.o_proj", h, q_heads * head_dim)
    _add_q4(lp + "mlp.gate_proj", inter, h)
    _add_q4(lp + "mlp.up_proj", inter, h)
    _add_q4(lp + "mlp.down_proj", h, inter)
    _write_safetensors(model_dir / "model.safetensors", tensors)


def test_e2e_mini_moe_adaptive_encode_and_pack_determinism() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src_dir = root / "mini_moe_bf16"
        _make_mini_moe_bf16_checkpoint(src_dir)

        # 1. SafeTensorSource adaptive windowing (no hardcoded model_type)
        s_auto = ma.SafeTensorSource(src_dir)
        try:
            assert s_auto.windowed is False
            assert s_auto.total_source_bytes > 0
        finally:
            s_auto.close()
        s_forced = ma.SafeTensorSource(src_dir, windowed=True)
        try:
            assert s_forced.windowed is True
        finally:
            s_forced.close()

        # 2. inspect_source_checkpoint & --dry-run emit hardware_profile
        insp = ma.inspect_source_checkpoint(src_dir, resource_profile="balanced")
        assert "hardware_profile" in insp
        assert insp["hardware_profile"]["resource_profile"] == "balanced"

        dry = mq.plan_mivfp4_encode(src_dir, tier="mivfp4e", resource_profile="max")
        assert dry["valid"] is True
        assert "hardware_profile" in dry
        assert dry["hardware_profile"]["resource_profile"] == "max"

        # 3. Full MIVFP4e encode: eco (jobs=1, prefetch=0) vs max (jobs=4, prefetch>=0) must be bit-exact
        out_eco = root / "out_eco.miv"
        out_max = root / "out_max.miv"
        rep_eco = mq.quantize_to_mivfp4(
            src_dir,
            out_eco,
            "test/mini-moe",
            tier="mivfp4e",
            closed_loop=True,
            target_bpw=4.70,
            calibration_samples=2,
            calibration_seq_len=16,
            spinquant_steps=4,
            jobs=1,
            resource_profile="eco",
        )
        rep_max = mq.quantize_to_mivfp4(
            src_dir,
            out_max,
            "test/mini-moe",
            tier="mivfp4e",
            closed_loop=True,
            target_bpw=4.70,
            calibration_samples=2,
            calibration_seq_len=16,
            spinquant_steps=4,
            jobs=4,
            resource_profile="max",
        )
        assert rep_eco["q8_promoted_modules"] == rep_max["q8_promoted_modules"]
        assert rep_eco["aggregate_sqnr_db"] == rep_max["aggregate_sqnr_db"]
        assert rep_eco["artifact_sha256"] == rep_max["artifact_sha256"]
        assert out_eco.read_bytes() == out_max.read_bytes()

        # Verify report has hardware_profile & resource_telemetry, while binary .miv manifest stays clean
        for rep in (rep_eco, rep_max):
            assert "hardware_profile" in rep
            assert "resource_telemetry" in rep
            assert rep["resource_telemetry"]["samples_collected"] >= 1
        summary, manifest = ma.read_artifact(out_max, verify_payload=True)
        assert summary["object_count"] > 0
        assert "hardware_profile" not in manifest
        assert "resource_telemetry" not in manifest

        # 4. Direct packer write_artifact determinism & payload verification on oq_affine Q4 G64
        oq_dir = root / "mini_oq4"
        _make_mini_oq_affine_checkpoint(oq_dir)
        pack_1 = root / "pack_1.miv"
        pack_4 = root / "pack_4.miv"
        src = ma.SafeTensorSource(oq_dir)
        try:
            r1 = ma.write_artifact(
                src,
                pack_1,
                "test/mini-oq4",
                artifact_version=ma.VERSION_V2,
                nax_pretile=True,
                jobs=1,
                resource_profile="eco",
            )
            r4 = ma.write_artifact(
                src,
                pack_4,
                "test/mini-oq4",
                artifact_version=ma.VERSION_V2,
                nax_pretile=True,
                jobs=4,
                resource_profile="max",
            )
        finally:
            src.close()
        assert r1["artifact_sha256"] == r4["artifact_sha256"]
        assert pack_1.read_bytes() == pack_4.read_bytes()
        assert "hardware_profile" in r4 and "resource_telemetry" in r4
        _, p_manifest = ma.read_artifact(pack_4, verify_payload=True)
        assert "hardware_profile" not in p_manifest
        assert "resource_telemetry" not in p_manifest


def _run_all() -> None:
    tests = [
        test_sysctl_perflevel_topology_qos_and_blas_threading,
        test_hardware_tiering_matrix_and_overrides,
        test_adaptive_resource_guard_hysteresis_and_non_deadlock,
        test_object_stream_writer_bit_exact_sha256_parity,
        test_metal_multi_slot_concurrent_parity,
        test_e2e_mini_moe_adaptive_encode_and_pack_determinism,
    ]
    for fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({(time.perf_counter() - t0) * 1000.0:.1f} ms)")
    print(f"ALL {len(tests)} HOST SCHEDULER & ADAPTIVE GUARD TESTS PASSED")


if __name__ == "__main__":
    _run_all()
