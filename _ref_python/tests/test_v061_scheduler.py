#!/usr/bin/env python3
"""
AXIR v0.6.1 — PCIe-Aware Scheduler & 10 vs 100 Steps VRAM Crossover Benchmark
=============================================================================
1. Validates the PCIe-aware cost model (`estimate_dispatch_plan`) on 10 vs 100 steps
2. Compiles `sim_soa_f32.axir` via AXIR MCP (adaptive CPU + OpenCL GPU)
3. Benchmarks BOTH `steps = 10` (30M updates) AND `steps = 100` (300M updates)
   on 3,000,000 particles (60 MB @soa f32) comparing:
   - Smart Auto Dispatcher (`device="auto"`)
   - Adaptive CPU (AVX-512 / AVX2+FMA / SSE)
   - GPU OpenCL (VRAM compute-only + total with PCIe, when GPU is present)
"""

import ctypes
import json
import os
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import axir_opencl_rt as ocl_rt


def rpc(proc, method: str, params: dict = None, req_id: int = None):
    msg = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        msg["id"] = req_id
    if params is not None:
        msg["params"] = params
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    return None if req_id is None else json.loads(proc.stdout.readline())


def init_soa(br, n: int):
    soa = br.ParticleSoASoA(n)
    idx = np.arange(n, dtype=np.float32)
    soa.x[:] = (idx % 1000) * np.float32(0.01)
    soa.y[:] = (idx % 500) * np.float32(0.02)
    soa.vx[:] = np.float32(1.5)
    soa.vy[:] = np.float32(-0.5)
    soa.mass[:] = np.float32(1.0) + (idx % 5) * np.float32(0.25)
    return soa


def main():
    proc = subprocess.Popen(
        [sys.executable, "axir_mcp_server.py"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        rpc(proc, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "axir-v061", "version": "1.0"}}, req_id=1)
        rpc(proc, "notifications/initialized")
        hw = json.loads(rpc(proc, "tools/call", {"name": "axir_detect_hardware", "arguments": {}}, req_id=2)["result"]["content"][0]["text"])

        with open("sim_soa_f32.axir", "r", encoding="utf-8") as f:
            src = f.read()
        bld = json.loads(rpc(proc, "tools/call", {
            "name": "axir_build_library",
            "arguments": {"code": src, "output_dir": "./build_v061", "lib_name": "sim_soa_f32", "profile": "adaptive"},
        }, req_id=3)["result"]["content"][0]["text"])

        sys.path.insert(0, os.path.abspath("./build_v061"))
        import sim_soa_f32_bridge as br  # type: ignore
        lib = br.load_library(bld["library_path"])

        N, DT = 3_000_000, 0.01
        total_bytes = N * 5 * 4  # 60 MB
        gpu_info = hw["opencl_gpu"]
        cpu_cores = hw["logical_cores"]
        simd_bits = int(lib.axir_active_simd_bits())

        # Also show simulated GTX 1650 decision if running on CPU-only host
        ref_gpu = gpu_info if gpu_info.get("available") else {
            "available": True, "name": "NVIDIA GeForce GTX 1650 (reference)", "compute_units": 14, "vram_mb": 4096.0
        }
        ref_cores = cpu_cores if gpu_info.get("available") else 8
        ref_simd = simd_bits if gpu_info.get("available") else 256

        scenarios = {}
        for steps in (10, 100):
            plan_live = ocl_rt.estimate_dispatch_plan(total_bytes, N, steps, gpu_info, cpu_cores, simd_bits)
            plan_gtx1650 = ocl_rt.estimate_dispatch_plan(total_bytes, N, steps, ref_gpu, ref_cores, ref_simd)

            # CPU Adaptive measurement
            soa_cpu = init_soa(br, N)
            if steps == 10:
                _ = lib.step_soa(*soa_cpu.ptrs(), N, 2, np.float32(DT))  # warmup
                soa_cpu = init_soa(br, N)
            t0 = time.perf_counter()
            _ = lib.step_soa(*soa_cpu.ptrs(), N, steps, np.float32(DT))
            cpu_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            entry = {
                "updates_M": round((N * steps) / 1e6, 1),
                "scheduler_plan_this_host": plan_live,
                "scheduler_plan_gtx1650_ref": plan_gtx1650,
                "measured_cpu_ms": cpu_ms,
                "measured_cpu_M_updates_s": round((N * steps) / (cpu_ms * 1000.0), 1),
            }

            if gpu_info.get("available"):
                soa_gpu = init_soa(br, N)
                gres = br.run_soa_gpu_or_cpu(
                    bld["opencl_kernel_path"], "step_soa_gpu", soa_gpu,
                    [ctypes.c_int64(N), ctypes.c_float(DT)], n=N, steps=steps, device="gpu",
                )
                entry["measured_gpu_compute_ms"] = gres["gpu_compute_ms"]
                entry["measured_gpu_total_ms"] = gres["gpu_total_ms"]
                entry["measured_pcie_ms"] = gres["pcie_overhead_ms"]
                entry["gpu_vs_cpu_total_speedup"] = round(cpu_ms / gres["gpu_total_ms"], 2)
                entry["gpu_compute_M_updates_s"] = round((N * steps) / (gres["gpu_compute_ms"] * 1000.0), 1)
                entry["scheduler_picked_winner"] = (
                    (plan_live["chosen_device"] == "cpu" and cpu_ms <= gres["gpu_total_ms"])
                    or (plan_live["chosen_device"] == "gpu" and gres["gpu_total_ms"] < cpu_ms)
                )

            scenarios[f"{steps}_steps"] = entry

        print(json.dumps({"hardware": hw, "scenarios": scenarios}, indent=2))
        # Verify scheduler picks CPU for 10 steps and GPU for 100 steps on GTX 1650 reference!
        assert scenarios["10_steps"]["scheduler_plan_gtx1650_ref"]["chosen_device"] == "cpu"
        assert scenarios["100_steps"]["scheduler_plan_gtx1650_ref"]["chosen_device"] == "gpu"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
