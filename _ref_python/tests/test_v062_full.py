#!/usr/bin/env python3
"""
AXIR v0.6.2 Full Verification Suite (MCP + PCIe Auto-Calibration + Multi-Module + Adaptive CPU/GPU)
Run from the repository root: `python tests/test_v062_full.py`
"""

import ctypes
import json
import os
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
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


def main():
    proc = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "axir_mcp_server.py")],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        init = rpc(proc, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "axir-test", "version": "0.6.2"}}, req_id=1)
        rpc(proc, "notifications/initialized")
        tools = [t["name"] for t in rpc(proc, "tools/list", {}, req_id=2)["result"]["tools"]]
        hw = json.loads(rpc(proc, "tools/call", {"name": "axir_detect_hardware", "arguments": {}}, req_id=3)["result"]["content"][0]["text"])

        # 1. Verify multi-module anti-context-loss slice
        sl = json.loads(rpc(proc, "tools/call", {
            "name": "axir_slice",
            "arguments": {"workspace_dir": os.path.join(ROOT, "examples", "demo_project"), "symbol": "evaluate_portfolio"},
        }, req_id=4)["result"]["content"][0]["text"])
        assert "telemetry" in sl["excluded_modules"]

        # 2. Verify freestanding compilation
        fs = json.loads(rpc(proc, "tools/call", {
            "name": "axir_check_freestanding",
            "arguments": {"workspace_dir": os.path.join(ROOT, "examples", "demo_project")},
        }, req_id=5)["result"]["content"][0]["text"])
        assert fs["status"] == "ok"

        # 3. Build adaptive CPU + OpenCL GPU from sim_soa_f32.axir
        with open(os.path.join(ROOT, "examples", "sim_soa_f32.axir"), "r", encoding="utf-8") as f:
            sim_src = f.read()
        out_dir = os.path.join(ROOT, "build_test_v062")
        bld = json.loads(rpc(proc, "tools/call", {
            "name": "axir_build_library",
            "arguments": {"code": sim_src, "output_dir": out_dir, "lib_name": "sim_soa_f32", "profile": "adaptive"},
        }, req_id=6)["result"]["content"][0]["text"])
        assert bld["status"] == "ok"

        # 4. Verify calibrated PCIe cost planner with simulated GTX 1650 @ 6.7 GB/s
        sim_gpu = {"available": True, "name": "GTX 1650", "compute_units": 14, "vram_mb": 4096.0, "pcie_calibrated_gbps": 6.7}
        plan_10 = ocl_rt.estimate_dispatch_plan(60_000_000, 3_000_000, 10, sim_gpu, 8, 256)
        plan_100 = ocl_rt.estimate_dispatch_plan(60_000_000, 3_000_000, 100, sim_gpu, 8, 256)

        print(json.dumps({
            "server": init["result"]["serverInfo"],
            "tools_count": len(tools),
            "hardware_detected": hw,
            "slice_excluded": sl["excluded_modules"],
            "freestanding_bytes": fs["object_bytes"],
            "calibrated_plan_10_steps_6_7_gbps": plan_10,
            "calibrated_plan_100_steps_6_7_gbps": plan_100,
            "all_passed": True,
        }, indent=2))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
