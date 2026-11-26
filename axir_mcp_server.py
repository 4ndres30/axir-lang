#!/usr/bin/env python3
"""
AXIR v0.6 — Heterogeneous CPU+GPU Local STDIO MCP Server for Google Antigravity
===============================================================================
Zero external dependencies (Python 3 stdlib only).
10 tools:
  1. axir_detect_hardware    — Detects CPU/SIMD/RAM + OpenCL GPU (NVIDIA/AMD/Intel)
  2. axir_get_spec           — Compact v0.6 grammar (@soa, @nostd, CPU+GPU)
  3. axir_project_map        — Generates `.axir.sig` interface maps
  4. axir_slice              — Surgical dependency-graph context slicer
  5. axir_check              — Multi-module static verifier with JSON fix_hints
  6. axir_check_freestanding — Verifies true `-ffreestanding` compilation
  7. axir_build_library      — Compiles adaptive CPU `.dll`/`.so` + OpenCL `.cl` GPU kernel + unified GPU/CPU bridge
  8. axir_emit_opencl        — Emits OpenCL C GPU kernel for inspection
  9. axir_profile            — Benchmarks scripts and reports latency/RAM
 10. axir_emit_c             — Emits lowered C11 + @soa + Multi-Versioning code
"""

from __future__ import annotations
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import axir_core as axir  # noqa: E402
import axir_gpu  # noqa: E402


AXIR_V06_SPEC = """# AXIR v0.6 Pocket Grammar (Heterogeneous GPU OpenCL + Adaptive CPU + @soa)

Module header:
  (mod <name> [@nostd] (use <dep>) (intent "...") (invariant "...") ...)

Memory Layouts:
  (struct <Name> (<field> <i32|i64|f32|f64|bool>)...)      ; AoS
  (struct-soa <Name> (<field> <i32|i64|f32|f64|bool>)...)  ; SoA (optimal for GPU + SIMD!)

Unified CPU + GPU Execution:
  - Any exported `@par` function over `(struct-soa ...)` compiles via `axir_build_library`
    into BOTH:
      1. Universal adaptive CPU binary (`.dll`/`.so` with AVX-512 -> AVX2+FMA -> SSE dispatch)
      2. OpenCL GPU kernel (`.cl`) runnable on NVIDIA, AMD, and Intel GPUs with ZERO CUDA install
  - The generated `*_bridge.py` includes `run_soa_gpu_or_cpu(...)` which automatically runs on GPU
    when available and falls back seamlessly to adaptive CPU SIMD on CPU-only machines!
"""


TOOLS: List[Dict[str, Any]] = [
    {"name": "axir_detect_hardware", "description": "Detects host CPU/SIMD/RAM AND OpenCL GPU (NVIDIA/AMD/Intel) without requiring CUDA Toolkit.", "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "axir_get_spec", "description": "Returns the compact AXIR v0.6 grammar including @soa, @nostd, multi-module, and unified CPU+GPU execution.", "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "axir_project_map", "description": "Generates `.axir.sig` interface maps for a multi-module workspace.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "write_sig_files": {"type": "boolean"}}, "required": ["workspace_dir"], "additionalProperties": False}},
    {"name": "axir_slice", "description": "Surgical dependency-graph context slicer for a single function or struct.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "symbol": {"type": "string"}}, "required": ["workspace_dir", "symbol"], "additionalProperties": False}},
    {"name": "axir_check", "description": "Statically verifies AXIR `code` or `workspace_dir` and returns JSON diagnostics with `fix_hint`.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}}, "additionalProperties": False}},
    {"name": "axir_check_freestanding", "description": "Verifies true `-ffreestanding` bare-metal compilation (zero OS headers).", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}}, "additionalProperties": False}},
    {
        "name": "axir_build_library",
        "description": "Compiles AXIR into BOTH an adaptive CPU `.dll`/`.so` AND an OpenCL `.cl` GPU kernel, plus a unified Python bridge with automatic GPU->CPU fallback.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_dir": {"type": "string"},
                "code": {"type": "string"},
                "output_dir": {"type": "string"},
                "lib_name": {"type": "string"},
                "profile": {"type": "string", "enum": ["auto", "adaptive", "portable-eco", "avx2-balanced", "avx512-max"]},
            },
            "required": ["output_dir"],
            "additionalProperties": False,
        },
    },
    {"name": "axir_emit_opencl", "description": "Emits the lowered OpenCL C GPU kernel (`.cl`) for inspection.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}}, "additionalProperties": False}},
    {"name": "axir_profile", "description": "Runs a benchmark script and measures execution time.", "inputSchema": {"type": "object", "properties": {"script_path": {"type": "string"}, "working_dir": {"type": "string"}}, "required": ["script_path"], "additionalProperties": False}},
    {"name": "axir_emit_c", "description": "Emits the lowered C11 + @soa + Multi-Versioning source code.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}, "adaptive": {"type": "boolean"}}, "additionalProperties": False}},
]


def _load_and_verify(args: Dict[str, Any]):
    pv = axir.ProjectVerifier()
    try:
        if args.get("workspace_dir"):
            pv.load_directory(os.path.abspath(args["workspace_dir"]))
        elif args.get("code"):
            pv.load_source(args["code"])
        else:
            return None, {"status": "error", "error_count": 1, "diagnostics": [{"error_code": "E_NO_INPUT", "message": "Provide workspace_dir or code."}]}
    except SyntaxError as e:
        return None, {"status": "error", "error_count": 1, "diagnostics": [{"error_code": "E_SYNTAX", "message": str(e)}]}
    errs = pv.verify_all()
    if errs:
        return None, {"status": "error", "error_count": len(errs), "diagnostics": [d.to_dict() for d in errs]}
    return pv, None


def handle_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "axir_detect_hardware":
        return {"content": [{"type": "text", "text": json.dumps(axir_gpu.detect_hardware_full(), indent=2)}]}
    if name == "axir_get_spec":
        return {"content": [{"type": "text", "text": AXIR_V06_SPEC}]}
    if name == "axir_profile":
        script = os.path.abspath(args["script_path"])
        cwd = os.path.abspath(args.get("working_dir") or os.path.dirname(script))
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, script], cwd=cwd, capture_output=True, text=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if res.returncode != 0:
            return {"content": [{"type": "text", "text": json.dumps({"status": "error", "stderr": res.stderr}, indent=2)}], "isError": True}
        return {"content": [{"type": "text", "text": json.dumps({"status": "ok", "wall_ms": elapsed_ms, "stdout": res.stdout.strip()}, indent=2)}]}

    pv, err = _load_and_verify(args)
    if err:
        return {"content": [{"type": "text", "text": json.dumps(err, indent=2)}], "isError": True}

    if name == "axir_check":
        return {"content": [{"type": "text", "text": json.dumps({"status": "ok", "modules": pv.topo_order, "all_nostd": all(m.nostd for m in pv.modules.values()), "structs": {k: ("soa" if s.is_soa else "aos") for k, s in pv.all_structs.items()}, "exported_functions": sorted(k for k, f in pv.all_fns.items() if f.exported)}, indent=2)}]}
    if name == "axir_project_map":
        return {"content": [{"type": "text", "text": json.dumps(pv.generate_project_map(write_sig_files=bool(args.get("write_sig_files", False))), indent=2)}]}
    if name == "axir_slice":
        res = pv.slice_symbol(args.get("symbol", ""))
        return {"content": [{"type": "text", "text": json.dumps(res, indent=2)}], "isError": res.get("status") != "ok"}
    if name == "axir_emit_c":
        return {"content": [{"type": "text", "text": axir.AdaptiveCBackend(pv, adaptive_multiversion=bool(args.get("adaptive", False))).emit()}]}
    if name == "axir_emit_opencl":
        cl_src, meta = axir_gpu.OpenCLBackend(pv).emit()
        return {"content": [{"type": "text", "text": json.dumps({"kernels": meta, "opencl_source": cl_src}, indent=2)}]}
    if name == "axir_check_freestanding":
        c_code = axir.AdaptiveCBackend(pv, adaptive_multiversion=False).emit()
        with tempfile.TemporaryDirectory(prefix=".axir_fs_", dir=os.getcwd()) as td:
            c_file, o_file = os.path.join(td, "proj.c"), os.path.join(td, "proj.o")
            with open(c_file, "w", encoding="utf-8") as f:
                f.write(c_code)
            res = subprocess.run(["gcc", "-ffreestanding", "-O3", "-march=native", "-ffast-math", "-c", c_file, "-o", o_file], capture_output=True, text=True)
            if res.returncode != 0:
                return {"content": [{"type": "text", "text": json.dumps({"status": "freestanding_error", "stderr": res.stderr}, indent=2)}], "isError": True}
            return {"content": [{"type": "text", "text": json.dumps({"status": "ok", "mode": "ffreestanding", "object_bytes": os.path.getsize(o_file)}, indent=2)}]}

    if name == "axir_build_library":
        out_dir = os.path.abspath(args["output_dir"])
        os.makedirs(out_dir, exist_ok=True)
        base = args.get("lib_name") or (pv.topo_order[-1] if pv.topo_order else "axir_lib")
        profile = args.get("profile") or "adaptive"
        os_name = platform.system()
        ext = ".dll" if os_name == "Windows" else ".so"
        prefix = "" if os_name == "Windows" else "lib"
        lib_path = os.path.join(out_dir, f"{prefix}{base}{ext}")
        cl_path = os.path.join(out_dir, f"{base}.cl")
        bridge_path = os.path.join(out_dir, f"{base}_bridge.py")

        use_mv = (profile == "adaptive" and platform.machine().lower() in ("x86_64", "amd64"))
        c_code = axir.AdaptiveCBackend(pv, adaptive_multiversion=use_mv).emit()
        flags = axir.gcc_flags_for_profile(profile, os_name)

        with tempfile.TemporaryDirectory(prefix=".axir_lib_", dir=out_dir) as td:
            c_file = os.path.join(td, f"{base}.c")
            with open(c_file, "w", encoding="utf-8") as f:
                f.write(c_code)
            cmd = ["gcc"] + flags + ["-shared", c_file, "-o", lib_path]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                return {"content": [{"type": "text", "text": json.dumps({"status": "backend_error", "cmd": " ".join(cmd), "stderr": res.stderr}, indent=2)}], "isError": True}

        cl_src, cl_meta = axir_gpu.OpenCLBackend(pv).emit()
        with open(cl_path, "w", encoding="utf-8") as f:
            f.write(cl_src)
        with open(bridge_path, "w", encoding="utf-8") as f:
            f.write(axir_gpu.emit_heterogeneous_bridge(pv, cl_filename=os.path.basename(cl_path)))

        payload = {
            "status": "ok", "profile": profile, "runtime_multiversion": use_mv,
            "library_path": lib_path, "library_bytes": os.path.getsize(lib_path),
            "opencl_kernel_path": cl_path, "opencl_kernels": cl_meta,
            "python_bridge_path": bridge_path,
            "gpu_detected": axir_gpu.ocl_rt.detect_opencl_gpu(),
        }
        return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}

    return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}


def send_response(msg: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, req_id, params = req.get("method"), req.get("id"), req.get("params") or {}
        if method == "initialize":
            send_response({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "axir-mcp", "version": "0.6.2"}}})
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            send_response({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            send_response({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            send_response({"jsonrpc": "2.0", "id": req_id, "result": handle_tool_call(params.get("name", ""), params.get("arguments") or {})})
        elif req_id is not None:
            send_response({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})


if __name__ == "__main__":
    main()
