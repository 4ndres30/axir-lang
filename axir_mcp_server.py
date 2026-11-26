#!/usr/bin/env python3
"""
AXIR v0.7 — Fault-Tolerant Local STDIO MCP Server for Google Antigravity IDE
============================================================================
Zero external dependencies (Python 3 stdlib only).
P0 Anti-Crash Hardened: wraps all parsing, verification, and compilation in
global exception guards so the MCP process NEVER terminates on malformed input.
Emits `.dll`/`.so` + `.cl` GPU kernel + Python (`*_bridge.py`) + TypeScript
(`*_bridge.ts` koffi) + Rust (`*_ffi.rs` Tauri v2) automatically!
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
import axir_bridges  # noqa: E402


AXIR_V07_SPEC = """# AXIR v0.7 Pocket Grammar (P0 Anti-Crash + u8/UTF-8 + Union/Match + TS/Rust Bridges)

Module header:
  (mod <name> [@nostd] (use <dep>) (intent "...") (invariant "...") ...)

Types:
  Scalars: u8, i32, i64, f32, f64, bool, void
  Buffers: (buf u8) for zero-copy UTF-8 bytes, (buf f32), (buf StructName), etc.
  Structs: (struct Name (f T)...) | (struct-soa Name (f T)...)
  Unions : (union Name (VariantA i64) (VariantB i32)...)

Expressions & Control Flow:
  (field buf idx field_name)       ; 4 items — read struct field
  (set-field buf idx field val)    ; 5 items — write struct field (requires mut)
  (load buf idx)                   ; read scalar/u8 byte at idx
  (union-init Union Variant val)   ; construct tagged union
  (match u (VarA x body...) ...)   ; exhaustive match checked at compile time!
  Logic & math: +, -, *, /, %, max, min, fma, ==, !=, <, <=, >, >=, and, or, not
  Casts: (u8 x), (i32 x), (i64 x), (f32 x), (f64 x)

`axir_build_library` emits:
  1. Adaptive CPU binary (`.dll`/`.so`: AVX-512 -> AVX2+FMA -> SSE)
  2. OpenCL GPU kernel (`.cl` — NVIDIA/AMD/Intel without CUDA Toolkit)
  3. Zero-copy bridges: `*_bridge.py` (Python), `*_bridge.ts` (TypeScript/koffi), `*_ffi.rs` (Rust/Tauri v2)
"""


TOOLS: List[Dict[str, Any]] = [
    {"name": "axir_detect_hardware", "description": "Detects host CPU/SIMD/RAM + OpenCL GPU with live ~5ms PCIe auto-calibration.", "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "axir_get_spec", "description": "Returns the compact AXIR v0.7 grammar including u8/UTF-8, union/match, @soa, @nostd, and TS/Rust bridges.", "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "axir_project_map", "description": "Generates `.axir.sig` interface maps for a multi-module workspace.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "write_sig_files": {"type": "boolean"}}, "required": ["workspace_dir"], "additionalProperties": False}},
    {"name": "axir_slice", "description": "Surgical dependency-graph context slicer for a single function or struct.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "symbol": {"type": "string"}}, "required": ["workspace_dir", "symbol"], "additionalProperties": False}},
    {"name": "axir_check", "description": "Fault-tolerant static verifier for AXIR `code` or `workspace_dir`; always returns JSON diagnostics with `fix_hint`.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}}, "additionalProperties": False}},
    {"name": "axir_check_freestanding", "description": "Verifies true `-ffreestanding` bare-metal compilation (zero OS headers).", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}}, "additionalProperties": False}},
    {
        "name": "axir_build_library",
        "description": "Compiles AXIR into adaptive CPU `.dll`/`.so`, OpenCL `.cl` GPU kernel, and Python + TypeScript (`koffi`) + Rust (`Tauri v2`) bridges.",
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
        elif args.get("code") is not None:
            pv.load_source(args["code"])
        else:
            return None, {"status": "error", "error_count": 1, "diagnostics": [{"error_code": "E_NO_INPUT", "fix_hint": "Provide workspace_dir or code."}]}
    except SyntaxError as e:
        return None, {"status": "error", "error_count": 1, "diagnostics": [{"error_code": "E_SYNTAX", "message": str(e), "fix_hint": "Fix syntax and balanced parentheses."}]}
    except Exception as e:
        return None, {"status": "error", "error_count": 1, "diagnostics": [{"error_code": "E_PARSE_INTERNAL", "message": str(e), "fix_hint": "Verify AXIR S-expression structure against axir_get_spec."}]}

    try:
        errs = pv.verify_all()
    except Exception as e:
        return None, {"status": "error", "error_count": 1, "diagnostics": [{"error_code": "E_VERIFY_INTERNAL", "message": str(e), "fix_hint": "Check expression arity and types against axir_get_spec."}]}

    if errs:
        return None, {"status": "error", "error_count": len(errs), "diagnostics": [d.to_dict() for d in errs]}
    return pv, None


def handle_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if name == "axir_detect_hardware":
            return {"content": [{"type": "text", "text": json.dumps(axir_gpu.detect_hardware_full(), indent=2)}]}
        if name == "axir_get_spec":
            return {"content": [{"type": "text", "text": AXIR_V07_SPEC}]}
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
            return {"content": [{"type": "text", "text": json.dumps({
                "status": "ok", "modules": pv.topo_order,
                "all_nostd": all(m.nostd for m in pv.modules.values()),
                "structs": {k: ("soa" if s.is_soa else "aos") for k, s in pv.all_structs.items()},
                "unions": sorted(pv.all_unions.keys()),
                "exported_functions": sorted(k for k, f in pv.all_fns.items() if f.exported),
            }, indent=2)}]}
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
                with open(c_file, "w", encoding="utf-8") as f: f.write(c_code)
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
            py_bridge = os.path.join(out_dir, f"{base}_bridge.py")
            ts_bridge = os.path.join(out_dir, f"{base}_bridge.ts")
            rs_ffi = os.path.join(out_dir, f"{base}_ffi.rs")

            use_mv = (profile == "adaptive" and platform.machine().lower() in ("x86_64", "amd64"))
            c_code = axir.AdaptiveCBackend(pv, adaptive_multiversion=use_mv).emit()
            flags = axir.gcc_flags_for_profile(profile, os_name)

            with tempfile.TemporaryDirectory(prefix=".axir_lib_", dir=out_dir) as td:
                c_file = os.path.join(td, f"{base}.c")
                with open(c_file, "w", encoding="utf-8") as f: f.write(c_code)
                cmd = ["gcc"] + flags + ["-shared", c_file, "-o", lib_path]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    return {"content": [{"type": "text", "text": json.dumps({"status": "backend_error", "cmd": " ".join(cmd), "stderr": res.stderr}, indent=2)}], "isError": True}

            cl_src, cl_meta = axir_gpu.OpenCLBackend(pv).emit()
            with open(cl_path, "w", encoding="utf-8") as f: f.write(cl_src)
            with open(py_bridge, "w", encoding="utf-8") as f: f.write(axir_gpu.emit_heterogeneous_bridge(pv, cl_filename=os.path.basename(cl_path)))
            with open(ts_bridge, "w", encoding="utf-8") as f: f.write(axir_bridges.emit_typescript_bridge(pv))
            with open(rs_ffi, "w", encoding="utf-8") as f: f.write(axir_bridges.emit_rust_ffi(pv))

            payload = {
                "status": "ok", "profile": profile, "runtime_multiversion": use_mv,
                "library_path": lib_path, "library_bytes": os.path.getsize(lib_path),
                "opencl_kernel_path": cl_path, "opencl_kernels": cl_meta,
                "python_bridge_path": py_bridge,
                "typescript_bridge_path": ts_bridge,
                "rust_ffi_path": rs_ffi,
                "gpu_detected": axir_gpu.ocl_rt.detect_opencl_gpu(),
            }
            return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}

        return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}
    except Exception as exc:
        # P0 Global Anti-Crash Guard: NEVER let an unhandled exception kill the STDIO MCP process!
        return {"content": [{"type": "text", "text": json.dumps({"status": "error", "error_code": "E_MCP_GUARD", "message": str(exc), "fix_hint": "Inspect tool arguments or AXIR syntax via axir_get_spec."}, indent=2)}], "isError": True}


def send_response(msg: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line: continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, req_id, params = req.get("method"), req.get("id"), req.get("params") or {}
        try:
            if method == "initialize":
                send_response({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "axir-mcp", "version": "0.7.0"}}})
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
        except Exception as exc:
            if req_id is not None:
                send_response({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": f"Recovered server error: {exc}"}})


if __name__ == "__main__":
    main()
