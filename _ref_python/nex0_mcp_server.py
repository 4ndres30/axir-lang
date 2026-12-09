#!/usr/bin/env python3
"""
NEX-0 v1.2 — Unified AI-Native Local STDIO MCP Server (Hardened P0 + Multi-Host FFI)
====================================================================================
Zero external dependencies (Python 3 stdlib only).
14 tools unifying NEX-0 v1.0 + AXIR v0.7:
  - Forced UTF-8 stdin/stdout on Windows (prevents cp1252 mojibake)
  - Global exception isolation (server never crashes on malformed input)
  - Multi-host FFI bridge generation: Python ctypes, TypeScript (koffi), Rust (Tauri v2), WASM TS
  - Compute (CPU SIMD 32B + OpenCL GPU + WASM), Anti-Context-Loss (Map/Slice/Patch+Rollback), Universal Apps
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeoutError
from typing import Any, Dict, List, Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import nex0_core as nex0

# ---------------------------------------------------------------------------
# Proteccion disco C: redireccionar temporales y cache OpenCL/CUDA fuera de C:
# fijar NEX0_TMPDIR/TEMP/TMP/TMPDIR, tempfile.tempdir, CUDA_CACHE_DISABLE y
# CUDA_CACHE_PATH apuntando a <repo>/.cache/tmp (antes de importar nex0_gpu).
# ---------------------------------------------------------------------------
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_cache_tmp = os.path.join(_repo_root, ".cache", "tmp")
os.makedirs(_cache_tmp, exist_ok=True)
os.environ["NEX0_TMPDIR"] = _cache_tmp
os.environ["TEMP"] = _cache_tmp
os.environ["TMP"] = _cache_tmp
os.environ["TMPDIR"] = _cache_tmp
tempfile.tempdir = _cache_tmp
os.environ["CUDA_CACHE_DISABLE"] = "1"
os.environ["CUDA_CACHE_PATH"] = os.path.join(_cache_tmp, "ocl_cache")
os.makedirs(os.environ["CUDA_CACHE_PATH"], exist_ok=True)

import nex0_gpu
import nex0_bridges
import nex0_app

SAFE_TMPDIR = nex0._resolve_nex0_tmpdir()
os.environ.setdefault("NEX0_TMPDIR", SAFE_TMPDIR)
os.environ["TEMP"] = SAFE_TMPDIR
os.environ["TMP"] = SAFE_TMPDIR


NEX0_V11_SPEC = """# NEX-0 v1.2 Unified Pocket Grammar (NEX-0 v1.0 + AXIR v0.7)

1) Compute & Domain Module (.nex):
   (mod <name> [@nostd] (use <dep>) (intent "...") (invariant "...")
     (struct <Name> [@packed] (<field> <u8|i32|i64|f32|f64|bool>)...)
     (struct-soa <Name> (<field> <u8|i32|i64|f32|f64|bool>)...) ; 32B SIMD + OpenCL GPU
     (union <Name> (<VariantA> <scalar>) (<VariantB> <scalar>)...)
     (export-fn <name> @pure|@par ((<p> val|ref|mut <Type|(buf T)>)...) <ret>
       ; Ops: + - * / % max min fma == != < <= > >= and or not
       ; Control: let var set load store field set-field struct-init union-init
       ;          if when for par-for reduce-sum reduce-max match(exhaustive!) ret
       ...))

2) Universal App (.nex):
   (app "Title"
     (state (var <name> <i64|f64|str|bool> <init>)...)
     (action <name> (set <var> <expr>)...)
     (ui (col (title "...") (text "...") (card (metric "Lbl" <var>) (input "Lbl" <var>)) (row (btn "Lbl" <act>)))))

3) Anti-Context-Loss Workflow (ALWAYS follow):
   nex0_detect_hardware -> nex0_project_map -> nex0_slice -> nex0_patch -> nex0_build_compute / nex0_emit_wasm / nex0_build_app
"""


TOOLS: List[Dict[str, Any]] = [
    {"name": "nex0_detect_hardware", "description": "Detects host CPU/SIMD/RAM, OpenCL GPU (NVIDIA/AMD/Intel), and C/WASM toolchains.", "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "nex0_get_spec", "description": "Returns the compact NEX-0 v1.2 unified grammar (u8, union/match, %, and/or/not, GPU/WASM, Apps).", "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "nex0_project_map", "description": "Generates `.nex.sig` interface maps for a multi-module workspace to save AI context.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "write_sig_files": {"type": "boolean"}}, "required": ["workspace_dir"], "additionalProperties": False}},
    {"name": "nex0_slice", "description": "Surgical dependency-graph context slicer for a single function, struct, or union.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "symbol": {"type": "string"}}, "required": ["workspace_dir", "symbol"], "additionalProperties": False}},
    {"name": "nex0_patch", "description": "Atomically replaces one function, struct, or union in-place, verifies all cross-module contracts & match exhaustiveness, updates .nex.sig, and rolls back automatically on error.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "symbol": {"type": "string"}, "replacement_code": {"type": "string"}, "write_sig": {"type": "boolean"}}, "required": ["workspace_dir", "symbol", "replacement_code"], "additionalProperties": False}},
    {"name": "nex0_check", "description": "Statically verifies NEX-0 v1.2 compute modules OR `(app ...)` files with anti-crash arity diagnostics and `fix_hint`.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}}, "additionalProperties": False}},
    {"name": "nex0_check_freestanding", "description": "Verifies true `-ffreestanding` bare-metal compilation (zero OS headers).", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}}, "additionalProperties": False}},
    {
        "name": "nex0_build_compute",
        "description": "Compiles `.nex` into adaptive CPU `.dll`/`.so` (AVX-512/AVX2/SSE), OpenCL `.cl` GPU kernel, AND zero-copy FFI bridges (Python, TypeScript koffi, Rust Tauri v2).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_dir": {"type": "string"},
                "code": {"type": "string"},
                "output_dir": {"type": "string"},
                "lib_name": {"type": "string"},
                "profile": {"type": "string", "enum": ["auto", "adaptive", "portable-eco", "avx2-balanced", "avx512-max"]},
                "bridges": {"type": "array", "items": {"type": "string", "enum": ["python", "ts", "rust"]}},
            },
            "required": ["output_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "nex0_build_app",
        "description": "Compiles a universal `(app ...)` `.nex` file into standalone Web/Mobile PWA (.html) and/or standalone Native Binary (.exe / ELF, zero Python).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "code": {"type": "string"},
                "output_dir": {"type": "string"},
                "app_name": {"type": "string"},
                "target": {"type": "string", "enum": ["web", "native", "all"]},
            },
            "required": ["output_dir"],
            "additionalProperties": False,
        },
    },
    {"name": "nex0_emit_c", "description": "Emits lowered C11 + @soa 32B alignment + unions + Multi-Versioning source code.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}, "adaptive": {"type": "boolean"}}, "additionalProperties": False}},
    {"name": "nex0_emit_opencl", "description": "Emits the lowered OpenCL C GPU kernel (`.cl`) for inspection.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}}, "additionalProperties": False}},
    {"name": "nex0_emit_wasm", "description": "Emits WASM-ready C11 + TypeScript WASM loader bridge and compiles `.wasm` when `clang` or `emcc` is available.", "inputSchema": {"type": "object", "properties": {"workspace_dir": {"type": "string"}, "code": {"type": "string"}, "output_dir": {"type": "string"}, "module_name": {"type": "string"}}, "additionalProperties": False}},
    {"name": "nex0_profile", "description": "Runs a benchmark script and measures execution time.", "inputSchema": {"type": "object", "properties": {"script_path": {"type": "string"}, "working_dir": {"type": "string"}}, "required": ["script_path"], "additionalProperties": False}},
    {"name": "nex0_benchmark_arena", "description": "Benchmarks PersistentSoAArena VRAM upload and resident cosine search on the primary discrete OpenCL GPU.", "inputSchema": {"type": "object", "properties": {"n_docs": {"type": "integer"}, "dim": {"type": "integer"}}, "additionalProperties": False}},
]


VALID_PROFILES = ("auto", "adaptive", "portable-eco", "avx2-balanced", "avx512-max")
VALID_BRIDGES = ("python", "ts", "rust")
VALID_APP_TARGETS = ("web", "native", "all")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _json_result(payload: Dict[str, Any], is_error: bool = False) -> Dict[str, Any]:
    res: Dict[str, Any] = {"content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"), ensure_ascii=False)}]}
    if is_error:
        res["isError"] = True
    return res


def _truncate_text(s: Optional[str], max_len: int = 2048) -> str:
    """Trunca stdout/stderr de subprocesos a <= max_len caracteres (cabeza + cola)."""
    if s is None:
        return ""
    s = str(s)
    if len(s) <= max_len:
        return s
    half = max_len // 2
    dropped = len(s) - max_len
    return s[:half] + f"\n...[truncated {dropped} chars]..." + s[-half:]

def _err_result(
    error_code: str,
    message: str,
    fix_hint: str,
    status: str = "error",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    diag = {"error_code": error_code, "message": message, "fix_hint": fix_hint}
    payload: Dict[str, Any] = {
        "status": status,
        "error_code": error_code,
        "error_count": 1,
        "message": message,
        "fix_hint": fix_hint,
        "diagnostics": [diag],
    }
    if extra:
        payload.update(extra)
    return _json_result(payload, is_error=True)


def _safe_stem(raw: Any, default: str, field_name: str):
    if raw is None:
        return default, None
    if not isinstance(raw, str) or not raw.strip():
        return None, _err_result(
            "E_INVALID_ARGS",
            f"'{field_name}' must be a non-empty string.",
            f"Provide a simple identifier for '{field_name}' without path separators.",
        )
    cleaned = raw.strip()
    if any(sep in cleaned for sep in ("/", "\\", "..", ":")):
        return None, _err_result(
            "E_INVALID_ARGS",
            f"'{field_name}' cannot contain path separators or traversal segments.",
            f"Pass a plain base name for '{field_name}' (e.g. 'ta_kernels').",
        )
    return cleaned, None


def _opt_bool(args: Dict[str, Any], key: str, default: bool):
    if key not in args or args[key] is None:
        return default, None
    if not isinstance(args[key], bool):
        return None, _err_result(
            "E_INVALID_ARGS",
            f"'{key}' must be a boolean (true or false).",
            f"Pass a boolean value for '{key}'.",
        )
    return args[key], None


def _run_subproc(
    cmd: List[str],
    *,
    cwd: Optional[str] = None,
    timeout: float = 45.0,
    tmp_dir: Optional[str] = None,
) -> subprocess.CompletedProcess[str]:
    td = os.path.abspath(tmp_dir or nex0._resolve_nex0_tmpdir())
    os.makedirs(td, exist_ok=True)
    env = {
        **os.environ,
        "TEMP": td,
        "TMP": td,
        "TMPDIR": td,
        "NEX0_TMPDIR": td,
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NO_COLOR": "1",
    }
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


def _normalize_app_errs(errs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for e in errs:
        item = dict(e)
        item.setdefault("error_code", "E_INVALID_APP")
        item.setdefault("fix_hint", 'Follow (app "Title" (state ...) (action ...) (ui ...)) grammar from nex0_get_spec.')
        out.append(item)
    return out


def _load_and_verify(args: Dict[str, Any], require_workspace: bool = False):
    has_ws = "workspace_dir" in args and args["workspace_dir"] is not None
    has_code = "code" in args and args["code"] is not None

    if has_ws and not isinstance(args["workspace_dir"], str):
        return None, {
            "status": "error",
            "error_code": "E_INVALID_ARGS",
            "error_count": 1,
            "fix_hint": "Pass workspace_dir as a string path to a directory containing .nex files.",
            "diagnostics": [{"error_code": "E_INVALID_ARGS", "message": "workspace_dir must be a string.", "fix_hint": "Pass workspace_dir as a string path."}],
        }
    if has_code and not isinstance(args["code"], str):
        return None, {
            "status": "error",
            "error_code": "E_INVALID_ARGS",
            "error_count": 1,
            "fix_hint": "Pass code as a UTF-8 string containing a (mod ...) form.",
            "diagnostics": [{"error_code": "E_INVALID_ARGS", "message": "code must be a string.", "fix_hint": "Pass code as a UTF-8 string."}],
        }

    ws_val = args["workspace_dir"].strip() if has_ws else ""
    if require_workspace and not ws_val:
        return None, {
            "status": "error",
            "error_code": "E_INVALID_ARGS",
            "error_count": 1,
            "fix_hint": "Provide a non-empty workspace_dir pointing to an existing directory.",
            "diagnostics": [{"error_code": "E_INVALID_ARGS", "message": "workspace_dir is required and cannot be empty.", "fix_hint": "Provide a non-empty workspace_dir."}],
        }

    pv = nex0.ProjectVerifier()
    try:
        if ws_val:
            pv.load_directory(os.path.abspath(ws_val))
        elif has_code:
            if not args["code"].strip():
                hint = "Provide non-empty NEX-0 module code starting with (mod <name> ...)."
                return None, {
                    "status": "error",
                    "error_code": "E_EMPTY_CODE",
                    "error_count": 1,
                    "fix_hint": hint,
                    "diagnostics": [{"error_code": "E_EMPTY_CODE", "message": "Empty NEX-0 source.", "fix_hint": hint}],
                }
            pv.load_source(args["code"])
        else:
            hint = "Provide either 'workspace_dir' (directory with .nex files) or 'code' (inline .nex source)."
            return None, {
                "status": "error",
                "error_code": "E_NO_INPUT",
                "error_count": 1,
                "fix_hint": hint,
                "diagnostics": [{"error_code": "E_NO_INPUT", "message": "Provide workspace_dir or code.", "fix_hint": hint}],
            }
    except SyntaxError as e:
        hint = "Check balanced parentheses, string quotes, and valid 64-bit numeric literals."
        return None, {
            "status": "error",
            "error_code": "E_SYNTAX",
            "error_count": 1,
            "fix_hint": hint,
            "diagnostics": [{"error_code": "E_SYNTAX", "message": str(e), "fix_hint": hint}],
        }
    errs = pv.verify_all()
    if errs:
        return None, {
            "status": "error",
            "error_code": errs[0].code,
            "error_count": len(errs),
            "fix_hint": errs[0].hint,
            "diagnostics": [d.to_dict() for d in errs],
        }
    return pv, None


def _dispatch_tool(name: Any, args: Any) -> Dict[str, Any]:
    if not isinstance(name, str) or not name.strip():
        return _err_result("E_UNKNOWN_TOOL", "Tool name must be a non-empty string.", "Call tools/list to inspect valid NEX-0 tools.")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return _err_result("E_INVALID_ARGS", "Tool arguments must be a JSON object.", "Pass a JSON object dictionary in params.arguments.")

    if name == "nex0_benchmark_arena":
        raw_n = args.get("n_docs", 30000)
        raw_d = args.get("dim", 768)
        if raw_n is None:
            raw_n = 30000
        if raw_d is None:
            raw_d = 768
        if not _is_strict_int(raw_n) or not (1 <= raw_n <= 500_000):
            return _err_result("E_INVALID_ARGS", f"Invalid n_docs={raw_n!r}; expected integer in [1, 500000].", "Pass positive integer n_docs (e.g. 30000).")
        if not _is_strict_int(raw_d) or not (1 <= raw_d <= 8192):
            return _err_result("E_INVALID_ARGS", f"Invalid dim={raw_d!r}; expected integer in [1, 8192].", "Pass positive integer dim (e.g. 768).")
        try:
            with ThreadPoolExecutor(max_workers=1) as _ex:
                _fut = _ex.submit(nex0_gpu.ocl_rt.benchmark_arena_cosine, n_docs=raw_n, dim=raw_d)
                res = _fut.result(timeout=60.0)
        except FutTimeoutError:
            return _err_result("E_TIMEOUT", "nex0_benchmark_arena exceeded 60s timeout.", "Reduce n_docs or dim, or disable OpenCL via NEX0_DISABLE_OPENCL=1.")
        return _json_result(res)

    if name == "nex0_detect_hardware":
        return _json_result(nex0_gpu.detect_hardware_full())

    if name == "nex0_get_spec":
        return {"content": [{"type": "text", "text": NEX0_V11_SPEC}]}

    if name == "nex0_patch":
        ws_arg = args.get("workspace_dir")
        sym_arg = args.get("symbol")
        rep_arg = args.get("replacement_code")
        wsig, b_err = _opt_bool(args, "write_sig", True)
        if b_err:
            return b_err
        res = nex0.patch_symbol_in_workspace(ws_arg, sym_arg, rep_arg, write_sig=wsig)
        return _json_result(res, is_error=res.get("status") != "ok")

    if name == "nex0_profile":
        sp = args.get("script_path")
        if not isinstance(sp, str) or not sp.strip():
            return _err_result("E_INVALID_ARGS", "script_path must be a non-empty string.", "Pass an existing Python benchmark script path.")
        script = os.path.abspath(sp.strip())
        if not os.path.isfile(script):
            return _err_result("E_FILE_NOT_FOUND", f"Script file not found: {script}", "Verify script_path points to an existing .py file.")
        wd_raw = args.get("working_dir")
        if wd_raw is not None and (not isinstance(wd_raw, str) or not wd_raw.strip()):
            return _err_result("E_INVALID_ARGS", "working_dir must be a non-empty string when provided.", "Pass a valid directory path or omit working_dir.")
        cwd = os.path.abspath(wd_raw.strip()) if isinstance(wd_raw, str) else os.path.dirname(script)
        if not os.path.isdir(cwd):
            return _err_result("E_DIR_NOT_FOUND", f"working_dir does not exist: {cwd}", "Provide an existing directory for working_dir.")
        t0 = time.perf_counter()
        try:
            res = _run_subproc([sys.executable, "-I", "-B", "-X", "utf8", script], cwd=cwd, timeout=30.0)
        except subprocess.TimeoutExpired:
            return _err_result("E_TIMEOUT", "Benchmark script exceeded 30s timeout.", "Reduce benchmark workload or iteration count.")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if res.returncode != 0:
            return _err_result(
                "E_PROFILE_FAILED",
                f"Benchmark script exited with code {res.returncode}.",
                "Inspect stderr to fix the benchmark script.",
                extra={"returncode": res.returncode, "stderr": _truncate_text(res.stderr)},
            )
        return _json_result({"status": "ok", "wall_ms": elapsed_ms, "stdout": _truncate_text(res.stdout.strip())})

    if name == "nex0_build_app":
        out_raw = args.get("output_dir")
        if not isinstance(out_raw, str) or not out_raw.strip():
            return _err_result("E_INVALID_ARGS", "output_dir is required and must be a non-empty string.", "Pass a valid output_dir path.")
        target = args.get("target") or "all"
        if not isinstance(target, str) or target not in VALID_APP_TARGETS:
            return _err_result("E_INVALID_ARGS", f"Invalid target={target!r}.", f"Use one of {VALID_APP_TARGETS}.")
        stem, stem_err = _safe_stem(args.get("app_name"), "nex0_app", "app_name")
        if stem_err:
            return stem_err
        code_raw = args.get("code")
        fp_raw = args.get("file_path")
        if code_raw is not None and not isinstance(code_raw, str):
            return _err_result("E_INVALID_ARGS", "code must be a string.", "Pass valid (app ...) source string.")
        if fp_raw is not None and not isinstance(fp_raw, str):
            return _err_result("E_INVALID_ARGS", "file_path must be a string.", "Pass a path to an existing .nex app file.")
        src = code_raw
        if not src and fp_raw and fp_raw.strip():
            fp = os.path.abspath(fp_raw.strip())
            if not os.path.isfile(fp):
                return _err_result("E_FILE_NOT_FOUND", f"App file not found: {fp}", "Verify file_path points to an existing .nex file.")
            with open(fp, "r", encoding="utf-8") as f:
                src = f.read()
            if not args.get("app_name"):
                stem = os.path.splitext(os.path.basename(fp))[0]
        if not src or not src.strip():
            return _err_result("E_NO_INPUT", "Provide non-empty code or file_path.", "Pass inline (app ...) code or an existing file_path.")
        app_ir, errs = nex0_app.verify_app(src)
        if errs or app_ir is None:
            norm = _normalize_app_errs(errs)
            first = norm[0] if norm else {"error_code": "E_INVALID_APP", "fix_hint": "Check (app ...) syntax."}
            return _json_result({
                "status": "error",
                "error_code": first["error_code"],
                "fix_hint": first["fix_hint"],
                "diagnostics": norm,
            }, is_error=True)
        out_dir = os.path.abspath(out_raw.strip())
        os.makedirs(out_dir, exist_ok=True)
        payload: Dict[str, Any] = {"status": "ok", "title": app_ir.title, "signature": app_ir.to_sig().strip()}
        if target in ("web", "all"):
            wp = nex0_app.emit_web_app(app_ir, out_dir, stem)
            payload["web_path"] = wp
            payload["web_bytes"] = os.path.getsize(wp)
        if target in ("native", "all"):
            payload["native"] = nex0_app.emit_native_app(app_ir, out_dir, stem, timeout_sec=30.0)
        return _json_result(payload)

    if name == "nex0_check" and isinstance(args.get("code"), str) and args["code"].strip():
        stripped = "\n".join(ln for ln in args["code"].splitlines() if not ln.lstrip().startswith(";")).lstrip()
        if stripped.startswith("(app ") or stripped.startswith("(app\n") or stripped.startswith("(app\t"):
            app_ir, errs = nex0_app.verify_app(args["code"])
            if errs or app_ir is None:
                norm = _normalize_app_errs(errs)
                first = norm[0] if norm else {"error_code": "E_INVALID_APP", "fix_hint": "Check (app ...) syntax."}
                return _json_result({
                    "status": "error",
                    "error_code": first["error_code"],
                    "fix_hint": first["fix_hint"],
                    "diagnostics": norm,
                }, is_error=True)
            return _json_result({"status": "ok", "kind": "app", "title": app_ir.title, "state": list(app_ir.state.keys()), "actions": list(app_ir.actions.keys())})

    if name not in {t["name"] for t in TOOLS}:
        return _err_result("E_UNKNOWN_TOOL", f"Unknown tool: {name}", f"Use one of: {', '.join(t['name'] for t in TOOLS)}.")

    # Validate tool-specific flags before loading IR so malformed options fail fast
    if name == "nex0_project_map":
        wsig_files, b_err = _opt_bool(args, "write_sig_files", False)
        if b_err:
            return b_err
    elif name == "nex0_slice":
        sym = args.get("symbol")
        if not isinstance(sym, str) or not sym.strip():
            return _err_result("E_INVALID_ARGS", "symbol is required and must be a non-empty string.", "Pass a function, struct, or union symbol name.")
    elif name == "nex0_emit_c":
        _, b_err = _opt_bool(args, "adaptive", False)
        if b_err:
            return b_err
    elif name == "nex0_build_compute":
        out_raw = args.get("output_dir")
        if not isinstance(out_raw, str) or not out_raw.strip():
            return _err_result("E_INVALID_ARGS", "output_dir is required and must be a non-empty string.", "Pass a valid output directory path.")
        prof = args.get("profile") or "adaptive"
        if not isinstance(prof, str) or prof not in VALID_PROFILES:
            return _err_result("E_INVALID_ARGS", f"Invalid profile={prof!r}.", f"Choose profile from {VALID_PROFILES}.")
        br_raw = args.get("bridges")
        if br_raw is not None:
            if not isinstance(br_raw, list) or any(not isinstance(x, str) or x not in VALID_BRIDGES for x in br_raw):
                return _err_result("E_INVALID_ARGS", f"Invalid bridges={br_raw!r}.", f"Pass an array subset of {VALID_BRIDGES}.")
        _, stem_err = _safe_stem(args.get("lib_name"), "nex0_lib", "lib_name")
        if stem_err:
            return stem_err
    elif name == "nex0_emit_wasm":
        out_w = args.get("output_dir")
        if out_w is not None and (not isinstance(out_w, str) or not out_w.strip()):
            return _err_result("E_INVALID_ARGS", "output_dir must be a non-empty string when provided.", "Pass a valid directory path or omit output_dir.")
        _, stem_err = _safe_stem(args.get("module_name"), "nex0_wasm", "module_name")
        if stem_err:
            return stem_err

    pv, err = _load_and_verify(args, require_workspace=name in ("nex0_project_map", "nex0_slice"))
    if err:
        return _json_result(err, is_error=True)

    if name == "nex0_check":
        return _json_result({
            "status": "ok",
            "kind": "compute",
            "modules": pv.topo_order,
            "all_nostd": all(m.nostd for m in pv.modules.values()),
            "structs": {k: ("soa" if s.is_soa else "aos") for k, s in pv.all_structs.items()},
            "unions": {k: [v for v, _ in u.variants] for k, u in pv.all_unions.items()},
            "exported_functions": sorted(k for k, f in pv.all_fns.items() if f.exported),
        })

    if name == "nex0_project_map":
        return _json_result(pv.generate_project_map(write_sig_files=bool(args.get("write_sig_files", False))))

    if name == "nex0_slice":
        res = pv.slice_symbol(args["symbol"].strip())
        return _json_result(res, is_error=res.get("status") != "ok")

    if name == "nex0_emit_c":
        return {"content": [{"type": "text", "text": nex0.AdaptiveCBackend(pv, adaptive_multiversion=bool(args.get("adaptive", False))).emit()}]}

    if name == "nex0_emit_opencl":
        cl_src, meta = nex0_gpu.OpenCLBackend(pv).emit()
        return _json_result({"kernels": meta, "opencl_source": cl_src})

    if name == "nex0_emit_wasm":
        c_code = nex0.AdaptiveCBackend(pv, adaptive_multiversion=False, wasm_mode=True).emit()
        safe_tmp = nex0._resolve_nex0_tmpdir()
        out_dir = os.path.abspath(args["output_dir"].strip()) if args.get("output_dir") else os.path.join(safe_tmp, "nex0_wasm_out")
        os.makedirs(out_dir, exist_ok=True)
        default_mod = pv.topo_order[-1] if pv.topo_order else "nex0_wasm"
        mname, _ = _safe_stem(args.get("module_name"), default_mod, "module_name")
        c_path = os.path.join(out_dir, f"{mname}_wasm.c")
        wasm_path = os.path.join(out_dir, f"{mname}.wasm")
        ts_wasm_path = os.path.join(out_dir, f"{mname}_wasm_bridge.ts")
        with open(c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(c_code)
        with open(ts_wasm_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(nex0_bridges.emit_wasm_ts_bridge(pv, f"{mname}.wasm"))
        compiled = False
        compiler_used = None
        with tempfile.TemporaryDirectory(prefix=".nex0_wasm_", dir=safe_tmp) as td:
            try:
                if shutil.which("emcc"):
                    r = _run_subproc(["emcc", "-O3", "--no-entry", c_path, "-o", wasm_path], timeout=45.0, tmp_dir=td)
                    compiled, compiler_used = (r.returncode == 0), "emcc"
                elif shutil.which("clang"):
                    r = _run_subproc(
                        ["clang", "--target=wasm32", "-O3", "-msimd128", "-nostdlib", "-Wl,--no-entry", "-Wl,--export-all", c_path, "-o", wasm_path],
                        timeout=45.0,
                        tmp_dir=td,
                    )
                    compiled, compiler_used = (r.returncode == 0), "clang-wasm32"
            except subprocess.TimeoutExpired:
                compiled, compiler_used = False, "timeout"
        if not compiled:
            return _json_result({
                "status": "error",
                "wasm_compiled": False,
                "compiler": compiler_used,
                "stderr": _truncate_text("WASM compilation failed: no emcc/clang available or compilation failed.", 2048),
                "c_wasm_source_path": c_path,
                "wasm_ts_bridge_path": ts_wasm_path,
            }, is_error=True)
        return _json_result({
            "status": "ok",
            "wasm_compiled": True,
            "compiler": compiler_used,
            "wasm_path": wasm_path,
            "c_wasm_source_path": c_path,
            "wasm_ts_bridge_path": ts_wasm_path,
        })

    if name == "nex0_check_freestanding":
        if not shutil.which("gcc"):
            return _err_result("E_COMPILER_NOT_FOUND", "gcc not found in PATH.", "Install MinGW-w64 / GCC and ensure 'gcc' is on PATH.")
        c_code = nex0.AdaptiveCBackend(pv, adaptive_multiversion=False).emit()
        fs_tmp = nex0._resolve_nex0_tmpdir()
        with tempfile.TemporaryDirectory(prefix=".nex0_fs_", dir=fs_tmp) as td:
            c_file, o_file = os.path.join(td, "proj.c"), os.path.join(td, "proj.o")
            with open(c_file, "w", encoding="utf-8", newline="\n") as f:
                f.write(c_code)
            try:
                res = _run_subproc(["gcc", "-ffreestanding", "-O3", "-ffast-math", "-c", c_file, "-o", o_file], timeout=30.0, tmp_dir=td)
            except subprocess.TimeoutExpired:
                return _err_result("E_TIMEOUT", "gcc -ffreestanding timed out after 30s.", "Simplify the module or inspect compiler toolchain.")
            if res.returncode != 0:
                return _err_result(
                    "E_FREESTANDING_COMPILE",
                    "Bare-metal -ffreestanding compilation failed.",
                    "Ensure module avoids host OS headers and undefined C symbols.",
                    status="freestanding_error",
                    extra={"stderr": _truncate_text(res.stderr)},
                )
            return _json_result({"status": "ok", "mode": "ffreestanding", "object_bytes": os.path.getsize(o_file)})

    if name == "nex0_build_compute":
        if not shutil.which("gcc"):
            return _err_result("E_COMPILER_NOT_FOUND", "gcc not found in PATH.", "Install MinGW-w64 / GCC and ensure 'gcc' is on PATH.")
        out_dir = os.path.abspath(args["output_dir"].strip())
        os.makedirs(out_dir, exist_ok=True)
        default_base = pv.topo_order[-1] if pv.topo_order else "nex0_lib"
        base, _ = _safe_stem(args.get("lib_name"), default_base, "lib_name")
        profile = args.get("profile") or "adaptive"
        bridges_req = args.get("bridges") if args.get("bridges") is not None else ["python", "ts", "rust"]
        os_name = platform.system()
        ext = ".dll" if os_name == "Windows" else ".so"
        prefix = "" if os_name == "Windows" else "lib"
        lib_path = os.path.join(out_dir, f"{prefix}{base}{ext}")
        cl_path = os.path.join(out_dir, f"{base}.cl")

        use_mv = profile == "adaptive" and platform.machine().lower() in ("x86_64", "amd64")
        c_code = nex0.AdaptiveCBackend(pv, adaptive_multiversion=use_mv).emit()
        flags = nex0.gcc_flags_for_profile(profile, os_name)
        safe_tmp = nex0._resolve_nex0_tmpdir()

        with tempfile.TemporaryDirectory(prefix=".nex0_lib_", dir=safe_tmp) as td:
            c_file = os.path.join(td, f"{base}.c")
            with open(c_file, "w", encoding="utf-8", newline="\n") as f:
                f.write(c_code)
            cmd = ["gcc"] + flags + ["-shared", c_file, "-o", lib_path]
            try:
                res = _run_subproc(cmd, timeout=60.0, tmp_dir=td)
            except subprocess.TimeoutExpired:
                return _err_result("E_TIMEOUT", "gcc shared library build timed out after 60s.", "Reduce module size or use portable-eco profile.")
            if res.returncode != 0:
                return _err_result(
                    "E_BACKEND_COMPILE",
                    "Native C11 shared library compilation failed.",
                    "Inspect gcc stderr and verify module types and symbols.",
                    status="backend_error",
                    extra={"cmd": " ".join(cmd), "stderr": _truncate_text(res.stderr)},
                )

        cl_src, cl_meta = nex0_gpu.OpenCLBackend(pv).emit()
        with open(cl_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(cl_src)

        payload: Dict[str, Any] = {
            "status": "ok",
            "version": "1.2.1",
            "profile": profile,
            "runtime_multiversion": use_mv,
            "library_path": lib_path,
            "library_bytes": os.path.getsize(lib_path),
            "opencl_kernel_path": cl_path,
            "opencl_kernels": cl_meta,
            "gpu_detected": nex0_gpu.ocl_rt.detect_opencl_gpu(),
        }

        if "python" in bridges_req:
            py_path = os.path.join(out_dir, f"{base}_bridge.py")
            with open(py_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(nex0_bridges.emit_python_bridge(pv, cl_filename=os.path.basename(cl_path), runtime_dir=SCRIPT_DIR))
            payload["python_bridge_path"] = py_path
        if "ts" in bridges_req:
            ts_path = os.path.join(out_dir, f"{base}_bridge.ts")
            with open(ts_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(nex0_bridges.emit_ts_koffi_bridge(pv))
            payload["ts_bridge_path"] = ts_path
        if "rust" in bridges_req:
            rs_path = os.path.join(out_dir, f"{base}_ffi.rs")
            with open(rs_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(nex0_bridges.emit_rust_ffi_bridge(pv))
            payload["rust_ffi_path"] = rs_path

        return _json_result(payload)

    return _err_result("E_UNKNOWN_TOOL", f"Unknown tool: {name}", f"Use one of: {', '.join(t['name'] for t in TOOLS)}.")


def handle_tool_call(name: Any, args: Any) -> Dict[str, Any]:
    """Global crash-isolation barrier: malformed inputs never kill the STDIO MCP process."""
    try:
        return _dispatch_tool(name, args)
    except Exception as exc:
        return {
            "content": [{
                "type": "text",
                "text": json.dumps({
                    "status": "internal_error",
                    "error_code": "E_INTERNAL_GUARD",
                    "tool": str(name),
                    "message": str(exc),
                    "fix_hint": "Verify tool arguments match the JSON schema in tools/list.",
                    "traceback": traceback.format_exc(limit=4),
                }, indent=2, ensure_ascii=False),
            }],
            "isError": True,
        }


def send_response(msg: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    # Enforce UTF-8 on Windows to eliminate cp1252 mojibake on Spanish accents/tildes
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            send_response({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error: invalid JSON"}})
            continue
        if not isinstance(req, dict):
            send_response({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}})
            continue
        method, req_id = req.get("method"), req.get("id")
        raw_params = req.get("params")
        if raw_params is not None and not isinstance(raw_params, dict):
            if req_id is not None:
                send_response({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params: expected JSON object"}})
            continue
        params = raw_params or {}
        # Notificaciones JSON-RPC (id ausente/null) nunca reciben respuesta.
        if req_id is None:
            continue
        if method == "initialize":
            send_response({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "nex0-mcp", "version": "1.2.1"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            send_response({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            send_response({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            raw_args = params.get("arguments") if "arguments" in params else {}
            send_response({"jsonrpc": "2.0", "id": req_id, "result": handle_tool_call(params.get("name", ""), raw_args)})
        elif req_id is not None:
            send_response({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})


if __name__ == "__main__":
    main()
