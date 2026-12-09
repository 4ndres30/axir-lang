#!/usr/bin/env python3
"""
NEX-0 v1.2 — Unified Multi-Host Zero-Copy FFI Bridge Emitter
============================================================
Generates idiomatic, strictly typed zero-copy bindings from ProjectVerifier IR:
  1. Python ctypes + Persistent OpenCL/CPU Heterogeneous Dispatcher (*_bridge.py)
  2. TypeScript / Node.js koffi FFI (*_bridge.ts):
     - Idempotent struct/union registration via globalThis registry (safe for Vitest reloads)
     - Automatic `const`, `_Inout_`, and `_Out_` pointer direction qualifiers
     - TypedArray SoA interfaces + structs + discriminated unions
  3. Rust / Tauri v2 #[repr(C)] extern "C" FFI (*_ffi.rs)
  4. TypeScript WebAssembly Loader (*_wasm_bridge.ts) — Astro Islands & Android AudioWorklet
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import nex0_core as core

PY_CTYPES: Dict[str, str] = {
    "u8": "ctypes.c_uint8",
    "i32": "ctypes.c_int32",
    "i64": "ctypes.c_int64",
    "f32": "ctypes.c_float",
    "f64": "ctypes.c_double",
    "bool": "ctypes.c_bool",
    "void": "None",
}

KOFFI_TYPES: Dict[str, str] = {
    "u8": "uint8",
    "i32": "int32",
    "i64": "int64",
    "f32": "float",
    "f64": "double",
    "bool": "bool",
    "void": "void",
}

TS_TYPES: Dict[str, str] = {
    "u8": "number",
    "i32": "number",
    "i64": "number",
    "f32": "number",
    "f64": "number",
    "bool": "boolean",
    "void": "void",
}

TS_TYPED_ARRAY: Dict[str, str] = {
    "u8": "Uint8Array",
    "i32": "Int32Array",
    "i64": "BigInt64Array",
    "f32": "Float32Array",
    "f64": "Float64Array",
    "bool": "Uint8Array",
}

RUST_TYPES: Dict[str, str] = {
    "u8": "u8",
    "i32": "i32",
    "i64": "i64",
    "f32": "f32",
    "f64": "f64",
    "bool": "bool",
    "void": "()",
}


def _koffi_ptr_qual(mode: str, param_name: str) -> str:
    """
    Emits exact koffi pointer direction qualifiers:
      - ref -> 'const'
      - mut -> '_Out_' for explicit output buffers (out_*, res_*, salida_*, dst_*), else '_Inout_'
    """
    if mode == "ref":
        return "const "
    low = param_name.lower()
    if (
        low in ("out", "res", "salida", "dst", "resultado")
        or low.startswith(("out_", "res_", "salida_", "dst_", "resultado_"))
        or low.endswith(("_out", "_dst", "_salida"))
    ):
        return "_Out_ "
    return "_Inout_ "


def emit_python_bridge(
    pv: core.ProjectVerifier,
    cl_filename: Optional[str] = None,
    runtime_dir: Optional[str] = None,
) -> str:
    rdir = runtime_dir or os.path.dirname(os.path.abspath(__file__))
    lines: List[str] = [
        '"""Auto-generated zero-copy Python ctypes + Heterogeneous GPU/CPU bridge for NEX-0 v1.2."""',
        "import ctypes",
        "import os",
        "import sys as _sys",
        "",
    ]

    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for sdef in mir.structs.values():
            if sdef.is_soa:
                continue
            cname = core.c_ident(sdef.name)
            lines.append(f"class {cname}(ctypes.Structure):")
            if sdef.packed:
                lines.append("    _pack_ = 1")
            flist = ", ".join(f'("{core.c_ident(k)}", {PY_CTYPES[v]})' for k, v in sdef.fields)
            lines.append(f"    _fields_ = [{flist}]")
            lines.append("")
        for udef in mir.unions.values():
            un = core.c_ident(udef.name)
            vlist = ", ".join(f'("{core.c_ident(k)}", {PY_CTYPES[v]})' for k, v in udef.variants)
            lines.append(f"class {un}Data(ctypes.Union):")
            lines.append(f"    _fields_ = [{vlist}]")
            lines.append(f"class {un}(ctypes.Structure):")
            lines.append(f'    _fields_ = [("tag", ctypes.c_int32), ("data", {un}Data)]')
            lines.append("")

    lines.append("def load_library(so_path: str):")
    lines.append("    if os.name == \"nt\" and hasattr(os, \"add_dll_directory\"):")
    lines.append("        os.add_dll_directory(os.path.dirname(os.path.abspath(so_path)))")
    lines.append("    lib = ctypes.CDLL(os.path.abspath(so_path))")
    lines.append("    lib.nex0_active_simd_bits.argtypes = []; lib.nex0_active_simd_bits.restype = ctypes.c_int32")
    lines.append("    lib.axir_active_simd_bits.argtypes = []; lib.axir_active_simd_bits.restype = ctypes.c_int32")

    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for fsig in mir.fns.values():
            if not fsig.exported:
                continue
            cname = core.c_ident(fsig.name)
            argtypes: List[str] = []
            for p in fsig.params:
                if p.ty.is_buf() and p.ty.elem in pv.all_structs and pv.all_structs[p.ty.elem].is_soa:
                    for _, fty in pv.all_structs[p.ty.elem].fields:
                        argtypes.append(f"ctypes.POINTER({PY_CTYPES[fty]})")
                elif p.ty.is_buf():
                    elem_ct = PY_CTYPES.get(p.ty.elem, core.c_ident(p.ty.elem))
                    argtypes.append(f"ctypes.POINTER({elem_ct})")
                else:
                    argtypes.append(PY_CTYPES.get(p.ty.name, core.c_ident(p.ty.name)))
            restype = PY_CTYPES.get(fsig.ret_type.name, core.c_ident(fsig.ret_type.name))
            lines.append(f"    lib.{cname}.argtypes = [{', '.join(argtypes)}]")
            lines.append(f"    lib.{cname}.restype = {restype}")
    lines.append("    return lib")
    lines.append("")

    lines.extend([
        "# --- NEX-0 v1.2 Heterogeneous GPU (Persistent OpenCL) + Adaptive CPU Dispatcher ---",
        f"_NEX0_RT_DIR = {repr(rdir)}",
        "if _NEX0_RT_DIR not in _sys.path:",
        "    _sys.path.insert(0, _NEX0_RT_DIR)",
        "import nex0_opencl_rt as _ocl_rt",
        "",
        "def gpu_info():",
        "    return _ocl_rt.detect_opencl_gpu()",
        "",
        'def run_soa_gpu_or_cpu(cl_path: str, kernel_name: str, soa_obj, scalar_ctypes: list, n: int, steps: int = 1, cpu_fallback_fn=None, device: str = "auto"):',
        '    """Runs an @soa kernel on persistent OpenCL GPU or falls back seamlessly to adaptive CPU SIMD."""',
        "    _ginfo = _ocl_rt.detect_opencl_gpu()",
        '    _arrs_tmp = [getattr(soa_obj, k) for k in vars(soa_obj) if hasattr(getattr(soa_obj, k), "nbytes")]',
        "    _total_b = sum(a.nbytes for a in _arrs_tmp)",
        "    _plan = _ocl_rt.estimate_dispatch_plan(_total_b, n, steps, _ginfo, os.cpu_count() or 8, 256)",
        '    use_gpu = (device == "gpu") or (device == "auto" and _plan["chosen_device"] == "gpu")',
        "    if use_gpu:",
        "        try:",
        '            with open(cl_path, "r", encoding="utf-8") as _f:',
        "                _src = _f.read()",
        "            _ctx = _ocl_rt.OpenCLContext.get_global()",
        "            _res = _ctx.run_soa_kernel(_src, kernel_name, _arrs_tmp, scalar_ctypes, n=n, steps=steps)",
        '            _res["backend"] = "gpu-opencl"',
        '            _res["dispatch_plan"] = _plan',
        "            return _res",
        "        except Exception:",
        '            if device == "gpu":',
        "                raise",
        "    if cpu_fallback_fn is None:",
        '        raise RuntimeError("GPU unavailable and no cpu_fallback_fn provided")',
        "    import time as _t",
        "    _t0 = _t.perf_counter()",
        "    _ret = cpu_fallback_fn()",
        "    _ms = round((_t.perf_counter() - _t0) * 1000.0, 3)",
        '    return {"backend": "cpu-adaptive-smart", "cpu_ms": _ms, "result": _ret, "dispatch_plan": _plan}',
        "",
    ])
    return "\n".join(lines)


def emit_ts_koffi_bridge(pv: core.ProjectVerifier) -> str:
    has_named_types = any(
        (not s.is_soa for m in pv.modules.values() for s in m.structs.values())
    ) or any(bool(m.unions) for m in pv.modules.values())

    lines: List[str] = [
        "/** Auto-generated zero-copy TypeScript/Node.js (koffi) bridge for NEX-0 v1.2 */",
        "import koffi from 'koffi';",
        "",
    ]

    if has_named_types:
        lines.extend([
            "function getNex0KoffiReg(): Record<string, unknown> {",
            "  const g = globalThis as unknown as { __nex0KoffiTypes?: Record<string, unknown> };",
            "  if (!g.__nex0KoffiTypes) {",
            "    g.__nex0KoffiTypes = {};",
            "  }",
            "  return g.__nex0KoffiTypes;",
            "}",
            "const _nex0KoffiReg = getNex0KoffiReg();",
            "const _kStruct = koffi.struct as unknown as (n: string, f: Record<string, unknown>) => unknown;",
            "const _kPack = koffi.pack as unknown as (n: string, f: Record<string, unknown>) => unknown;",
            "const _kUnion = koffi.union as unknown as (n: string, f: Record<string, unknown>) => unknown;",
            "",
            "function registerKoffiStruct(name: string, fields: Record<string, unknown>, packed = false): unknown {",
            "  if (_nex0KoffiReg[name]) return _nex0KoffiReg[name];",
            "  try {",
            "    _nex0KoffiReg[name] = packed ? _kPack(name, fields) : _kStruct(name, fields);",
            "  } catch {",
            "    _nex0KoffiReg[name] = name;",
            "  }",
            "  return _nex0KoffiReg[name];",
            "}",
            "",
            "function registerKoffiUnion(name: string, fields: Record<string, unknown>): unknown {",
            "  if (_nex0KoffiReg[name]) return _nex0KoffiReg[name];",
            "  try {",
            "    _nex0KoffiReg[name] = _kUnion(name, fields);",
            "  } catch {",
            "    _nex0KoffiReg[name] = name;",
            "  }",
            "  return _nex0KoffiReg[name];",
            "}",
            "",
        ])

    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for sdef in mir.structs.values():
            sn = core.c_ident(sdef.name)
            if sdef.is_soa:
                lines.append(f"export interface {sn}SoA {{")
                for k, v in sdef.fields:
                    lines.append(f"  {core.c_ident(k)}: {TS_TYPED_ARRAY.get(v, 'Float32Array')};")
                lines.append("}")
                lines.append("")
            else:
                lines.append(f"export interface {sn} {{")
                for k, v in sdef.fields:
                    lines.append(f"  {core.c_ident(k)}: {TS_TYPES[v]};")
                lines.append("}")
                kf = ", ".join(f"{core.c_ident(k)}: '{KOFFI_TYPES[v]}'" for k, v in sdef.fields)
                pk_arg = ", true" if sdef.packed else ""
                lines.append(f"export const {sn}Type = registerKoffiStruct('{sn}', {{ {kf} }}{pk_arg});")
                lines.append("")
        for udef in mir.unions.values():
            un = core.c_ident(udef.name)
            tags = ", ".join(f"{core.c_ident(k)}: {idx}" for idx, (k, _) in enumerate(udef.variants))
            tag_union = " | ".join(str(idx) for idx in range(len(udef.variants)))
            ku = ", ".join(f"{core.c_ident(k)}: '{KOFFI_TYPES[v]}'" for k, v in udef.variants)
            lines.append(f"export const {un}Tag = {{ {tags} }} as const;")
            lines.append(f"export interface {un} {{ tag: {tag_union}; data: Record<string, number | boolean>; }}")
            lines.append(f"export const {un}DataType = registerKoffiUnion('{un}Data', {{ {ku} }});")
            lines.append(f"export const {un}Type = registerKoffiStruct('{un}', {{ tag: 'int32', data: {un}DataType }});")
            lines.append("")

    lines.append("export function loadNex0Library(libPath: string) {")
    lines.append("  const lib = koffi.load(libPath);")
    lines.append("  return {")
    lines.append("    nex0_active_simd_bits: lib.func('int32 nex0_active_simd_bits()'),")
    lines.append("    axir_active_simd_bits: lib.func('int32 axir_active_simd_bits()'),")

    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for fsig in mir.fns.values():
            if not fsig.exported:
                continue
            cname = core.c_ident(fsig.name)
            ret_k = KOFFI_TYPES.get(fsig.ret_type.name, core.c_ident(fsig.ret_type.name))
            kparams: List[str] = []
            for p in fsig.params:
                qual = _koffi_ptr_qual(p.mode, p.name)
                if p.ty.is_buf() and p.ty.elem in pv.all_structs and pv.all_structs[p.ty.elem].is_soa:
                    for fnm, fty in pv.all_structs[p.ty.elem].fields:
                        kparams.append(f"{qual}{KOFFI_TYPES[fty]}* {core.c_ident(p.name)}_{core.c_ident(fnm)}")
                elif p.ty.is_buf():
                    elem_k = KOFFI_TYPES.get(p.ty.elem, core.c_ident(p.ty.elem))
                    kparams.append(f"{qual}{elem_k}* {core.c_ident(p.name)}")
                else:
                    pk = KOFFI_TYPES.get(p.ty.name, core.c_ident(p.ty.name))
                    kparams.append(f"{pk} {core.c_ident(p.name)}")
            lines.append(f"    {cname}: lib.func('{ret_k} {cname}({', '.join(kparams)})'),")

    lines.append("  };")
    lines.append("}")
    lines.append("export const loadAxirLibrary = loadNex0Library;")
    lines.append("")
    return "\n".join(lines)


def emit_rust_ffi_bridge(pv: core.ProjectVerifier) -> str:
    lines: List[str] = [
        "//! Auto-generated zero-overhead Rust / Tauri v2 FFI bindings for NEX-0 v1.2",
        "#![allow(non_camel_case_types, non_snake_case, dead_code)]",
        "",
    ]

    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for sdef in mir.structs.values():
            if sdef.is_soa:
                continue
            sn = core.c_ident(sdef.name)
            repr_attr = "#[repr(C, packed)]" if sdef.packed else "#[repr(C)]"
            lines.append("#[derive(Copy, Clone)]")
            lines.append(repr_attr)
            lines.append(f"pub struct {sn} {{")
            for k, v in sdef.fields:
                lines.append(f"    pub {core.c_ident(k)}: {RUST_TYPES[v]},")
            lines.append("}")
            lines.append("")
        for udef in mir.unions.values():
            un = core.c_ident(udef.name)
            lines.append("#[derive(Copy, Clone)]")
            lines.append("#[repr(C)]")
            lines.append(f"pub union {un}Data {{")
            for k, v in udef.variants:
                lines.append(f"    pub {core.c_ident(k)}: {RUST_TYPES[v]},")
            lines.append("}")
            lines.append("#[derive(Copy, Clone)]")
            lines.append("#[repr(C)]")
            lines.append(f"pub struct {un} {{")
            lines.append("    pub tag: i32,")
            lines.append(f"    pub data: {un}Data,")
            lines.append("}")
            lines.append("")

    lines.append('extern "C" {')
    lines.append("    pub fn nex0_active_simd_bits() -> i32;")
    lines.append("    pub fn axir_active_simd_bits() -> i32;")

    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for fsig in mir.fns.values():
            if not fsig.exported:
                continue
            cname = core.c_ident(fsig.name)
            rparams: List[str] = []
            for p in fsig.params:
                ptr_kw = "*const" if p.mode == "ref" else "*mut"
                if p.ty.is_buf() and p.ty.elem in pv.all_structs and pv.all_structs[p.ty.elem].is_soa:
                    for fnm, fty in pv.all_structs[p.ty.elem].fields:
                        rparams.append(f"{core.c_ident(p.name)}_{core.c_ident(fnm)}: {ptr_kw} {RUST_TYPES[fty]}")
                elif p.ty.is_buf():
                    elem_r = RUST_TYPES.get(p.ty.elem, core.c_ident(p.ty.elem))
                    rparams.append(f"{core.c_ident(p.name)}: {ptr_kw} {elem_r}")
                else:
                    rty = RUST_TYPES.get(p.ty.name, core.c_ident(p.ty.name))
                    rparams.append(f"{core.c_ident(p.name)}: {rty}")
            ret_r = RUST_TYPES.get(fsig.ret_type.name, core.c_ident(fsig.ret_type.name))
            ret_s = "" if ret_r == "()" else f" -> {ret_r}"
            lines.append(f"    pub fn {cname}({', '.join(rparams)}){ret_s};")

    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def emit_wasm_ts_bridge(pv: core.ProjectVerifier, wasm_filename: str = "module.wasm") -> str:
    lines: List[str] = [
        f"/** Auto-generated zero-dependency WebAssembly TypeScript loader for NEX-0 v1.2 ({wasm_filename}) */",
        "",
        "export interface Nex0WasmExports {",
        "  memory: WebAssembly.Memory;",
        "  nex0_active_simd_bits: () => number;",
        "  axir_active_simd_bits: () => number;",
    ]
    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for fsig in mir.fns.values():
            if not fsig.exported:
                continue
            cname = core.c_ident(fsig.name)
            args: List[str] = []
            for p in fsig.params:
                if p.ty.is_buf() and p.ty.elem in pv.all_structs and pv.all_structs[p.ty.elem].is_soa:
                    for fnm, _ in pv.all_structs[p.ty.elem].fields:
                        args.append(f"{core.c_ident(p.name)}_{core.c_ident(fnm)}_ptr: number")
                elif p.ty.is_buf():
                    args.append(f"{core.c_ident(p.name)}_ptr: number")
                elif p.ty.name == "i64":
                    args.append(f"{core.c_ident(p.name)}: bigint")
                else:
                    args.append(f"{core.c_ident(p.name)}: number")
            ret_ts = "bigint" if fsig.ret_type.name == "i64" else ("void" if fsig.ret_type.name == "void" else "number")
            lines.append(f"  {cname}: ({', '.join(args)}) => {ret_ts};")
    lines.extend([
        "}",
        "",
        "async function resolveWasmBytes(wasmInput: BufferSource | Response | string): Promise<BufferSource> {",
        "  if (typeof wasmInput === 'string') {",
        "    const resp = await fetch(wasmInput);",
        "    if (!resp.ok) throw new Error(`NEX-0 WASM fetch failed (${resp.status}): ${wasmInput}`);",
        "    return resp.arrayBuffer();",
        "  }",
        "  if (wasmInput instanceof Response) {",
        "    if (!wasmInput.ok) throw new Error(`NEX-0 WASM response error (${wasmInput.status})`);",
        "    return wasmInput.arrayBuffer();",
        "  }",
        "  return wasmInput;",
        "}",
        "",
        "export async function loadNex0Wasm(wasmInput: BufferSource | Response | string) {",
        "  const bytes = await resolveWasmBytes(wasmInput);",
        "  const { instance } = await WebAssembly.instantiate(bytes, {});",
        "  const exports = instance.exports as unknown as Nex0WasmExports;",
        "  return {",
        "    exports,",
        "    u8View: (ptr: number, len: number) => new Uint8Array(exports.memory.buffer, ptr, len),",
        "    i32View: (ptr: number, len: number) => new Int32Array(exports.memory.buffer, ptr, len),",
        "    i64View: (ptr: number, len: number) => new BigInt64Array(exports.memory.buffer, ptr, len),",
        "    f32View: (ptr: number, len: number) => new Float32Array(exports.memory.buffer, ptr, len),",
        "    f64View: (ptr: number, len: number) => new Float64Array(exports.memory.buffer, ptr, len),",
        "  };",
        "}",
        "",
        "export function instantiateNex0WasmSync(module: WebAssembly.Module, memory?: WebAssembly.Memory) {",
        "  const mem = memory || new WebAssembly.Memory({ initial: 1 });",
        "  const { instance } = WebAssembly.instantiate(module, { env: { memory: mem } });",
        "  const exports = instance.exports as unknown as Nex0WasmExports;",
        "  let _buffer: ArrayBuffer = mem.buffer;",
        "  let _u8 = new Uint8Array(_buffer);",
        "  let _i32 = new Int32Array(_buffer);",
        "  let _i64 = new BigInt64Array(_buffer);",
        "  let _f32 = new Float32Array(_buffer);",
        "  let _f64 = new Float64Array(_buffer);",
        "  const _resync = () => {",
        "    if (exports.memory.buffer !== _buffer) {",
        "      _buffer = exports.memory.buffer;",
        "      _u8 = new Uint8Array(_buffer);",
        "      _i32 = new Int32Array(_buffer);",
        "      _i64 = new BigInt64Array(_buffer);",
        "      _f32 = new Float32Array(_buffer);",
        "      _f64 = new Float64Array(_buffer);",
        "    }",
        "  };",
        "  return {",
        "    exports,",
        "    memory: mem,",
        "    u8View: (ptr: number, len: number) => { _resync(); return _u8.subarray(ptr, ptr + len); },",
        "    i32View: (ptr: number, len: number) => { _resync(); return _i32.subarray(ptr, ptr + len); },",
        "    i64View: (ptr: number, len: number) => { _resync(); return _i64.subarray(ptr, ptr + len); },",
        "    f32View: (ptr: number, len: number) => { _resync(); return _f32.subarray(ptr, ptr + len); },",
        "    f64View: (ptr: number, len: number) => { _resync(); return _f64.subarray(ptr, ptr + len); },",
        "  };",
        "}",
        "",
    ])
    return "\n".join(lines)
