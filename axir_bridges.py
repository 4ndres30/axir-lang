#!/usr/bin/env python3
"""
AXIR v0.7 — TypeScript (`koffi`) & Rust (`Tauri v2` FFI) Bridge Generators
==========================================================================
Automatically emits ready-to-use, strongly-typed FFI bindings for:
  - TypeScript / Node.js (`*_bridge.ts` using `koffi`)
  - Rust / Tauri v2 (`*_ffi.rs` using `#[repr(C)]` + `extern "C"`)
"""

from __future__ import annotations
from typing import List
import axir_core as core


TS_TYPES = {
    "u8": "number", "i32": "number", "i64": "number",
    "f32": "number", "f64": "number", "bool": "boolean", "void": "void",
}
KOFFI_TYPES = {
    "u8": "uint8", "i32": "int32", "i64": "int64",
    "f32": "float", "f64": "double", "bool": "bool", "void": "void",
}
RUST_TYPES = {
    "u8": "u8", "i32": "i32", "i64": "i64",
    "f32": "f32", "f64": "f64", "bool": "bool", "void": "()",
}


def emit_typescript_bridge(pv: core.ProjectVerifier) -> str:
    lines: List[str] = [
        "/** Auto-generated zero-copy TypeScript/Node.js (koffi) bridge for AXIR v0.7 */",
        "import koffi from 'koffi';",
        "",
    ]

    # Interfaces & koffi struct/union definitions
    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for sname, sdef in mir.structs.items():
            if sdef.is_soa:
                lines.append(f"export interface {core.c_ident(sname)}SoA {{")
                for fnm, fty in sdef.fields:
                    arr_ty = "Float32Array" if fty == "f32" else ("Float64Array" if fty == "f64" else ("Uint8Array" if fty == "u8" else "Int32Array"))
                    lines.append(f"  {core.c_ident(fnm)}: {arr_ty};")
                lines.append("}\n")
            else:
                cname = core.c_ident(sname)
                lines.append(f"export interface {cname} {{")
                for fnm, fty in sdef.fields:
                    lines.append(f"  {core.c_ident(fnm)}: {TS_TYPES[fty]};")
                lines.append("}")
                fields_obj = ", ".join(f"{core.c_ident(fnm)}: '{KOFFI_TYPES[fty]}'" for fnm, fty in sdef.fields)
                lines.append(f"export const {cname}Type = koffi.struct('{cname}', {{ {fields_obj} }});\n")

        for uname, udef in mir.unions.items():
            cname = core.c_ident(uname)
            tags = " | ".join(str(i) for i in range(len(udef.variants)))
            lines.append(f"export const {cname}Tag = {{ " + ", ".join(f"{v[0]}: {i}" for i, v in enumerate(udef.variants)) + " } as const;")
            lines.append(f"export interface {cname} {{ tag: {tags}; data: Record<string, number | boolean>; }}")
            payload_obj = ", ".join(f"{core.c_ident(vn)}: '{KOFFI_TYPES[vty]}'" for vn, vty in udef.variants)
            lines.append(f"export const {cname}DataType = koffi.union('{cname}Data', {{ {payload_obj} }});")
            lines.append(f"export const {cname}Type = koffi.struct('{cname}', {{ tag: 'int32', data: {cname}DataType }});\n")

    lines.append("export function loadAxirLibrary(libPath: string) {")
    lines.append("  const lib = koffi.load(libPath);")
    lines.append("  return {")
    lines.append("    axir_active_simd_bits: lib.func('int32 axir_active_simd_bits()'),")
    for mname in pv.topo_order:
        for fname, sig in pv.modules[mname].fns.items():
            if not sig.exported:
                continue
            cname = core.c_ident(fname)
            ret = KOFFI_TYPES.get(sig.ret_type.name, core.c_ident(sig.ret_type.name))
            c_params = []
            for p in sig.params:
                if p.ty.is_buf():
                    if p.ty.elem in pv.all_structs and pv.all_structs[p.ty.elem].is_soa:
                        for fnm, fty in pv.all_structs[p.ty.elem].fields:
                            c_params.append(f"{KOFFI_TYPES[fty]}* {core.c_ident(p.name)}_{core.c_ident(fnm)}")
                    else:
                        el = KOFFI_TYPES.get(p.ty.elem, core.c_ident(p.ty.elem))
                        c_params.append(f"{el}* {core.c_ident(p.name)}")
                else:
                    pt = KOFFI_TYPES.get(p.ty.name, core.c_ident(p.ty.name))
                    c_params.append(f"{pt} {core.c_ident(p.name)}")
            lines.append(f"    {cname}: lib.func('{ret} {cname}({', '.join(c_params)})'),")
    lines.append("  };")
    lines.append("}\n")
    return "\n".join(lines)


def emit_rust_ffi(pv: core.ProjectVerifier) -> str:
    lines: List[str] = [
        "//! Auto-generated zero-overhead Rust / Tauri v2 FFI bindings for AXIR v0.7",
        "#![allow(non_camel_case_types, non_snake_case, dead_code)]",
        "",
    ]
    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for sname, sdef in mir.structs.items():
            if sdef.is_soa:
                continue
            cname = core.c_ident(sname)
            repr_attr = "#[repr(C, packed)]" if sdef.packed else "#[repr(C)]"
            lines.append("#[derive(Debug, Copy, Clone)]")
            lines.append(repr_attr)
            lines.append(f"pub struct {cname} {{")
            for fnm, fty in sdef.fields:
                lines.append(f"    pub {core.c_ident(fnm)}: {RUST_TYPES[fty]},")
            lines.append("}\n")

        for uname, udef in mir.unions.items():
            cname = core.c_ident(uname)
            lines.append("#[derive(Copy, Clone)]")
            lines.append("#[repr(C)]")
            lines.append(f"pub union {cname}Data {{")
            for vn, vty in udef.variants:
                lines.append(f"    pub {core.c_ident(vn)}: {RUST_TYPES[vty]},")
            lines.append("}")
            lines.append("#[derive(Copy, Clone)]")
            lines.append("#[repr(C)]")
            lines.append(f"pub struct {cname} {{")
            lines.append("    pub tag: i32,")
            lines.append(f"    pub data: {cname}Data,")
            lines.append("}\n")

    lines.append('extern "C" {')
    lines.append("    pub fn axir_active_simd_bits() -> i32;")
    for mname in pv.topo_order:
        for fname, sig in pv.modules[mname].fns.items():
            if not sig.exported:
                continue
            cname = core.c_ident(fname)
            r_params = []
            for p in sig.params:
                if p.ty.is_buf():
                    if p.ty.elem in pv.all_structs and pv.all_structs[p.ty.elem].is_soa:
                        mut_kw = "*const " if p.mode == "ref" else "*mut "
                        for fnm, fty in pv.all_structs[p.ty.elem].fields:
                            r_params.append(f"{core.c_ident(p.name)}_{core.c_ident(fnm)}: {mut_kw}{RUST_TYPES[fty]}")
                    else:
                        mut_kw = "*const " if p.mode == "ref" else "*mut "
                        el = RUST_TYPES.get(p.ty.elem, core.c_ident(p.ty.elem))
                        r_params.append(f"{core.c_ident(p.name)}: {mut_kw}{el}")
                else:
                    pt = RUST_TYPES.get(p.ty.name, core.c_ident(p.ty.name))
                    r_params.append(f"{core.c_ident(p.name)}: {pt}")
            ret = RUST_TYPES.get(sig.ret_type.name, core.c_ident(sig.ret_type.name))
            ret_str = "" if ret == "()" else f" -> {ret}"
            lines.append(f"    pub fn {cname}({', '.join(r_params)}){ret_str};")
    lines.append("}\n")
    return "\n".join(lines)
