#!/usr/bin/env python3
"""
NEX-0 v1.2 — Unified OpenCL C GPU Backend (NVIDIA Turing / AMD / Intel)
=======================================================================
Lowers @par + @soa NEX-0 functions directly to OpenCL C kernels:
  - Supports u8 (uchar), i32 (int), i64 (long), f32 (float), f64 (double w/ cl_khr_fp64), bool
  - Emits 32-bit `int` thread/loop/buffer indices and `#pragma unroll` for Turing SM 7.5 register efficiency
  - Type-aware `fmax`/`fmin` (floats) vs `max`/`min` (integers), `fma`, `%`, `&&`, `||`, `!`
  - Emits `__global <type>* restrict` aligned column pointers + Turing `float4` SoA cosine kernels
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import nex0_core as core
import nex0_opencl_rt as ocl_rt

CL_TYPES: Dict[str, str] = {
    "u8": "uchar",
    "i32": "int",
    "i64": "long",
    "f32": "float",
    "f64": "double",
    "bool": "int",
    "void": "void",
}

emit_float4_soa_cosine_kernel = ocl_rt.build_float4_soa_cosine_kernel
pack_aos_to_float4_soa = ocl_rt.pack_aos_to_float4_soa


def detect_hardware_full() -> Dict[str, Any]:
    hw = core.detect_hardware()
    gpu = ocl_rt.detect_opencl_gpu()
    hw["opencl_gpu"] = gpu
    if gpu.get("available"):
        hw["recommended_execution"] = "gpu-opencl-with-cpu-fallback"
    else:
        hw["recommended_execution"] = f"cpu-{hw['recommended_profile']}"
    return hw


def _ast_contains_type(node: Any, target_ty: str) -> bool:
    if isinstance(node, core.Atom):
        return node.kind == "SYM" and str(node.val) == target_ty
    if isinstance(node, core.SList):
        return any(_ast_contains_type(child, target_ty) for child in node.items)
    return False


class OpenCLBackend:
    """Emits OpenCL C GPU kernels from verified NEX-0 v1.2 @par functions."""

    def __init__(self, pv: core.ProjectVerifier) -> None:
        self.pv = pv

    def _is_soa_param(self, sig: core.FnSig, var_name: str) -> Optional[core.StructDef]:
        for p in sig.params:
            if p.name == var_name and p.ty.is_buf() and p.ty.elem in self.pv.all_structs:
                sdef = self.pv.all_structs[p.ty.elem]
                if sdef.is_soa:
                    return sdef
        return None

    def _uses_f64(self, sig: core.FnSig) -> bool:
        if sig.ret_type.name == "f64":
            return True
        for p in sig.params:
            if p.ty.name == "f64" or p.ty.elem == "f64":
                return True
            if p.ty.is_buf() and p.ty.elem in self.pv.all_structs:
                if any(fty == "f64" for _, fty in self.pv.all_structs[p.ty.elem].fields):
                    return True
        return any(_ast_contains_type(st, "f64") for st in sig.body)

    def _infer_is_float(self, node: Any, sig: core.FnSig, env: Dict[str, str]) -> bool:
        if isinstance(node, core.Atom):
            if node.kind == "FLOAT":
                return True
            if node.kind == "SYM":
                ty = env.get(str(node.val), "")
                return ty in ("f32", "f64")
            return False
        if not isinstance(node, core.SList) or not node.items:
            return False
        op = str(node.items[0].val)
        if op in ("f32", "f64", "fma"):
            return True
        if op in ("u8", "i32", "i64", "bool", "not", "and", "or", "==", "!=", "<", "<=", ">", ">="):
            return False
        if op == "load" and len(node.items) >= 2:
            bty = env.get(f"@buf:{node.items[1].val}", "")
            return bty in ("f32", "f64")
        if op == "field" and len(node.items) >= 4:
            bname = str(node.items[1].val)
            fname = str(node.items[3].val)
            for p in sig.params:
                if p.name == bname and p.ty.is_buf() and p.ty.elem in self.pv.all_structs:
                    fty = self.pv.all_structs[p.ty.elem].field_type(fname)
                    return fty in ("f32", "f64")
            return False
        return any(self._infer_is_float(ch, sig, env) for ch in node.items[1:])

    def emit_expr(
        self,
        node: Any,
        sig: core.FnSig,
        env: Optional[Dict[str, str]] = None,
        prefer_f64: bool = False,
    ) -> str:
        local_env = env if env is not None else {}
        if isinstance(node, core.Atom):
            if node.kind == "INT":
                ival = int(node.val)
                if -2147483648 <= ival <= 2147483647:
                    return str(ival)
                return f"((long){ival}L)"
            if node.kind == "FLOAT":
                raw = repr(float(node.val))
                if "." not in raw and "e" not in raw.lower():
                    raw = f"{raw}.0"
                use_double = prefer_f64 or (self._uses_f64(sig) and not _ast_contains_type(sig.raw_node, "f32"))
                return raw if use_double else f"{raw}f"
            if node.kind == "SYM":
                s = str(node.val)
                if s == "true":
                    return "1"
                if s == "false":
                    return "0"
                return core.c_ident(s)
        if not isinstance(node, core.SList) or not node.items:
            return "0"
        op = str(node.items[0].val)
        if op in CL_TYPES and op != "void" and len(node.items) >= 2:
            inner = self.emit_expr(node.items[1], sig, local_env, prefer_f64=(op == "f64"))
            return f"(({CL_TYPES[op]})({inner}))"
        if op == "not" and len(node.items) >= 2:
            return f"(!({self.emit_expr(node.items[1], sig, local_env, prefer_f64)}))"
        if op == "and" and len(node.items) >= 3:
            return f"({self.emit_expr(node.items[1], sig, local_env, prefer_f64)} && {self.emit_expr(node.items[2], sig, local_env, prefer_f64)})"
        if op == "or" and len(node.items) >= 3:
            return f"({self.emit_expr(node.items[1], sig, local_env, prefer_f64)} || {self.emit_expr(node.items[2], sig, local_env, prefer_f64)})"
        if op in ("+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!=") and len(node.items) >= 3:
            return f"({self.emit_expr(node.items[1], sig, local_env, prefer_f64)} {op} {self.emit_expr(node.items[2], sig, local_env, prefer_f64)})"
        if op in ("max", "min") and len(node.items) >= 3:
            a_expr = self.emit_expr(node.items[1], sig, local_env, prefer_f64)
            b_expr = self.emit_expr(node.items[2], sig, local_env, prefer_f64)
            is_fl = self._infer_is_float(node.items[1], sig, local_env) or self._infer_is_float(node.items[2], sig, local_env)
            fn_cl = f"f{op}" if is_fl else op
            return f"{fn_cl}({a_expr}, {b_expr})"
        if op == "fma" and len(node.items) >= 4:
            return (
                f"fma({self.emit_expr(node.items[1], sig, local_env, prefer_f64)}, "
                f"{self.emit_expr(node.items[2], sig, local_env, prefer_f64)}, "
                f"{self.emit_expr(node.items[3], sig, local_env, prefer_f64)})"
            )
        if op == "if" and len(node.items) >= 4:
            return (
                f"({self.emit_expr(node.items[1], sig, local_env, prefer_f64)} ? "
                f"{self.emit_expr(node.items[2], sig, local_env, prefer_f64)} : "
                f"{self.emit_expr(node.items[3], sig, local_env, prefer_f64)})"
            )
        if op == "load" and len(node.items) >= 3:
            return f"{core.c_ident(str(node.items[1].val))}[(int)({self.emit_expr(node.items[2], sig, local_env)})]"
        if op == "field" and len(node.items) >= 4:
            bname = str(node.items[1].val)
            idx = f"(int)({self.emit_expr(node.items[2], sig, local_env)})"
            fnm = core.c_ident(str(node.items[3].val))
            if self._is_soa_param(sig, bname):
                return f"{core.c_ident(bname)}_{fnm}[{idx}]"
            return f"{core.c_ident(bname)}[{idx}].{fnm}"
        return "0"

    def emit_stmt(
        self,
        node: core.SList,
        indent: int,
        sig: core.FnSig,
        env: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        if not isinstance(node, core.SList) or not node.items:
            return []
        local_env = env if env is not None else {}
        pad = "  " * indent
        op = str(node.items[0].val)
        lines: List[str] = []
        if op in ("let", "var") and len(node.items) >= 4:
            raw_vname = str(node.items[1].val)
            vname = core.c_ident(raw_vname)
            nex_ty = str(node.items[2].val)
            local_env[raw_vname] = nex_ty
            cl_ty = CL_TYPES.get(nex_ty, "float")
            qual = "const " if op == "let" else ""
            lines.append(
                f"{pad}{qual}{cl_ty} {vname} = {self.emit_expr(node.items[3], sig, local_env, prefer_f64=(nex_ty == 'f64'))};"
            )
        elif op == "set" and len(node.items) >= 3:
            raw_vname = str(node.items[1].val)
            nex_ty = local_env.get(raw_vname, "")
            lines.append(
                f"{pad}{core.c_ident(raw_vname)} = {self.emit_expr(node.items[2], sig, local_env, prefer_f64=(nex_ty == 'f64'))};"
            )
        elif op == "store" and len(node.items) >= 4:
            raw_bname = str(node.items[1].val)
            elem_ty = local_env.get(f"@buf:{raw_bname}", "")
            lines.append(
                f"{pad}{core.c_ident(raw_bname)}[(int)({self.emit_expr(node.items[2], sig, local_env)})] = "
                f"{self.emit_expr(node.items[3], sig, local_env, prefer_f64=(elem_ty == 'f64'))};"
            )
        elif op == "set-field" and len(node.items) >= 5:
            bname = str(node.items[1].val)
            idx = f"(int)({self.emit_expr(node.items[2], sig, local_env)})"
            raw_fnm = str(node.items[3].val)
            fnm = core.c_ident(raw_fnm)
            sdef = self._is_soa_param(sig, bname)
            fty = sdef.field_type(raw_fnm) if sdef is not None else None
            val = self.emit_expr(node.items[4], sig, local_env, prefer_f64=(fty == "f64"))
            if sdef is not None:
                lines.append(f"{pad}{core.c_ident(bname)}_{fnm}[{idx}] = {val};")
            else:
                lines.append(f"{pad}{core.c_ident(bname)}[{idx}].{fnm} = {val};")
        elif op == "when" and len(node.items) >= 3:
            lines.append(f"{pad}if ({self.emit_expr(node.items[1], sig, local_env)}) {{")
            branch_env = dict(local_env)
            for st in node.items[2:]:
                lines.extend(self.emit_stmt(st, indent + 1, sig, branch_env))
            lines.append(f"{pad}}}")
        elif op == "if" and len(node.items) >= 3:
            lines.append(f"{pad}if ({self.emit_expr(node.items[1], sig, local_env)}) {{")
            lines.extend(self.emit_stmt(node.items[2], indent + 1, sig, dict(local_env)))
            if len(node.items) >= 4:
                lines.append(f"{pad}}} else {{")
                lines.extend(self.emit_stmt(node.items[3], indent + 1, sig, dict(local_env)))
            lines.append(f"{pad}}}")
        elif op == "for" and len(node.items) >= 5:
            raw_fvar = str(node.items[1].val)
            fvar = core.c_ident(raw_fvar)
            fstart = self.emit_expr(node.items[2], sig, local_env)
            fend = self.emit_expr(node.items[3], sig, local_env)
            unroll = (
                "#pragma unroll 16"
                if (isinstance(node.items[3], core.Atom) and node.items[3].kind == "INT")
                else "#pragma unroll 8"
            )
            lines.append(f"{pad}{unroll}")
            lines.append(f"{pad}for (int {fvar} = (int)({fstart}); {fvar} < (int)({fend}); ++{fvar}) {{")
            loop_env = dict(local_env)
            loop_env[raw_fvar] = "i32"
            for st in node.items[4:]:
                lines.extend(self.emit_stmt(st, indent + 1, sig, loop_env))
            lines.append(f"{pad}}}")
        return lines

    def emit(self) -> Tuple[str, List[Dict[str, Any]]]:
        needs_fp64 = False
        kernel_blocks: List[str] = []
        kernels_meta: List[Dict[str, Any]] = []

        for mname in self.pv.topo_order:
            mir = self.pv.modules[mname]
            for fname, sig in mir.fns.items():
                if not sig.exported or sig.effect != "@par":
                    continue
                pre_lets: List[core.SList] = []
                par_node: Optional[core.SList] = None
                for st in sig.body:
                    if not isinstance(st, core.SList) or not st.items:
                        continue
                    head = str(st.items[0].val)
                    if head == "let":
                        pre_lets.append(st)
                    elif head == "par-for":
                        par_node = st
                        break
                    elif head == "for":
                        for inner in st.items[4:]:
                            if isinstance(inner, core.SList) and inner.items and str(inner.items[0].val) == "par-for":
                                par_node = inner
                                break
                        if par_node is not None:
                            break
                if par_node is None:
                    continue

                fn_uses_fp64 = self._uses_f64(sig)
                if fn_uses_fp64:
                    needs_fp64 = True

                cl_params: List[str] = []
                buf_params: List[str] = []
                scalar_params: List[Tuple[str, str]] = []
                env: Dict[str, str] = {}
                for p in sig.params:
                    if p.name == "steps":
                        continue
                    if p.ty.is_buf() and p.ty.elem in self.pv.all_structs and self.pv.all_structs[p.ty.elem].is_soa:
                        sdef = self.pv.all_structs[p.ty.elem]
                        qual = "const " if p.mode == "ref" else ""
                        for fnm, fty in sdef.fields:
                            cname = f"{core.c_ident(p.name)}_{core.c_ident(fnm)}"
                            cl_params.append(f"__global {qual}{CL_TYPES[fty]}* restrict {cname}")
                            buf_params.append(cname)
                    elif p.ty.is_buf() and p.ty.elem in CL_TYPES:
                        qual = "const " if p.mode == "ref" else ""
                        cname = core.c_ident(p.name)
                        cl_params.append(f"__global {qual}{CL_TYPES[p.ty.elem]}* restrict {cname}")
                        buf_params.append(cname)
                        env[f"@buf:{p.name}"] = p.ty.elem
                    else:
                        cname = core.c_ident(p.name)
                        cl_ty = CL_TYPES.get(p.ty.name, "long")
                        cl_params.append(f"{cl_ty} {cname}")
                        scalar_params.append((cname, p.ty.name))
                        env[p.name] = p.ty.name

                kname = f"{core.c_ident(fname)}_gpu"
                raw_ivar = str(par_node.items[1].val)
                ivar = core.c_ident(raw_ivar)
                start = self.emit_expr(par_node.items[2], sig, env)
                end = self.emit_expr(par_node.items[3], sig, env)
                env[raw_ivar] = "i32"

                lines = [
                    f"__kernel void {kname}({', '.join(cl_params)}) {{",
                    f"  const int {ivar} = (int)get_global_id(0) + (int)({start});",
                    f"  if ({ivar} >= (int)({end})) return;",
                ]
                for pl in pre_lets:
                    lines.extend(self.emit_stmt(pl, 1, sig, env))
                for st in par_node.items[4:]:
                    lines.extend(self.emit_stmt(st, 1, sig, env))
                lines.append("}\n")
                kernel_blocks.append("\n".join(lines))
                kernels_meta.append({
                    "fn_name": fname,
                    "kernel_name": kname,
                    "buf_count": len(buf_params),
                    "scalar_params": scalar_params,
                    "uses_fp64": fn_uses_fp64,
                })

        header = ["/* Generated by NEX-0 v1.2 OpenCL GPU Backend (NVIDIA Turing / AMD / Intel) */"]
        if needs_fp64:
            header.append("#ifdef cl_khr_fp64")
            header.append("#pragma OPENCL EXTENSION cl_khr_fp64 : enable")
            header.append("#endif")
        header.append("")
        return "\n".join(header + kernel_blocks), kernels_meta
