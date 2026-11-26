#!/usr/bin/env python3
"""
AXIR v0.6 — Heterogeneous CPU+GPU OpenCL Emitter & Bridge Extension
===================================================================
Extends AXIR v0.5 (`axir_core.py`) with:
  - `OpenCLBackend`: lowers `@par` + `@soa` functions directly to OpenCL C
    kernels (`__kernel void <fn>_gpu(...)`) with `__global ... restrict`
  - Unified heterogeneous `emit_heterogeneous_bridge`: auto-generates a Python
    bridge that runs on GPU (via zero-install `axir_opencl_rt.py`) when
    available and automatically falls back to adaptive CPU SIMD (AVX-512 /
    AVX2+FMA / SSE) on CPU-only machines!
"""

from __future__ import annotations
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import axir_core as core  # noqa: E402
import axir_opencl_rt as ocl_rt  # noqa: E402

CL_TYPES = {"i32": "int", "i64": "long", "f32": "float", "f64": "double", "bool": "int", "void": "void"}


def detect_hardware_full() -> Dict[str, Any]:
    hw = core.detect_hardware()
    gpu = ocl_rt.detect_opencl_gpu()
    hw["opencl_gpu"] = gpu
    if gpu.get("available"):
        hw["recommended_execution"] = "gpu-opencl-with-cpu-fallback"
    else:
        hw["recommended_execution"] = f"cpu-{hw['recommended_profile']}"
    return hw


class OpenCLBackend:
    """Emits OpenCL C GPU kernels from verified AXIR @par functions (supporting @soa!)."""

    def __init__(self, pv: core.ProjectVerifier):
        self.pv = pv

    def _is_soa_param(self, sig: core.FnSig, var_name: str) -> Optional[core.StructDef]:
        for p in sig.params:
            if p.name == var_name and p.ty.is_buf() and p.ty.elem in self.pv.all_structs:
                sdef = self.pv.all_structs[p.ty.elem]
                if sdef.is_soa:
                    return sdef
        return None

    def emit_expr(self, node: Any, sig: core.FnSig) -> str:
        if isinstance(node, core.Atom):
            if node.kind == "INT":
                return f"((long){node.val}L)"
            if node.kind == "FLOAT":
                return repr(node.val) + "f" if self._uses_f32(sig) else repr(node.val)
            if node.kind == "SYM":
                return "1" if node.val == "true" else ("0" if node.val == "false" else core.c_ident(node.val))
        if isinstance(node, core.SList) and node.items:
            op = node.items[0].val
            if op in ("+", "-", "*", "/", "<", "<=", ">", ">=", "==", "!="):
                return f"({self.emit_expr(node.items[1], sig)} {op} {self.emit_expr(node.items[2], sig)})"
            if op == "max":
                return f"fmax({self.emit_expr(node.items[1], sig)}, {self.emit_expr(node.items[2], sig)})"
            if op == "min":
                return f"fmin({self.emit_expr(node.items[1], sig)}, {self.emit_expr(node.items[2], sig)})"
            if op == "fma":
                return f"fma({self.emit_expr(node.items[1], sig)}, {self.emit_expr(node.items[2], sig)}, {self.emit_expr(node.items[3], sig)})"
            if op in ("f32", "f64", "i32", "i64"):
                return f"(({CL_TYPES[op]})({self.emit_expr(node.items[1], sig)}))"
            if op == "if":
                return f"({self.emit_expr(node.items[1], sig)} ? {self.emit_expr(node.items[2], sig)} : {self.emit_expr(node.items[3], sig)})"
            if op == "load":
                return f"{core.c_ident(node.items[1].val)}[{self.emit_expr(node.items[2], sig)}]"
            if op == "field":
                bname, fnm = str(node.items[1].val), core.c_ident(str(node.items[3].val))
                idx = self.emit_expr(node.items[2], sig)
                if self._is_soa_param(sig, bname) is not None:
                    return f"{core.c_ident(bname)}_{fnm}[{idx}]"
                return f"{core.c_ident(bname)}[{idx}].{fnm}"
        return "0"

    def _uses_f32(self, sig: core.FnSig) -> bool:
        for p in sig.params:
            if p.ty.name == "f32" or (p.ty.is_buf() and p.ty.elem == "f32"):
                return True
            if p.ty.is_buf() and p.ty.elem in self.pv.all_structs:
                if any(fty == "f32" for _, fty in self.pv.all_structs[p.ty.elem].fields):
                    return True
        return False

    def emit_stmt(self, node: Any, indent: int, sig: core.FnSig) -> List[str]:
        pad = "  " * indent
        lines: List[str] = []
        if not isinstance(node, core.SList) or not node.items:
            return lines
        op = node.items[0].val
        if op == "let":
            ty = CL_TYPES.get(node.items[2].val, "float")
            lines.append(f"{pad}const {ty} {core.c_ident(node.items[1].val)} = {self.emit_expr(node.items[3], sig)};")
        elif op == "var":
            ty = CL_TYPES.get(node.items[2].val, "float")
            lines.append(f"{pad}{ty} {core.c_ident(node.items[1].val)} = {self.emit_expr(node.items[3], sig)};")
        elif op == "set":
            lines.append(f"{pad}{core.c_ident(node.items[1].val)} = {self.emit_expr(node.items[2], sig)};")
        elif op == "set-field":
            bname, fnm = str(node.items[1].val), core.c_ident(str(node.items[3].val))
            idx, val = self.emit_expr(node.items[2], sig), self.emit_expr(node.items[4], sig)
            if self._is_soa_param(sig, bname) is not None:
                lines.append(f"{pad}{core.c_ident(bname)}_{fnm}[{idx}] = {val};")
            else:
                lines.append(f"{pad}{core.c_ident(bname)}[{idx}].{fnm} = {val};")
        elif op == "when":
            lines.append(f"{pad}if ({self.emit_expr(node.items[1], sig)}) {{")
            for st in node.items[2:]:
                lines.extend(self.emit_stmt(st, indent + 1, sig))
            lines.append(f"{pad}}}")
        return lines

    def emit(self) -> Tuple[str, List[Dict[str, Any]]]:
        """Returns (opencl_source, kernel_metadata_list)."""
        out = ["/* Generated by AXIR v0.6 OpenCL GPU Backend (NVIDIA / AMD / Intel) */\n"]
        kernels_meta: List[Dict[str, Any]] = []

        for mname in self.pv.topo_order:
            for fname, sig in self.pv.modules[mname].fns.items():
                if not sig.exported or sig.effect != "@par":
                    continue
                # Extract top-level `let` constants + the `par-for` (either direct or inside `for s 0 steps`)
                pre_lets: List[Any] = []
                par_node: Optional[core.SList] = None
                for st in sig.body:
                    if isinstance(st, core.SList) and st.items:
                        if st.items[0].val == "let":
                            pre_lets.append(st)
                        elif st.items[0].val == "par-for":
                            par_node = st
                        elif st.items[0].val == "for":
                            for inner in st.items[4:]:
                                if isinstance(inner, core.SList) and inner.items and inner.items[0].val == "par-for":
                                    par_node = inner
                                    break
                if par_node is None:
                    continue

                # Build OpenCL kernel params (dropping `steps` since host enqueues `steps` times in VRAM!)
                cl_params: List[str] = []
                buf_params: List[str] = []
                scalar_params: List[Tuple[str, str]] = []
                for p in sig.params:
                    if p.name == "steps":
                        continue
                    if p.ty.is_buf():
                        if p.ty.elem in self.pv.all_structs and self.pv.all_structs[p.ty.elem].is_soa:
                            sdef = self.pv.all_structs[p.ty.elem]
                            qual = "const " if p.mode == "ref" else ""
                            for fnm, fty in sdef.fields:
                                cname = f"{core.c_ident(p.name)}_{core.c_ident(fnm)}"
                                cl_params.append(f"__global {qual}{CL_TYPES[fty]}* restrict {cname}")
                                buf_params.append(cname)
                        elif p.ty.elem in CL_TYPES:
                            qual = "const " if p.mode == "ref" else ""
                            cname = core.c_ident(p.name)
                            cl_params.append(f"__global {qual}{CL_TYPES[p.ty.elem]}* restrict {cname}")
                            buf_params.append(cname)
                    else:
                        cname = core.c_ident(p.name)
                        cl_params.append(f"{CL_TYPES[p.ty.name]} {cname}")
                        scalar_params.append((cname, p.ty.name))

                kname = f"{core.c_ident(fname)}_gpu"
                idx = core.c_ident(par_node.items[1].val)
                start = self.emit_expr(par_node.items[2], sig)
                end = self.emit_expr(par_node.items[3], sig)

                out.append(f"__kernel void {kname}({', '.join(cl_params)}) {{")
                out.append(f"  long {idx} = (long)get_global_id(0) + ({start});")
                out.append(f"  if ({idx} >= {end}) return;")
                for pl in pre_lets:
                    out.extend(self.emit_stmt(pl, 1, sig))
                for st in par_node.items[4:]:
                    out.extend(self.emit_stmt(st, 1, sig))
                out.append("}\n")

                kernels_meta.append({
                    "fn_name": fname,
                    "kernel_name": kname,
                    "buf_count": len(buf_params),
                    "scalar_params": scalar_params,
                })

        return "\n".join(out), kernels_meta


def emit_heterogeneous_bridge(pv: core.ProjectVerifier, cl_filename: Optional[str] = None) -> str:
    base_bridge = core.emit_python_bridge(pv)
    extra = f'''
# --- AXIR v0.6 Heterogeneous GPU (OpenCL) + Adaptive CPU Dispatcher ---
import sys as _sys
_sys.path.insert(0, {repr(SCRIPT_DIR)})
import axir_opencl_rt as _ocl_rt

def gpu_info():
    return _ocl_rt.detect_opencl_gpu()

def run_soa_gpu_or_cpu(cl_path: str, kernel_name: str, soa_obj, scalar_ctypes: list, n: int, steps: int = 1, cpu_fallback_fn=None, device: str = "auto"):
    """
    Runs an @soa kernel on GPU via zero-install OpenCL when available (device='auto' or 'gpu'),
    and falls back automatically to the adaptive CPU binary (AVX-512/AVX2/SSE) if no GPU exists!
    """
    _ginfo = _ocl_rt.detect_opencl_gpu()
    _arrs_tmp = [getattr(soa_obj, k) for k in vars(soa_obj) if hasattr(getattr(soa_obj, k), "nbytes")]
    _total_b = sum(a.nbytes for a in _arrs_tmp)
    _plan = _ocl_rt.estimate_dispatch_plan(_total_b, n, steps, _ginfo, os.cpu_count() or 8, 256)
    use_gpu = (device == "gpu") or (device == "auto" and _plan["chosen_device"] == "gpu")
    if use_gpu:
        try:
            with open(cl_path, "r", encoding="utf-8") as _f:
                _src = _f.read()
            _ctx = _ocl_rt.OpenCLContext()
            _arrs = [getattr(soa_obj, k) for k in vars(soa_obj) if hasattr(getattr(soa_obj, k), "nbytes")]
            _res = _ctx.run_soa_kernel(_src, kernel_name, _arrs, scalar_ctypes, n=n, steps=steps)
            _res["backend"] = "gpu-opencl"
            _res["dispatch_plan"] = _plan
            return _res
        except Exception as _e:
            if device == "gpu":
                raise
            # Seamless fallback to adaptive CPU!
    if cpu_fallback_fn is None:
        raise RuntimeError("GPU unavailable and no cpu_fallback_fn provided")
    import time as _t
    _t0 = _t.perf_counter()
    _ret = cpu_fallback_fn()
    _ms = round((_t.perf_counter() - _t0) * 1000.0, 3)
    return {{"backend": "cpu-adaptive-smart", "cpu_ms": _ms, "result": _ret, "dispatch_plan": _plan}}
'''
    return base_bridge + extra
