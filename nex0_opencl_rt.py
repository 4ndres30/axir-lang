#!/usr/bin/env python3
"""
NEX-0 v1.2 — Zero-Install OpenCL GPU Runtime (Persistent Context + Disk Binary Cache + VRAM Arena)
==================================================================================================
Uses native OS OpenCL.dll / libOpenCL.so.1 / OpenCL.framework via ctypes (zero pip deps).
Features:
  - Complete 64-bit safe ctypes signatures (argtypes + restype) for all 24 OpenCL C-ABI functions
  - Persistent global OpenCLContext singleton with deterministic close()/release() & context manager
  - Two-tier SHA-256 kernel cache: RAM + on-disk compiled OpenCL binaries (.cache/nex0_cl/)
    keyed by source + device/driver identity, with transparent JIT fallback on binary failure
  - PCIe-aware dispatch cost estimator (CPU SIMD vs GPU OpenCL)
  - PersistentSoAArena with deterministic VRAM lifecycle (__enter__/__exit__/close/release/__del__)
"""

from __future__ import annotations

import array
import ctypes
import hashlib
import os
import platform
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

CL_SUCCESS = 0
CL_DEVICE_TYPE_GPU = 1 << 2
CL_DEVICE_NAME = 0x102B
CL_DEVICE_VENDOR = 0x102C
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
CL_DEVICE_LOCAL_MEM_SIZE = 0x1023
CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004
CL_DEVICE_EXTENSIONS = 0x1030
CL_DRIVER_VERSION = 0x102D

CL_MEM_READ_WRITE = 1 << 0
CL_MEM_WRITE_ONLY = 1 << 1
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_COPY_HOST_PTR = 1 << 5

CL_PROGRAM_NUM_DEVICES = 0x1162
CL_PROGRAM_DEVICES = 0x1163
CL_PROGRAM_BINARY_SIZES = 0x1165
CL_PROGRAM_BINARIES = 0x1166
CL_PROGRAM_BUILD_STATUS = 0x1181
CL_PROGRAM_BUILD_LOG = 0x1183

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_DEFAULT_CL_CACHE_DIR = os.path.join(_REPO_ROOT, ".cache", "nex0_cl")

REQUIRED_OPENCL_SYMBOLS: Tuple[str, ...] = (
    "clGetPlatformIDs",
    "clGetDeviceIDs",
    "clGetDeviceInfo",
    "clCreateContext",
    "clCreateCommandQueue",
    "clCreateProgramWithSource",
    "clCreateProgramWithBinary",
    "clBuildProgram",
    "clGetProgramInfo",
    "clGetProgramBuildInfo",
    "clCreateKernel",
    "clCreateBuffer",
    "clSetKernelArg",
    "clEnqueueWriteBuffer",
    "clEnqueueNDRangeKernel",
    "clEnqueueReadBuffer",
    "clFlush",
    "clFinish",
    "clReleaseMemObject",
    "clReleaseKernel",
    "clReleaseProgram",
    "clReleaseCommandQueue",
    "clReleaseContext",
    "clReleaseEvent",
)

_OPENCL_LIB: Optional[Any] = None
_GLOBAL_CTX: Optional["OpenCLContext"] = None
_CACHED_GPU_INFO: Optional[Dict[str, Any]] = None


def _default_cache_dir() -> str:
    return os.environ.get("NEX0_CL_CACHE_DIR") or _DEFAULT_CL_CACHE_DIR


def _configure_opencl_signatures(lib: Any) -> None:
    """Declares explicit 64-bit safe C-ABI / WinDLL stdcall argtypes and restype for all OpenCL functions."""
    c_void_p = ctypes.c_void_p
    c_int32 = ctypes.c_int32
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_size_t = ctypes.c_size_t
    c_char_p = ctypes.c_char_p
    p_void_p = ctypes.POINTER(c_void_p)
    p_int32 = ctypes.POINTER(c_int32)
    p_uint32 = ctypes.POINTER(c_uint32)
    p_size_t = ctypes.POINTER(c_size_t)
    p_char_p = ctypes.POINTER(c_char_p)

    signatures: Dict[str, Tuple[List[Any], Any]] = {
        "clGetPlatformIDs": ([c_uint32, p_void_p, p_uint32], c_int32),
        "clGetDeviceIDs": ([c_void_p, c_uint64, c_uint32, p_void_p, p_uint32], c_int32),
        "clGetDeviceInfo": ([c_void_p, c_uint32, c_size_t, c_void_p, p_size_t], c_int32),
        "clCreateContext": ([c_void_p, c_uint32, p_void_p, c_void_p, c_void_p, p_int32], c_void_p),
        "clCreateCommandQueue": ([c_void_p, c_void_p, c_uint64, p_int32], c_void_p),
        "clCreateProgramWithSource": ([c_void_p, c_uint32, p_char_p, p_size_t, p_int32], c_void_p),
        "clCreateProgramWithBinary": (
            [c_void_p, c_uint32, p_void_p, p_size_t, p_void_p, p_int32, p_int32],
            c_void_p,
        ),
        "clBuildProgram": ([c_void_p, c_uint32, p_void_p, c_char_p, c_void_p, c_void_p], c_int32),
        "clGetProgramInfo": ([c_void_p, c_uint32, c_size_t, c_void_p, p_size_t], c_int32),
        "clGetProgramBuildInfo": ([c_void_p, c_void_p, c_uint32, c_size_t, c_void_p, p_size_t], c_int32),
        "clCreateKernel": ([c_void_p, c_char_p, p_int32], c_void_p),
        "clCreateBuffer": ([c_void_p, c_uint64, c_size_t, c_void_p, p_int32], c_void_p),
        "clSetKernelArg": ([c_void_p, c_uint32, c_size_t, c_void_p], c_int32),
        "clEnqueueWriteBuffer": (
            [c_void_p, c_void_p, c_uint32, c_size_t, c_size_t, c_void_p, c_uint32, p_void_p, p_void_p],
            c_int32,
        ),
        "clEnqueueNDRangeKernel": (
            [c_void_p, c_void_p, c_uint32, p_size_t, p_size_t, p_size_t, c_uint32, p_void_p, p_void_p],
            c_int32,
        ),
        "clEnqueueReadBuffer": (
            [c_void_p, c_void_p, c_uint32, c_size_t, c_size_t, c_void_p, c_uint32, p_void_p, p_void_p],
            c_int32,
        ),
        "clFlush": ([c_void_p], c_int32),
        "clFinish": ([c_void_p], c_int32),
        "clReleaseMemObject": ([c_void_p], c_int32),
        "clReleaseKernel": ([c_void_p], c_int32),
        "clReleaseProgram": ([c_void_p], c_int32),
        "clReleaseCommandQueue": ([c_void_p], c_int32),
        "clReleaseContext": ([c_void_p], c_int32),
        "clReleaseEvent": ([c_void_p], c_int32),
    }

    for sym_name, (argtypes, restype) in signatures.items():
        fn = getattr(lib, sym_name)
        fn.argtypes = argtypes
        fn.restype = restype


def _load_opencl() -> Optional[Any]:
    global _OPENCL_LIB
    if os.environ.get("NEX0_DISABLE_OPENCL") == "1":
        return None
    if _OPENCL_LIB is not None:
        return _OPENCL_LIB
    sys_name = platform.system()
    candidates = (
        ["OpenCL.dll"]
        if sys_name == "Windows"
        else (
            ["/System/Library/Frameworks/OpenCL.framework/OpenCL"]
            if sys_name == "Darwin"
            else ["libOpenCL.so.1", "libOpenCL.so"]
        )
    )
    loader = ctypes.WinDLL if sys_name == "Windows" else ctypes.CDLL
    for name in candidates:
        try:
            lib = loader(name)
            _configure_opencl_signatures(lib)
            _OPENCL_LIB = lib
            return lib
        except (OSError, AttributeError):
            continue
    return None


def _get_device_str(lib: Any, dev: ctypes.c_void_p, param: int) -> str:
    sz = ctypes.c_size_t(0)
    if lib.clGetDeviceInfo(dev, param, 0, None, ctypes.byref(sz)) != CL_SUCCESS or sz.value == 0:
        return ""
    buf = ctypes.create_string_buffer(sz.value)
    if lib.clGetDeviceInfo(dev, param, sz.value, buf, None) != CL_SUCCESS:
        return ""
    return buf.value.decode("utf-8", errors="ignore").strip()


def _gpu_rank(gpu: Dict[str, Any]) -> Tuple[int, int, float]:
    """
    Prioritizes discrete dedicated GPUs (NVIDIA / AMD) over integrated GPUs (Intel UHD/Iris),
    even when integrated GPUs report more Execution Units than discrete Compute Units.
    """
    vendor = str(gpu.get("vendor", "")).lower()
    name = str(gpu.get("name", "")).lower()
    text = f"{vendor} {name}"
    is_integrated = any(tok in text for tok in ("intel", "uhd", "iris", "hd graphics", "integrated"))
    is_discrete = (not is_integrated) and any(
        tok in text for tok in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla", "amd", "radeon", "rx ")
    )
    tier = 2 if is_discrete else (0 if is_integrated else 1)
    return (tier, int(gpu.get("compute_units", 0)), float(gpu.get("vram_mb", 0.0)))


def detect_opencl_gpu(refresh: bool = False) -> Dict[str, Any]:
    global _CACHED_GPU_INFO
    if os.environ.get("NEX0_DISABLE_OPENCL") == "1":
        return {"available": False, "reason": "OpenCL disabled via NEX0_DISABLE_OPENCL=1"}
    if _CACHED_GPU_INFO is not None and not refresh:
        return _CACHED_GPU_INFO
    lib = _load_opencl()
    if lib is None:
        return {"available": False, "reason": "OpenCL runtime library not found"}
    try:
        num_p = ctypes.c_uint32(0)
        if lib.clGetPlatformIDs(0, None, ctypes.byref(num_p)) != CL_SUCCESS or num_p.value == 0:
            res: Dict[str, Any] = {"available": False, "reason": "No OpenCL platforms detected"}
            _CACHED_GPU_INFO = res
            return res
        platforms = (ctypes.c_void_p * num_p.value)()
        if lib.clGetPlatformIDs(num_p.value, platforms, None) != CL_SUCCESS:
            return {"available": False, "reason": "clGetPlatformIDs enumeration failed"}

        gpus: List[Dict[str, Any]] = []
        for p in platforms:
            if not p:
                continue
            num_d = ctypes.c_uint32(0)
            rc = lib.clGetDeviceIDs(ctypes.c_void_p(p), CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(num_d))
            if rc != CL_SUCCESS or num_d.value == 0:
                continue
            devs = (ctypes.c_void_p * num_d.value)()
            if lib.clGetDeviceIDs(ctypes.c_void_p(p), CL_DEVICE_TYPE_GPU, num_d.value, devs, None) != CL_SUCCESS:
                continue
            for d in devs:
                if not d:
                    continue
                dp = ctypes.c_void_p(d)
                cu = ctypes.c_uint32(0)
                mem = ctypes.c_uint64(0)
                lmem = ctypes.c_uint64(0)
                wg = ctypes.c_size_t(0)
                lib.clGetDeviceInfo(dp, CL_DEVICE_MAX_COMPUTE_UNITS, ctypes.sizeof(cu), ctypes.byref(cu), None)
                lib.clGetDeviceInfo(dp, CL_DEVICE_GLOBAL_MEM_SIZE, ctypes.sizeof(mem), ctypes.byref(mem), None)
                lib.clGetDeviceInfo(dp, CL_DEVICE_LOCAL_MEM_SIZE, ctypes.sizeof(lmem), ctypes.byref(lmem), None)
                lib.clGetDeviceInfo(dp, CL_DEVICE_MAX_WORK_GROUP_SIZE, ctypes.sizeof(wg), ctypes.byref(wg), None)
                exts = _get_device_str(lib, dp, CL_DEVICE_EXTENSIONS)
                gpus.append({
                    "name": _get_device_str(lib, dp, CL_DEVICE_NAME),
                    "vendor": _get_device_str(lib, dp, CL_DEVICE_VENDOR),
                    "driver_version": _get_device_str(lib, dp, CL_DRIVER_VERSION),
                    "compute_units": int(cu.value),
                    "vram_mb": round(mem.value / (1024.0 * 1024.0), 1),
                    "local_mem_kb": round(lmem.value / 1024.0, 1),
                    "max_work_group_size": int(wg.value),
                    "fp64_supported": "cl_khr_fp64" in exts,
                })
        if not gpus:
            res = {"available": False, "reason": "No OpenCL GPU devices found"}
            _CACHED_GPU_INFO = res
            return res
        best = max(gpus, key=_gpu_rank)
        res = {"available": True, "gpu_count": len(gpus), "primary_gpu": best, "gpus": gpus}
        _CACHED_GPU_INFO = res
        return res
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def estimate_dispatch_plan(
    total_bytes: int,
    n: int,
    steps: int,
    gpu_info: Dict[str, Any],
    cpu_cores: int = 8,
    simd_bits: int = 256,
) -> Dict[str, Any]:
    """PCIe-aware cost model deciding between GPU OpenCL and adaptive CPU SIMD."""
    if not gpu_info.get("available"):
        return {
            "chosen_device": "cpu",
            "reason": "no_opencl_gpu",
            "total_bytes": total_bytes,
            "n": n,
            "steps": steps,
        }
    pcie_bw_bytes_per_ms = 6.0e6  # ~6 GB/s conservative PCIe Gen3 effective roundtrip
    pcie_roundtrip_ms = (2.0 * total_bytes) / pcie_bw_bytes_per_ms + 0.25

    lanes = max(4, simd_bits // 32)
    cpu_ops_per_ms = max(1, cpu_cores) * lanes * 4.5e5
    est_ops = max(1, n) * max(1, steps) * 10.0
    est_cpu_ms = est_ops / cpu_ops_per_ms

    cu = gpu_info.get("primary_gpu", {}).get("compute_units", 8)
    gpu_ops_per_ms = max(1, cu) * 1.2e7
    est_gpu_compute_ms = est_ops / gpu_ops_per_ms
    est_gpu_total_ms = pcie_roundtrip_ms + est_gpu_compute_ms

    chosen = "gpu" if (est_gpu_total_ms < est_cpu_ms and n >= 16384 and steps >= 4) else "cpu"
    return {
        "chosen_device": chosen,
        "est_cpu_ms": round(est_cpu_ms, 3),
        "est_gpu_compute_ms": round(est_gpu_compute_ms, 3),
        "est_pcie_ms": round(pcie_roundtrip_ms, 3),
        "est_gpu_total_ms": round(est_gpu_total_ms, 3),
        "total_bytes": total_bytes,
        "n": n,
        "steps": steps,
    }


def _array_ptr_and_nbytes(arr: Any) -> Tuple[ctypes.c_void_p, int]:
    if hasattr(arr, "ctypes") and hasattr(arr, "nbytes"):
        nbytes = int(arr.nbytes)
        if nbytes <= 0:
            raise ValueError("OpenCL buffer array must have nbytes > 0")
        return ctypes.c_void_p(arr.ctypes.data), nbytes
    if isinstance(arr, array.array):
        addr, count = arr.buffer_info()
        nbytes = count * arr.itemsize
        if nbytes <= 0:
            raise ValueError("OpenCL array.array must have nbytes > 0")
        return ctypes.c_void_p(addr), nbytes
    nbytes = ctypes.sizeof(arr)
    if nbytes <= 0:
        raise ValueError("OpenCL ctypes buffer must have sizeof > 0")
    buf = ctypes.cast(arr, ctypes.c_void_p)
    return buf, nbytes


def build_float4_soa_cosine_kernel(
    dim: int,
    kernel_name: str = "cosine_arena_bench",
    unroll: int = 8,
) -> str:
    """
    Emits a Turing-optimized (SM 7.5) OpenCL C kernel using 32-bit int indices,
    128-bit coalesced float4 SoA loads, #pragma unroll, and IEEE-754 fma().
    Uses workgroup __local memory when dim <= 4096 (<= 16 KB shared mem).
    """
    dim_i = int(dim)
    if dim_i <= 0:
        raise ValueError(f"Invalid embedding dimension: {dim}")
    unroll_i = max(1, int(unroll))
    if dim_i <= 4096:
        return f"""
#define NEX0_SOA_DIM {dim_i}
__kernel void {kernel_name}(__global const float4* restrict corpus4,
                            __global const float* restrict query,
                            __global float4* restrict scores4,
                            const int n_vec4) {{
    __local float sq[NEX0_SOA_DIM];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    for (int k = lid; k < NEX0_SOA_DIM; k += lsz) {{
        sq[k] = query[k];
    }}
    barrier(CLK_LOCAL_MEM_FENCE);

    const int tid = (int)get_global_id(0);
    if (tid >= n_vec4) return;

    float4 acc = (float4)(0.0f);
    #pragma unroll {unroll_i}
    for (int d = 0; d < NEX0_SOA_DIM; ++d) {{
        acc = fma(corpus4[d * n_vec4 + tid], (float4)(sq[d]), acc);
    }}
    scores4[tid] = acc;
}}
"""
    return f"""
#define NEX0_SOA_DIM {dim_i}
__kernel void {kernel_name}(__global const float4* restrict corpus4,
                            __global const float* restrict query,
                            __global float4* restrict scores4,
                            const int n_vec4) {{
    const int tid = (int)get_global_id(0);
    if (tid >= n_vec4) return;

    float4 acc = (float4)(0.0f);
    #pragma unroll {unroll_i}
    for (int d = 0; d < NEX0_SOA_DIM; ++d) {{
        acc = fma(corpus4[d * n_vec4 + tid], (float4)(query[d]), acc);
    }}
    scores4[tid] = acc;
}}
"""


def pack_aos_to_float4_soa(
    corpus_aos: Sequence[float],
    n_docs: int,
    dim: int,
) -> ctypes.Array[ctypes.c_float]:
    """
    Packs row-major AoS embeddings [n_docs, dim] into 128-bit coalesced float4 SoA
    layout [dim, n_vec4, 4] where corpus4[d * n_vec4 + tid] holds 4 consecutive docs.
    """
    n_docs_i = int(n_docs)
    dim_i = int(dim)
    if n_docs_i <= 0 or dim_i <= 0:
        raise ValueError("n_docs and dim must be positive integers")
    expected = n_docs_i * dim_i
    if len(corpus_aos) < expected:
        raise ValueError(f"corpus_aos length {len(corpus_aos)} < expected {expected}")

    n_vec4 = (n_docs_i + 3) // 4
    padded_docs = n_vec4 * 4
    total_floats = padded_docs * dim_i

    aos_arr = corpus_aos if isinstance(corpus_aos, array.array) and corpus_aos.typecode == "f" else array.array("f", corpus_aos[:expected])
    soa_arr = array.array("f", [0.0]) * total_floats
    for d in range(dim_i):
        base = d * padded_docs
        soa_arr[base : base + n_docs_i] = aos_arr[d:expected:dim_i]
    return (ctypes.c_float * total_floats).from_buffer_copy(soa_arr)


class OpenCLContext:
    """
    Persistent OpenCL GPU context with two-tier SHA-256 kernel cache:
      1) In-memory compiled cl_program + cl_kernel dictionary
      2) On-disk compiled OpenCL binary cache (.cache/nex0_cl/<sha256>.bin)
         with transparent fallback to JIT source compilation on corruption/driver change.
    """

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        self.lib: Optional[Any] = None
        self.device = ctypes.c_void_p(None)
        self.ctx = ctypes.c_void_p(None)
        self.queue = ctypes.c_void_p(None)
        self._program_cache: Dict[str, Tuple[ctypes.c_void_p, Dict[str, ctypes.c_void_p]]] = {}
        self._closed: bool = False
        self.cache_dir: str = os.path.abspath(cache_dir or _default_cache_dir())
        self.mem_cache_hits: int = 0
        self.disk_cache_hits: int = 0
        self.jit_compilations: int = 0
        self.last_build_mode: str = "none"
        self.last_build_ms: float = 0.0

        lib = _load_opencl()
        if lib is None:
            raise RuntimeError("OpenCL library unavailable on host")
        self.lib = lib

        num_p = ctypes.c_uint32(0)
        if lib.clGetPlatformIDs(0, None, ctypes.byref(num_p)) != CL_SUCCESS or num_p.value == 0:
            raise RuntimeError("No OpenCL platforms")
        platforms = (ctypes.c_void_p * num_p.value)()
        if lib.clGetPlatformIDs(num_p.value, platforms, None) != CL_SUCCESS:
            raise RuntimeError("clGetPlatformIDs failed")

        candidates_devs: List[Tuple[Tuple[int, int, float], ctypes.c_void_p, Dict[str, Any]]] = []
        for p in platforms:
            if not p:
                continue
            num_d = ctypes.c_uint32(0)
            if lib.clGetDeviceIDs(ctypes.c_void_p(p), CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(num_d)) == CL_SUCCESS and num_d.value > 0:
                devs = (ctypes.c_void_p * num_d.value)()
                if lib.clGetDeviceIDs(ctypes.c_void_p(p), CL_DEVICE_TYPE_GPU, num_d.value, devs, None) != CL_SUCCESS:
                    continue
                for d in devs:
                    if not d:
                        continue
                    dp = ctypes.c_void_p(d)
                    cu = ctypes.c_uint32(0)
                    mem = ctypes.c_uint64(0)
                    wg = ctypes.c_size_t(0)
                    lib.clGetDeviceInfo(dp, CL_DEVICE_MAX_COMPUTE_UNITS, ctypes.sizeof(cu), ctypes.byref(cu), None)
                    lib.clGetDeviceInfo(dp, CL_DEVICE_GLOBAL_MEM_SIZE, ctypes.sizeof(mem), ctypes.byref(mem), None)
                    lib.clGetDeviceInfo(dp, CL_DEVICE_MAX_WORK_GROUP_SIZE, ctypes.sizeof(wg), ctypes.byref(wg), None)
                    meta = {
                        "name": _get_device_str(lib, dp, CL_DEVICE_NAME),
                        "vendor": _get_device_str(lib, dp, CL_DEVICE_VENDOR),
                        "driver_version": _get_device_str(lib, dp, CL_DRIVER_VERSION),
                        "compute_units": int(cu.value),
                        "vram_mb": round(mem.value / (1024.0 * 1024.0), 1),
                        "max_work_group_size": int(wg.value) if wg.value > 0 else 256,
                    }
                    candidates_devs.append((_gpu_rank(meta), dp, meta))
        chosen_entry = max(candidates_devs, key=lambda x: x[0]) if candidates_devs else None
        if chosen_entry is None:
            raise RuntimeError("No OpenCL GPU device available")

        _, chosen_dev, chosen_meta = chosen_entry
        self.device = chosen_dev
        self.device_name: str = chosen_meta["name"]
        self.device_vendor: str = chosen_meta["vendor"]
        self.driver_version: str = chosen_meta["driver_version"]
        self.max_work_group_size: int = max(64, int(chosen_meta["max_work_group_size"]))

        err = ctypes.c_int32(0)
        dev_arr = (ctypes.c_void_p * 1)(self.device)
        ctx_ptr = lib.clCreateContext(None, 1, dev_arr, None, None, ctypes.byref(err))
        self.ctx = ctypes.c_void_p(ctx_ptr)
        if err.value != CL_SUCCESS or not self.ctx.value:
            self.ctx = ctypes.c_void_p(None)
            raise RuntimeError(f"clCreateContext failed ({err.value})")

        q_ptr = lib.clCreateCommandQueue(self.ctx, self.device, 0, ctypes.byref(err))
        self.queue = ctypes.c_void_p(q_ptr)
        if err.value != CL_SUCCESS or not self.queue.value:
            self.queue = ctypes.c_void_p(None)
            lib.clReleaseContext(self.ctx)
            self.ctx = ctypes.c_void_p(None)
            raise RuntimeError(f"clCreateCommandQueue failed ({err.value})")

        exts = _get_device_str(lib, self.device, CL_DEVICE_EXTENSIONS)
        self.fp64_supported: bool = "cl_khr_fp64" in exts

    @classmethod
    def get_global(cls) -> "OpenCLContext":
        global _GLOBAL_CTX
        if _GLOBAL_CTX is None or _GLOBAL_CTX.closed:
            _GLOBAL_CTX = cls()
        return _GLOBAL_CTX

    @property
    def closed(self) -> bool:
        return self._closed

    def _compute_cache_key(self, cl_source: str, build_options: str = "") -> str:
        ptr_bits = ctypes.sizeof(ctypes.c_void_p) * 8
        ident = (
            f"nex0_cl_bin_v1|{self.device_vendor}|{self.device_name}|"
            f"{self.driver_version}|{ptr_bits}|{build_options}\n{cl_source}"
        )
        return hashlib.sha256(ident.encode("utf-8")).hexdigest()

    def _binary_cache_path(self, key: str) -> str:
        return os.path.join(self.cache_dir, f"{key}.bin")

    def _get_build_log(self, prog: ctypes.c_void_p) -> str:
        if not self.lib or not prog.value or not self.device.value:
            return ""
        log_sz = ctypes.c_size_t(0)
        rc = self.lib.clGetProgramBuildInfo(prog, self.device, CL_PROGRAM_BUILD_LOG, 0, None, ctypes.byref(log_sz))
        if rc != CL_SUCCESS or log_sz.value == 0:
            return ""
        buf = ctypes.create_string_buffer(log_sz.value)
        if self.lib.clGetProgramBuildInfo(prog, self.device, CL_PROGRAM_BUILD_LOG, log_sz.value, buf, None) != CL_SUCCESS:
            return ""
        return buf.value.decode("utf-8", errors="replace").strip()

    def _save_program_binary(self, prog: ctypes.c_void_p, bin_path: str) -> bool:
        if not self.lib or not prog.value:
            return False
        try:
            num_devs = ctypes.c_uint32(0)
            if (
                self.lib.clGetProgramInfo(
                    prog, CL_PROGRAM_NUM_DEVICES, ctypes.sizeof(num_devs), ctypes.byref(num_devs), None
                )
                != CL_SUCCESS
                or num_devs.value == 0
            ):
                return False
            n_d = int(num_devs.value)
            prog_devs = (ctypes.c_void_p * n_d)()
            if (
                self.lib.clGetProgramInfo(prog, CL_PROGRAM_DEVICES, ctypes.sizeof(prog_devs), prog_devs, None)
                != CL_SUCCESS
            ):
                return False
            dev_idx = 0
            for idx in range(n_d):
                if prog_devs[idx] == self.device.value:
                    dev_idx = idx
                    break

            sizes = (ctypes.c_size_t * n_d)()
            if (
                self.lib.clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, ctypes.sizeof(sizes), sizes, None)
                != CL_SUCCESS
            ):
                return False
            target_sz = int(sizes[dev_idx])
            if target_sz <= 0:
                return False

            buffers = [(ctypes.c_uint8 * int(sizes[i]))() if int(sizes[i]) > 0 else None for i in range(n_d)]
            ptrs = (ctypes.c_void_p * n_d)(
                *[ctypes.cast(b, ctypes.c_void_p) if b is not None else ctypes.c_void_p(None) for b in buffers]
            )
            if self.lib.clGetProgramInfo(prog, CL_PROGRAM_BINARIES, ctypes.sizeof(ptrs), ptrs, None) != CL_SUCCESS:
                return False
            target_buf = buffers[dev_idx]
            if target_buf is None:
                return False
            raw_bytes = bytes(target_buf)
            if not raw_bytes:
                return False

            os.makedirs(self.cache_dir, exist_ok=True)
            tmp_path = f"{bin_path}.{os.getpid()}.{time.time_ns()}.tmp"
            with open(tmp_path, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_path, bin_path)
            return True
        except OSError:
            return False

    def _load_program_from_binary(self, bin_path: str, opts_bytes: Optional[bytes]) -> Optional[ctypes.c_void_p]:
        if not self.lib or not os.path.isfile(bin_path):
            return None
        try:
            with open(bin_path, "rb") as f:
                raw_bytes = f.read()
        except OSError:
            return None
        if not raw_bytes:
            return None

        dev_arr = (ctypes.c_void_p * 1)(self.device)
        lengths = (ctypes.c_size_t * 1)(len(raw_bytes))
        bin_buf = (ctypes.c_uint8 * len(raw_bytes)).from_buffer_copy(raw_bytes)
        bin_ptrs = (ctypes.c_void_p * 1)(ctypes.cast(bin_buf, ctypes.c_void_p))
        bin_status = ctypes.c_int32(0)
        err = ctypes.c_int32(0)
        prog_ptr = self.lib.clCreateProgramWithBinary(
            self.ctx,
            1,
            dev_arr,
            lengths,
            bin_ptrs,
            ctypes.byref(bin_status),
            ctypes.byref(err),
        )
        prog = ctypes.c_void_p(prog_ptr)
        if err.value != CL_SUCCESS or bin_status.value != CL_SUCCESS or not prog.value:
            if prog.value:
                self.lib.clReleaseProgram(prog)
            try:
                os.remove(bin_path)
            except OSError:
                pass
            return None

        rc = self.lib.clBuildProgram(prog, 1, dev_arr, opts_bytes, None, None)
        if rc != CL_SUCCESS:
            self.lib.clReleaseProgram(prog)
            try:
                os.remove(bin_path)
            except OSError:
                pass
            return None
        return prog

    def get_or_build_kernel(self, cl_source: str, kernel_name: str, build_options: str = "") -> ctypes.c_void_p:
        if self._closed or not self.lib or not self.ctx.value:
            raise RuntimeError("OpenCLContext is closed")

        key = self._compute_cache_key(cl_source, build_options)
        opts_bytes = build_options.encode("utf-8") if build_options else None

        if key in self._program_cache:
            self.mem_cache_hits += 1
            self.last_build_mode = "memory"
            self.last_build_ms = 0.0
        else:
            bin_path = self._binary_cache_path(key)
            t_load0 = time.perf_counter()
            prog = self._load_program_from_binary(bin_path, opts_bytes)
            if prog is not None:
                self._program_cache[key] = (prog, {})
                self.disk_cache_hits += 1
                self.last_build_mode = "disk_binary"
                self.last_build_ms = round((time.perf_counter() - t_load0) * 1000.0, 3)
            else:
                t_jit0 = time.perf_counter()
                src_bytes = cl_source.encode("utf-8")
                src_arr = (ctypes.c_char_p * 1)(src_bytes)
                len_arr = (ctypes.c_size_t * 1)(len(src_bytes))
                err = ctypes.c_int32(0)
                prog_ptr = self.lib.clCreateProgramWithSource(
                    self.ctx, 1, src_arr, len_arr, ctypes.byref(err)
                )
                prog = ctypes.c_void_p(prog_ptr)
                if err.value != CL_SUCCESS or not prog.value:
                    raise RuntimeError(f"clCreateProgramWithSource failed ({err.value})")
                dev_arr = (ctypes.c_void_p * 1)(self.device)
                rc = self.lib.clBuildProgram(prog, 1, dev_arr, opts_bytes, None, None)
                if rc != CL_SUCCESS:
                    log = self._get_build_log(prog)
                    self.lib.clReleaseProgram(prog)
                    detail = f": {log}" if log else ""
                    raise RuntimeError(f"clBuildProgram failed ({rc}){detail}")
                self.last_build_ms = round((time.perf_counter() - t_jit0) * 1000.0, 3)
                self.jit_compilations += 1
                self.last_build_mode = "jit_source"
                self._save_program_binary(prog, bin_path)
                self._program_cache[key] = (prog, {})

        prog, kmap = self._program_cache[key]
        if kernel_name not in kmap:
            err = ctypes.c_int32(0)
            kern_ptr = self.lib.clCreateKernel(prog, kernel_name.encode("utf-8"), ctypes.byref(err))
            kern = ctypes.c_void_p(kern_ptr)
            if err.value != CL_SUCCESS or not kern.value:
                raise RuntimeError(f"clCreateKernel('{kernel_name}') failed ({err.value})")
            kmap[kernel_name] = kern
        return kmap[kernel_name]

    def run_soa_kernel(
        self,
        cl_source: str,
        kernel_name: str,
        arrays: List[Any],
        scalar_ctypes: List[Any],
        n: int,
        steps: int = 1,
    ) -> Dict[str, Any]:
        if self._closed or not self.lib or not self.ctx.value or not self.queue.value:
            raise RuntimeError("OpenCLContext is closed")
        kern = self.get_or_build_kernel(cl_source, kernel_name)
        err = ctypes.c_int32(0)
        t_h2d_0 = time.perf_counter()
        cl_bufs: List[Tuple[ctypes.c_void_p, ctypes.c_void_p, int]] = []
        try:
            for arr in arrays:
                ptr, nbytes = _array_ptr_and_nbytes(arr)
                mem_ptr = self.lib.clCreateBuffer(
                    self.ctx,
                    CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                    ctypes.c_size_t(nbytes),
                    ptr,
                    ctypes.byref(err),
                )
                mem = ctypes.c_void_p(mem_ptr)
                if err.value != CL_SUCCESS or not mem.value:
                    raise RuntimeError(f"clCreateBuffer failed ({err.value})")
                cl_bufs.append((mem, ptr, nbytes))
            t_h2d_ms = (time.perf_counter() - t_h2d_0) * 1000.0

            arg_idx = 0
            for mem, _, _ in cl_bufs:
                rc = self.lib.clSetKernelArg(kern, arg_idx, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(mem))
                if rc != CL_SUCCESS:
                    raise RuntimeError(f"clSetKernelArg(buf {arg_idx}) failed ({rc})")
                arg_idx += 1
            for sc in scalar_ctypes:
                rc = self.lib.clSetKernelArg(kern, arg_idx, ctypes.sizeof(sc), ctypes.byref(sc))
                if rc != CL_SUCCESS:
                    raise RuntimeError(f"clSetKernelArg(scalar {arg_idx}) failed ({rc})")
                arg_idx += 1

            local_sz = min(256, self.max_work_group_size)
            global_sz = max(local_sz, ((max(1, int(n)) + local_sz - 1) // local_sz) * local_sz)
            gs = ctypes.c_size_t(global_sz)
            ls = ctypes.c_size_t(local_sz)

            t_k0 = time.perf_counter()
            for _ in range(max(1, int(steps))):
                rc = self.lib.clEnqueueNDRangeKernel(
                    self.queue, kern, 1, None, ctypes.byref(gs), ctypes.byref(ls), 0, None, None
                )
                if rc != CL_SUCCESS:
                    raise RuntimeError(f"clEnqueueNDRangeKernel failed ({rc})")
            rc = self.lib.clFinish(self.queue)
            if rc != CL_SUCCESS:
                raise RuntimeError(f"clFinish failed ({rc})")
            t_k_ms = (time.perf_counter() - t_k0) * 1000.0

            t_d2h_0 = time.perf_counter()
            for mem, ptr, nbytes in cl_bufs:
                rc = self.lib.clEnqueueReadBuffer(
                    self.queue, mem, 1, ctypes.c_size_t(0), ctypes.c_size_t(nbytes), ptr, 0, None, None
                )
                if rc != CL_SUCCESS:
                    raise RuntimeError(f"clEnqueueReadBuffer failed ({rc})")
            t_d2h_ms = (time.perf_counter() - t_d2h_0) * 1000.0

            return {
                "gpu_compute_ms": round(t_k_ms, 3),
                "pcie_overhead_ms": round(t_h2d_ms + t_d2h_ms, 3),
                "gpu_total_ms": round(t_k_ms + t_h2d_ms + t_d2h_ms, 3),
                "cached_programs": len(self._program_cache),
                "build_mode": self.last_build_mode,
            }
        finally:
            for mem, _, _ in cl_bufs:
                if mem.value:
                    self.lib.clReleaseMemObject(mem)

    def clear_program_cache(self, clear_disk: bool = False) -> None:
        prog_cache = getattr(self, "_program_cache", None)
        lib = getattr(self, "lib", None)
        if prog_cache and lib is not None:
            for key in list(prog_cache.keys()):
                prog, kmap = prog_cache.pop(key)
                for kname in list(kmap.keys()):
                    kern = kmap.pop(kname)
                    if kern and kern.value:
                        lib.clReleaseKernel(kern)
                if prog and prog.value:
                    lib.clReleaseProgram(prog)
        if clear_disk and os.path.isdir(self.cache_dir):
            for entry in os.listdir(self.cache_dir):
                if entry.endswith(".bin"):
                    try:
                        os.remove(os.path.join(self.cache_dir, entry))
                    except OSError:
                        pass

    def release(self) -> None:
        global _GLOBAL_CTX
        if getattr(self, "_closed", True):
            return
        self._closed = True
        lib = getattr(self, "lib", None)
        if lib is not None:
            self.clear_program_cache(clear_disk=False)
            q = getattr(self, "queue", None)
            if q is not None and q.value:
                lib.clFinish(q)
                lib.clReleaseCommandQueue(q)
                self.queue = ctypes.c_void_p(None)
            c = getattr(self, "ctx", None)
            if c is not None and c.value:
                lib.clReleaseContext(c)
                self.ctx = ctypes.c_void_p(None)
        if _GLOBAL_CTX is self:
            _GLOBAL_CTX = None

    def close(self) -> None:
        self.release()

    def __enter__(self) -> "OpenCLContext":
        if self._closed:
            raise RuntimeError("Cannot enter a closed OpenCLContext")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def reset_global_context() -> None:
    global _GLOBAL_CTX
    if _GLOBAL_CTX is not None:
        _GLOBAL_CTX.close()
        _GLOBAL_CTX = None


class PersistentSoAArena:
    """
    VRAM-Resident SoA Arena (Zero-PCIe-Recopy for Offline Embeddings & Large Corpora).
    Upload read-only columns once (e.g. 30,000 x 768 f32 = 92 MB) and run repeated
    queries sending only the tiny query vector (~3 KB) and reading back scores.
    Supports deterministic context manager (`with PersistentSoAArena() as arena:`)
    and idempotent `release()` / `close()` / `release_all()`.
    """

    def __init__(self, ctx: Optional[OpenCLContext] = None) -> None:
        self._buffers: Dict[str, Tuple[ctypes.c_void_p, int]] = {}
        self._closed: bool = False
        self.ctx: Optional[OpenCLContext] = None
        self.ctx = ctx or OpenCLContext.get_global()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def buffer_count(self) -> int:
        return len(self._buffers)

    @property
    def allocated_bytes(self) -> int:
        return sum(nb for _, nb in self._buffers.values())

    def _ensure_open(self) -> OpenCLContext:
        if self._closed or self.ctx is None or self.ctx.closed or self.ctx.lib is None:
            raise RuntimeError("PersistentSoAArena is closed")
        return self.ctx

    def upload_readonly(self, name: str, arr: Any) -> int:
        ctx = self._ensure_open()
        if name in self._buffers:
            self.release_buffer(name)
        ptr, nbytes = _array_ptr_and_nbytes(arr)
        err = ctypes.c_int32(0)
        mem_ptr = ctx.lib.clCreateBuffer(
            ctx.ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            ctypes.c_size_t(nbytes),
            ptr,
            ctypes.byref(err),
        )
        mem = ctypes.c_void_p(mem_ptr)
        if err.value != CL_SUCCESS or not mem.value:
            raise RuntimeError(f"PersistentSoAArena upload '{name}' failed ({err.value})")
        self._buffers[name] = (mem, nbytes)
        return nbytes

    def allocate_output(self, name: str, nbytes: int) -> None:
        ctx = self._ensure_open()
        nbytes_i = int(nbytes)
        if nbytes_i <= 0:
            raise ValueError(f"Output buffer '{name}' size must be > 0, got {nbytes_i}")
        if name in self._buffers:
            self.release_buffer(name)
        err = ctypes.c_int32(0)
        mem_ptr = ctx.lib.clCreateBuffer(
            ctx.ctx, CL_MEM_WRITE_ONLY, ctypes.c_size_t(nbytes_i), None, ctypes.byref(err)
        )
        mem = ctypes.c_void_p(mem_ptr)
        if err.value != CL_SUCCESS or not mem.value:
            raise RuntimeError(f"PersistentSoAArena alloc '{name}' failed ({err.value})")
        self._buffers[name] = (mem, nbytes_i)

    def write_buffer(self, name: str, arr: Any) -> None:
        ctx = self._ensure_open()
        if name not in self._buffers:
            raise KeyError(f"Buffer '{name}' not found in PersistentSoAArena")
        mem, cap = self._buffers[name]
        ptr, nbytes = _array_ptr_and_nbytes(arr)
        if nbytes > cap:
            raise ValueError(f"Write size {nbytes} exceeds VRAM buffer '{name}' capacity {cap}")
        rc = ctx.lib.clEnqueueWriteBuffer(
            ctx.queue, mem, 1, ctypes.c_size_t(0), ctypes.c_size_t(nbytes), ptr, 0, None, None
        )
        if rc != CL_SUCCESS:
            raise RuntimeError(f"clEnqueueWriteBuffer('{name}') failed ({rc})")

    def read_buffer(self, name: str, dst_arr: Any) -> None:
        ctx = self._ensure_open()
        if name not in self._buffers:
            raise KeyError(f"Buffer '{name}' not found in PersistentSoAArena")
        mem, cap = self._buffers[name]
        ptr, nbytes = _array_ptr_and_nbytes(dst_arr)
        sz = min(nbytes, cap)
        rc = ctx.lib.clEnqueueReadBuffer(
            ctx.queue, mem, 1, ctypes.c_size_t(0), ctypes.c_size_t(sz), ptr, 0, None, None
        )
        if rc != CL_SUCCESS:
            raise RuntimeError(f"clEnqueueReadBuffer('{name}') failed ({rc})")

    def run_resident_kernel(
        self,
        cl_source: str,
        kernel_name: str,
        buffer_names: List[str],
        scalar_ctypes: List[Any],
        n: int,
    ) -> float:
        ctx = self._ensure_open()
        kern = ctx.get_or_build_kernel(cl_source, kernel_name)
        arg_idx = 0
        for bname in buffer_names:
            if bname not in self._buffers:
                raise KeyError(f"Buffer '{bname}' not found in PersistentSoAArena")
            mem, _ = self._buffers[bname]
            rc = ctx.lib.clSetKernelArg(kern, arg_idx, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(mem))
            if rc != CL_SUCCESS:
                raise RuntimeError(f"clSetKernelArg(buf '{bname}') failed ({rc})")
            arg_idx += 1
        for sc in scalar_ctypes:
            rc = ctx.lib.clSetKernelArg(kern, arg_idx, ctypes.sizeof(sc), ctypes.byref(sc))
            if rc != CL_SUCCESS:
                raise RuntimeError(f"clSetKernelArg(scalar {arg_idx}) failed ({rc})")
            arg_idx += 1
        local_sz = min(256, ctx.max_work_group_size)
        global_sz = max(local_sz, ((max(1, int(n)) + local_sz - 1) // local_sz) * local_sz)
        gs, ls = ctypes.c_size_t(global_sz), ctypes.c_size_t(local_sz)
        t0 = time.perf_counter()
        rc = ctx.lib.clEnqueueNDRangeKernel(
            ctx.queue, kern, 1, None, ctypes.byref(gs), ctypes.byref(ls), 0, None, None
        )
        if rc != CL_SUCCESS:
            raise RuntimeError(f"Resident kernel launch failed ({rc})")
        rc = ctx.lib.clFinish(ctx.queue)
        if rc != CL_SUCCESS:
            raise RuntimeError(f"clFinish after resident kernel failed ({rc})")
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def release_buffer(self, name: str) -> None:
        buffers = getattr(self, "_buffers", None)
        if not buffers or name not in buffers:
            return
        mem, _ = buffers.pop(name)
        ctx = getattr(self, "ctx", None)
        if mem is not None and mem.value and ctx is not None and not getattr(ctx, "closed", True) and ctx.lib is not None:
            ctx.lib.clReleaseMemObject(mem)

    def release_all(self) -> None:
        buffers = getattr(self, "_buffers", None)
        if not buffers:
            return
        for name in list(buffers.keys()):
            self.release_buffer(name)

    def release(self) -> None:
        """Idempotent release of all VRAM buffers owned by this arena."""
        self.release_all()

    def close(self) -> None:
        """Idempotent deterministic teardown of the arena."""
        self.release_all()
        self._closed = True

    def __enter__(self) -> "PersistentSoAArena":
        if self._closed:
            raise RuntimeError("Cannot enter a closed PersistentSoAArena")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def benchmark_arena_cosine(n_docs: int = 30000, dim: int = 768) -> Dict[str, Any]:
    """Benchmarks PersistentSoAArena VRAM upload + resident float4 SoA cosine dot-product on primary GPU."""
    ginfo = detect_opencl_gpu()
    if not ginfo.get("available"):
        return {
            "status": "cpu_only_host",
            "gpu_available": False,
            "reason": ginfo.get("reason", "No OpenCL GPU"),
            "n_docs": n_docs,
            "dim": dim,
        }
    n_vec4 = (int(n_docs) + 3) // 4
    padded_docs = n_vec4 * 4
    total_floats = padded_docs * int(dim)
    corpus = (ctypes.c_float * total_floats)()
    query = (ctypes.c_float * int(dim))(*([0.05] * int(dim)))
    scores = (ctypes.c_float * padded_docs)()
    cl_src = build_float4_soa_cosine_kernel(int(dim), kernel_name="cosine_arena_bench", unroll=8)

    with PersistentSoAArena() as arena:
        t0 = time.perf_counter()
        nbytes = arena.upload_readonly("corpus", corpus)
        upload_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        arena.upload_readonly("query", query)
        arena.allocate_output("scores", ctypes.sizeof(scores))
        scalars = [ctypes.c_int32(n_vec4)]
        arena.run_resident_kernel(
            cl_src, "cosine_arena_bench", ["corpus", "query", "scores"], scalars, n=n_vec4
        )
        build_mode = arena.ctx.last_build_mode if arena.ctx else "unknown"
        build_ms = arena.ctx.last_build_ms if arena.ctx else 0.0
        cache_dir = arena.ctx.cache_dir if arena.ctx else _default_cache_dir()
        for _ in range(4):
            arena.run_resident_kernel(
                cl_src, "cosine_arena_bench", ["corpus", "query", "scores"], scalars, n=n_vec4
            )

        samples_k = [
            arena.run_resident_kernel(
                cl_src, "cosine_arena_bench", ["corpus", "query", "scores"], scalars, n=n_vec4
            )
            for _ in range(7)
        ]
        kernel_ms = sorted(samples_k)[len(samples_k) // 2]
        t_q0 = time.perf_counter()
        arena.write_buffer("query", query)
        arena.run_resident_kernel(
            cl_src, "cosine_arena_bench", ["corpus", "query", "scores"], scalars, n=n_vec4
        )
        arena.read_buffer("scores", scores)
        total_query_ms = round((time.perf_counter() - t_q0) * 1000.0, 3)
        return {
            "status": "ok",
            "gpu": ginfo.get("primary_gpu", {}),
            "n_docs": int(n_docs),
            "dim": int(dim),
            "vram_corpus_mb": round(nbytes / (1024.0 * 1024.0), 2),
            "initial_upload_ms": upload_ms,
            "resident_kernel_ms": kernel_ms,
            "resident_total_query_ms": total_query_ms,
            "program_build_mode": build_mode,
            "program_build_ms": build_ms,
            "binary_cache_dir": cache_dir,
        }


benchmark_persistent_arena = benchmark_arena_cosine
