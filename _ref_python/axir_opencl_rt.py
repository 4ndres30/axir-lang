#!/usr/bin/env python3
"""
AXIR v0.6.2 — Zero-Install Dynamic OpenCL GPU Runtime + Live PCIe Auto-Calibration
==================================================================================
Loads the system's built-in OpenCL driver (`OpenCL.dll` / `libOpenCL.so.1`) via
pure Python `ctypes`, auto-calibrates the host's real PCIe round-trip bandwidth
in ~5 ms (cached in `~/.axir_hw_cache.json`), and routes workloads between GPU
and adaptive CPU SIMD for minimum latency and energy.
"""

from __future__ import annotations
import ctypes
import json
import os
import platform
import time
from typing import Any, Dict, List, Optional


CL_SUCCESS = 0
CL_DEVICE_TYPE_GPU = 1 << 2
CL_DEVICE_NAME = 0x102B
CL_DEVICE_VENDOR = 0x102C
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
CL_DRIVER_VERSION = 0x102D
CL_PROGRAM_BUILD_LOG = 0x1183
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_COPY_HOST_PTR = 1 << 5

CACHE_PATH = os.path.join(os.path.expanduser("~"), ".axir_hw_cache.json")


def _load_opencl_dll():
    os_name = platform.system()
    candidates = ["OpenCL.dll"] if os_name == "Windows" else (
        ["/System/Library/Frameworks/OpenCL.framework/OpenCL"] if os_name == "Darwin"
        else ["libOpenCL.so.1", "libOpenCL.so"]
    )
    for name in candidates:
        try:
            lib = ctypes.WinDLL(name) if os_name == "Windows" else ctypes.CDLL(name)
            _bind_signatures(lib)
            return lib
        except OSError:
            continue
    return None


def _bind_signatures(cl) -> None:
    vp, u32, i32, szt = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_size_t
    p_i32, p_u32, p_vp, p_szt = ctypes.POINTER(i32), ctypes.POINTER(u32), ctypes.POINTER(vp), ctypes.POINTER(szt)

    cl.clGetPlatformIDs.argtypes = [u32, p_vp, p_u32]; cl.clGetPlatformIDs.restype = i32
    cl.clGetDeviceIDs.argtypes = [vp, ctypes.c_uint64, u32, p_vp, p_u32]; cl.clGetDeviceIDs.restype = i32
    cl.clGetDeviceInfo.argtypes = [vp, u32, szt, vp, p_szt]; cl.clGetDeviceInfo.restype = i32
    cl.clCreateContext.argtypes = [p_vp, u32, p_vp, vp, vp, p_i32]; cl.clCreateContext.restype = vp
    cl.clCreateCommandQueue.argtypes = [vp, vp, ctypes.c_uint64, p_i32]; cl.clCreateCommandQueue.restype = vp
    cl.clCreateProgramWithSource.argtypes = [vp, u32, ctypes.POINTER(ctypes.c_char_p), p_szt, p_i32]; cl.clCreateProgramWithSource.restype = vp
    cl.clBuildProgram.argtypes = [vp, u32, p_vp, ctypes.c_char_p, vp, vp]; cl.clBuildProgram.restype = i32
    cl.clGetProgramBuildInfo.argtypes = [vp, vp, u32, szt, vp, p_szt]; cl.clGetProgramBuildInfo.restype = i32
    cl.clCreateKernel.argtypes = [vp, ctypes.c_char_p, p_i32]; cl.clCreateKernel.restype = vp
    cl.clCreateBuffer.argtypes = [vp, ctypes.c_uint64, szt, vp, p_i32]; cl.clCreateBuffer.restype = vp
    cl.clSetKernelArg.argtypes = [vp, u32, szt, vp]; cl.clSetKernelArg.restype = i32
    cl.clEnqueueNDRangeKernel.argtypes = [vp, vp, u32, p_szt, p_szt, p_szt, u32, p_vp, p_vp]; cl.clEnqueueNDRangeKernel.restype = i32
    cl.clEnqueueReadBuffer.argtypes = [vp, vp, u32, szt, szt, vp, u32, p_vp, p_vp]; cl.clEnqueueReadBuffer.restype = i32
    cl.clEnqueueWriteBuffer.argtypes = [vp, vp, u32, szt, szt, vp, u32, p_vp, p_vp]; cl.clEnqueueWriteBuffer.restype = i32
    cl.clFinish.argtypes = [vp]; cl.clFinish.restype = i32
    for fn in ("clReleaseMemObject", "clReleaseKernel", "clReleaseProgram", "clReleaseCommandQueue", "clReleaseContext"):
        getattr(cl, fn).argtypes = [vp]; getattr(cl, fn).restype = i32


def _get_str_info(cl, dev, param: int) -> str:
    sz = ctypes.c_size_t(0)
    cl.clGetDeviceInfo(dev, param, 0, None, ctypes.byref(sz))
    if sz.value == 0:
        return ""
    buf = ctypes.create_string_buffer(sz.value)
    cl.clGetDeviceInfo(dev, param, sz.value, buf, None)
    return buf.value.decode("utf-8", errors="replace").strip()


def _load_hw_cache() -> Dict[str, Any]:
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_hw_cache(data: Dict[str, Any]) -> None:
    try:
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def detect_opencl_gpu() -> Dict[str, Any]:
    cl = _load_opencl_dll()
    if cl is None:
        return {"available": False, "reason": "OpenCL runtime library not found"}
    num_plat = ctypes.c_uint32(0)
    if cl.clGetPlatformIDs(0, None, ctypes.byref(num_plat)) != CL_SUCCESS or num_plat.value == 0:
        return {"available": False, "reason": "No OpenCL platforms found"}
    plats = (ctypes.c_void_p * num_plat.value)()
    cl.clGetPlatformIDs(num_plat.value, plats, None)

    best_dev, best_info = None, {}
    for p in plats:
        num_dev = ctypes.c_uint32(0)
        if cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(num_dev)) != CL_SUCCESS or num_dev.value == 0:
            continue
        devs = (ctypes.c_void_p * num_dev.value)()
        cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, num_dev.value, devs, None)
        for d in devs:
            name = _get_str_info(cl, d, CL_DEVICE_NAME)
            vendor = _get_str_info(cl, d, CL_DEVICE_VENDOR)
            driver = _get_str_info(cl, d, CL_DRIVER_VERSION)
            cu = ctypes.c_uint32(0)
            cl.clGetDeviceInfo(d, CL_DEVICE_MAX_COMPUTE_UNITS, ctypes.sizeof(cu), ctypes.byref(cu), None)
            mem = ctypes.c_uint64(0)
            cl.clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, ctypes.sizeof(mem), ctypes.byref(mem), None)
            info = {
                "available": True, "name": name, "vendor": vendor, "driver_version": driver,
                "compute_units": int(cu.value), "vram_mb": round(mem.value / (1024 * 1024), 1),
            }
            if best_dev is None or ("nvidia" in vendor.lower() or "amd" in vendor.lower()):
                best_dev, best_info = d, info
                if "nvidia" in vendor.lower():
                    break
    if best_dev is None:
        return {"available": False, "reason": "No OpenCL GPU device found"}

    # Attach live-calibrated PCIe bandwidth (from cache or ~5ms probe)
    cal = calibrate_pcie_gbps(best_info)
    best_info["pcie_calibrated_gbps"] = cal["pcie_gbps"]
    best_info["pcie_calibration_source"] = cal["source"]
    return best_info


def calibrate_pcie_gbps(gpu_info: Optional[Dict[str, Any]] = None, force: bool = False, probe_mb: int = 4) -> Dict[str, Any]:
    """
    Measures real Host <-> GPU PCIe round-trip bandwidth in ~5 ms using a 4 MB
    probe buffer and caches it per GPU+driver in `~/.axir_hw_cache.json`.
    """
    if gpu_info and not gpu_info.get("available"):
        return {"pcie_gbps": 0.0, "source": "no_gpu"}

    cache_key = f"{gpu_info.get('name', 'gpu')}|{gpu_info.get('driver_version', '')}" if gpu_info else "default"
    cache = _load_hw_cache()
    if not force and cache_key in cache and "pcie_gbps" in cache[cache_key]:
        return {"pcie_gbps": float(cache[cache_key]["pcie_gbps"]), "source": "cache"}

    try:
        ctx = OpenCLContext()
        nbytes = probe_mb * 1024 * 1024
        host_buf = (ctypes.c_ubyte * nbytes)()
        err = ctypes.c_int32(0)
        cl_buf = ctx.cl.clCreateBuffer(ctx.ctx, CL_MEM_READ_WRITE, nbytes, None, ctypes.byref(err))
        if err.value != CL_SUCCESS:
            raise RuntimeError(f"clCreateBuffer failed: {err.value}")
        try:
            # 1 warmup round-trip
            ctx.cl.clEnqueueWriteBuffer(ctx.queue, cl_buf, 1, 0, nbytes, host_buf, 0, None, None)
            ctx.cl.clEnqueueReadBuffer(ctx.queue, cl_buf, 1, 0, nbytes, host_buf, 0, None, None)
            ctx.cl.clFinish(ctx.queue)

            # 3 timed round-trips
            t0 = time.perf_counter()
            for _ in range(3):
                ctx.cl.clEnqueueWriteBuffer(ctx.queue, cl_buf, 1, 0, nbytes, host_buf, 0, None, None)
                ctx.cl.clEnqueueReadBuffer(ctx.queue, cl_buf, 1, 0, nbytes, host_buf, 0, None, None)
            ctx.cl.clFinish(ctx.queue)
            elapsed_s = max(1e-6, (time.perf_counter() - t0) / 3.0)
            gbps = round((2.0 * nbytes) / elapsed_s / 1e9, 2)
        finally:
            ctx.cl.clReleaseMemObject(cl_buf)

        cache[cache_key] = {"pcie_gbps": gbps, "probe_mb": probe_mb, "calibrated_at": int(time.time())}
        _save_hw_cache(cache)
        return {"pcie_gbps": gbps, "source": "live_probe"}
    except Exception:
        return {"pcie_gbps": 6.0, "source": "default_fallback"}


def estimate_dispatch_plan(
    total_bytes: int,
    n: int,
    steps: int,
    gpu_info: Dict[str, Any],
    cpu_cores: int = 8,
    cpu_simd_bits: int = 256,
    pcie_gbps: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Hardware-calibrated cost model deciding CPU Adaptive vs GPU OpenCL
    using live-calibrated PCIe bandwidth and compute volume (n * steps).
    """
    if not gpu_info.get("available"):
        return {
            "chosen_device": "cpu",
            "reason": "No OpenCL GPU detected; using adaptive CPU SIMD.",
            "est_pcie_ms": 0.0,
            "est_gpu_total_ms": None,
            "est_cpu_ms": None,
        }

    vram_bytes = gpu_info.get("vram_mb", 0) * 1024 * 1024
    if total_bytes > vram_bytes * 0.8:
        return {
            "chosen_device": "cpu",
            "reason": f"Working set ({total_bytes / 1e6:.1f} MB) exceeds safe VRAM budget; using CPU.",
            "est_pcie_ms": 0.0, "est_gpu_total_ms": None, "est_cpu_ms": None,
        }

    bw = pcie_gbps if pcie_gbps is not None else float(gpu_info.get("pcie_calibrated_gbps") or 6.0)
    total_updates = n * steps
    est_pcie_ms = (2.0 * total_bytes) / (max(0.5, bw) * 1e9) * 1000.0 + 1.0

    simd_factor = cpu_simd_bits / 256.0
    est_cpu_rate_per_ms = max(120_000.0, cpu_cores * 85_000.0 * simd_factor)
    cu = max(1, int(gpu_info.get("compute_units", 12)))
    est_gpu_rate_per_ms = cu * 180_000.0

    est_cpu_ms = total_updates / est_cpu_rate_per_ms
    est_gpu_compute_ms = total_updates / est_gpu_rate_per_ms
    est_gpu_total_ms = est_pcie_ms + est_gpu_compute_ms

    if est_gpu_total_ms < est_cpu_ms * 0.95:
        chosen = "gpu"
        reason = f"GPU total ({est_gpu_total_ms:.1f} ms incl. {est_pcie_ms:.1f} ms PCIe @ {bw} GB/s) beats CPU ({est_cpu_ms:.1f} ms)."
    else:
        chosen = "cpu"
        reason = f"CPU ({est_cpu_ms:.1f} ms) avoids PCIe overhead ({est_pcie_ms:.1f} ms @ {bw} GB/s) vs GPU total ({est_gpu_total_ms:.1f} ms)."

    return {
        "chosen_device": chosen,
        "reason": reason,
        "pcie_gbps_used": bw,
        "total_bytes_mb": round(total_bytes / (1024 * 1024), 2),
        "total_updates": total_updates,
        "est_pcie_ms": round(est_pcie_ms, 2),
        "est_gpu_compute_ms": round(est_gpu_compute_ms, 2),
        "est_gpu_total_ms": round(est_gpu_total_ms, 2),
        "est_cpu_ms": round(est_cpu_ms, 2),
    }


class OpenCLContext:
    def __init__(self):
        self.cl = _load_opencl_dll()
        if self.cl is None:
            raise RuntimeError("OpenCL runtime not available")
        num_plat = ctypes.c_uint32(0)
        self.cl.clGetPlatformIDs(0, None, ctypes.byref(num_plat))
        plats = (ctypes.c_void_p * num_plat.value)()
        self.cl.clGetPlatformIDs(num_plat.value, plats, None)

        self.device = None
        for p in plats:
            num_dev = ctypes.c_uint32(0)
            if self.cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(num_dev)) == CL_SUCCESS and num_dev.value > 0:
                devs = (ctypes.c_void_p * num_dev.value)()
                self.cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, num_dev.value, devs, None)
                for d in devs:
                    self.device = d
                    if "nvidia" in _get_str_info(self.cl, d, CL_DEVICE_VENDOR).lower():
                        break
            if self.device is not None and "nvidia" in _get_str_info(self.cl, self.device, CL_DEVICE_VENDOR).lower():
                break
        if self.device is None:
            raise RuntimeError("No OpenCL GPU device found")

        self.device_name = _get_str_info(self.cl, self.device, CL_DEVICE_NAME)
        err = ctypes.c_int32(0)
        dev_arr = (ctypes.c_void_p * 1)(self.device)
        self.ctx = self.cl.clCreateContext(None, 1, dev_arr, None, None, ctypes.byref(err))
        self.queue = self.cl.clCreateCommandQueue(self.ctx, self.device, 0, ctypes.byref(err))

    def compile_kernel(self, cl_source: str, kernel_name: str):
        err = ctypes.c_int32(0)
        src_bytes = cl_source.encode("utf-8")
        src_ptr = ctypes.c_char_p(src_bytes)
        src_len = ctypes.c_size_t(len(src_bytes))
        prog = self.cl.clCreateProgramWithSource(self.ctx, 1, ctypes.byref(src_ptr), ctypes.byref(src_len), ctypes.byref(err))
        dev_arr = (ctypes.c_void_p * 1)(self.device)
        rc = self.cl.clBuildProgram(prog, 1, dev_arr, b"-cl-fast-relaxed-math", None, None)
        if rc != CL_SUCCESS:
            log_sz = ctypes.c_size_t(0)
            self.cl.clGetProgramBuildInfo(prog, self.device, CL_PROGRAM_BUILD_LOG, 0, None, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            self.cl.clGetProgramBuildInfo(prog, self.device, CL_PROGRAM_BUILD_LOG, log_sz.value, log_buf, None)
            self.cl.clReleaseProgram(prog)
            raise RuntimeError(f"OpenCL build failed ({rc}):\n{log_buf.value.decode('utf-8', errors='replace')}")
        kern = self.cl.clCreateKernel(prog, kernel_name.encode("utf-8"), ctypes.byref(err))
        return prog, kern

    def run_soa_kernel(self, cl_source: str, kernel_name: str, arrays: List[Any], scalar_args: List[Any], n: int, steps: int = 1, local_size: int = 256) -> Dict[str, Any]:
        prog, kern = self.compile_kernel(cl_source, kernel_name)
        cl_bufs, err = [], ctypes.c_int32(0)
        t_total_0 = time.perf_counter()
        try:
            for arr in arrays:
                buf = self.cl.clCreateBuffer(self.ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, arr.nbytes, ctypes.c_void_p(arr.ctypes.data), ctypes.byref(err))
                cl_bufs.append(buf)
            arg_idx = 0
            for buf in cl_bufs:
                bptr = ctypes.c_void_p(buf)
                self.cl.clSetKernelArg(kern, arg_idx, ctypes.sizeof(bptr), ctypes.byref(bptr))
                arg_idx += 1
            for sc in scalar_args:
                self.cl.clSetKernelArg(kern, arg_idx, ctypes.sizeof(sc), ctypes.byref(sc))
                arg_idx += 1
            gs = ctypes.c_size_t(((n + local_size - 1) // local_size) * local_size)
            ls = ctypes.c_size_t(local_size)
            self.cl.clFinish(self.queue)

            t_comp_0 = time.perf_counter()
            for _ in range(steps):
                self.cl.clEnqueueNDRangeKernel(self.queue, kern, 1, None, ctypes.byref(gs), ctypes.byref(ls), 0, None, None)
            self.cl.clFinish(self.queue)
            gpu_compute_ms = (time.perf_counter() - t_comp_0) * 1000.0

            for arr, buf in zip(arrays, cl_bufs):
                self.cl.clEnqueueReadBuffer(self.queue, buf, 1, 0, arr.nbytes, ctypes.c_void_p(arr.ctypes.data), 0, None, None)
            self.cl.clFinish(self.queue)
            gpu_total_ms = (time.perf_counter() - t_total_0) * 1000.0
            return {
                "device": self.device_name,
                "gpu_compute_ms": round(gpu_compute_ms, 3),
                "gpu_total_ms": round(gpu_total_ms, 3),
                "pcie_overhead_ms": round(gpu_total_ms - gpu_compute_ms, 3),
            }
        finally:
            for buf in cl_bufs:
                self.cl.clReleaseMemObject(buf)
            self.cl.clReleaseKernel(kern)
            self.cl.clReleaseProgram(prog)
