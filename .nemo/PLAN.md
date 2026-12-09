# PLAN — Fase 4: AXIR / NEX-0 GPU en GTX 1650 (Modo Local $0)

Objetivo: llevar `biblioteca_vector_rrf` a la GTX 1650 vía OpenCL sin gasto, con
compresión `f16`/`int8` y acumulador `float`, midiendo speedup real.

## Checklist

- [x] Harness anti-reward-hacking de 4 compuertas, ahora C11 nativo (`scripts/gpu_gate_harness.c` → `scripts/gpu_gate_harness`, cero Python, cero NumPy).
  - Comp1: `dlopen`/`dlsym` de `libOpenCL.so.1` (`clGetPlatformIDs`, `clGetDeviceIDs`, `clGetDeviceInfo`) para detectar GPU real (nombre, compute units, VRAM MB) y verificar `ptxas` / `compute-sanitizer` en PATH.
  - Comp2: bounds/integridad (N=1, N=65, cero, extremos), cero NaN/Inf, `compute-sanitizer`.
  - Comp3: oráculo FP64 vs `f32`/`f16`/`int8`, `max_abs_err` + Recall@10.
  - Comp4: tiempo (ms) con `clock_gettime(CLOCK_MONOTONIC)`, memoria (MB), compresión `2.0x` f16 / `~4.0x` int8, GB/s vs 128 GB/s.
- [ ] Bajar tipos `f16` (`half`) e `int8` (`char`) con acumulador `float` en `axir_gpu.py`.
- [x] Medir speedup real en GTX 1650 OpenCL (n=16384, dim=384): f32=6.186 ms/7.58 GB/s, f16=1.634 ms/14.34 GB/s (3.79x), int8=1.597 ms/7.34 GB/s (3.87x) vs techo 128 GB/s. Verif. vs CPU: f32 err=1.073e-06, f16 err=3.141e-05, int8 err=7.544e-04.

## Notas de ejecución

```
gcc -O3 -march=native -Wall -Wextra -Werror scripts/gpu_gate_harness.c -o scripts/gpu_gate_harness -lm -ldl
./scripts/gpu_gate_harness --n 4096 --dim 384
```
