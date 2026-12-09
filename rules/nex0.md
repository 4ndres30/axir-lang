# Regla de Agente — NEX-0 v1.2 (Producción Local `terapeutas-australes-suite`)

1. **Detecta el hardware primero:** Ejecuta `nex0_detect_hardware` (prioriza GPU dedicada NVIDIA/AMD mediante `_gpu_rank`).
2. **Edición quirúrgica obligatoria:** En workspaces `.nex` usa `nex0_project_map` -> `nex0_slice` -> `nex0_patch` (rollback automático si un cambio rompe tipos o exhaustividad de `match`).
3. **Regla `@pure` vs `@par` validada empíricamente:** Usa **`@pure`** (1 hilo AVX2) para lotes pequeños (`N < 4.096`, ej. tramas de audio VAD de `480` muestras = `2,49 µs`); reserva **`@par`** para lotes masivos (`N >= 4.096`, ej. 10k boletas SII o 30k embeddings `768d`).
4. **Búsqueda offline 70 obras en VRAM:** Carga la matriz `f32` una sola vez en `PersistentSoAArena` (GTX 1650) y valida latencia con `nex0_benchmark_arena`.
5. **Puentes multi-host seguros para Vitest:** `nex0_build_compute` emite `*_bridge.ts` con `registerKoffiStruct`/`registerKoffiUnion` idempotentes y calificadores `const` / `_Inout_` / `_Out_`, además de `*_ffi.rs` (`Tauri v2`) y `*_bridge.py`.
6. **Cero binarios en Git y cero cachés en `C:`:** Mantén artefactos compilados en `dist/` o `.cache/` sobre `D:` o `E:`.
