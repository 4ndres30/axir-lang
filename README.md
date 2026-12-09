# NEX-0 — AI-Executable Intermediate Representation (v1.3.0)

**NEX-0** es un lenguaje compilado nativo escrito al 100 % en **Rust**, diseñado para **agentes de IA** (no para ergonomía humana). Combina un AST canónico de S-expresiones (`.nex`) con tipos explícitos, efectos (`@pure` / `@par`), verificación estática, memoria `@soa` cache-optimal, generación de código C23 y OpenCL, y un servidor MCP STDIO para entornos de desarrollo de agentes.

Cero dependencias de Python. Cero recolector de basura. Cero `unsafe` en la ruta crítica de emisiones.

## Politica cero Python (PYTHON-ZERO)

Este release es **100 % Rust nativo + `.nex`**. No se escribe, edita ni ejecuta código `.py` como fuente de verdad.

- El código Python heredado quedó archivado como **referencia congelada de solo lectura** en `_ref_python/` (y `_ref_python/tests/`). Se consulta como historia, no se compila ni se ejecuta.
- Cualquier archivo `.py` nuevo se rechaza.

## Norte del proyecto (NEX-0)

1. **Entendimiento, lectura y modificación por IA:** símbolos autodescriptivos, tipos explícitos, pocas abstracciones innecesarias, comentado denso de intención, estructuras planas y predecibles.
2. **Aprovechamiento del hardware:** CPU Intel i5-10300H (AVX2 + FMA), GPU NVIDIA GTX 1650 (Turing SM 7.5, OpenCL), WASM SIMD128, NextZero OS (`@nostd`, sin stdlib pesada donde sea posible).
3. **Eficiencia energética, de potencia y de tiempo:** mínimos ciclos, allocations y movimientos de memoria; algoritmos lineales y cache-friendly.

## Workspace: 4 crates

| Crate | Versión | Capacidades |
|---|---|---|
| `nex0-core` | 0.1.0 | Núcleo: lexer, parser, AST/IR, verifier estático. `ai_map`: `emit_ai_map` (mapa compacto `#AXIR-MAP v1`), `slice_symbol` (slice bidireccional de símbolo con callees/callers/tipos transitivos/hash de firma) y `patch_symbol_transactional` (parche transaccional: valida parse + verificación estática **antes** de escribir, `.tmp` + `rename` atómico, rollback byte-exacto ante fallo). |
| `nex0-codegen` | 0.1.0 | Emisión de código: **C23** modo `@nostd`/freestanding (sin libm, sin OpenMP, sin `NEX0_EXPORT`, `fma` con guardia) y modo host con **OpenMP energético** en `par-for` / `reduce-sum` / `reduce-max` con umbral `if((_nx_end - _nx_s) >= 16384)`; kernels **OpenCL** SoA (`float4`, `half4`, `char4 i8`) con perfiles Strict/Balanced/Fast; descriptor **ABI JSON** (`nex0/1.3`); puentes **Rust FFI** (`extern "C"`), **TypeScript `koffi`** y **WASM `AudioWorklet`** (`AudioWorkletProcessor`, vistas `Float32Array` cacheadas, `process()` sincrónico sin `async`, `out_ptr` para retornos de struct). |
| `nex0-opencl` | 1.3.0 | Capa OpenCL: `ffi` sondeo headless opcional de `libOpenCL` (nunca panic); `roofline` modelo Roofline y despachador **Optimus** de 3 niveles (CPU AVX2 / iGPU compartida / dGPU residente / dGPU despertar desde D3cold); `arena` **`PersistentSoAArena`** (presupuesto de VRAM, alineación 128 B, 3 GiB por defecto / 4 GiB GTX 1650); `clbin_cache` caché atómica de binarios `.clbin` con cuota y evicción, fuera de `C:`. |
| `nex0-mcp` | 1.3.0 | Servidor **MCP STDIO JSON-RPC 2.0** (puro Rust, cero dependencias externas). 5 herramientas: `nex0_boot`, `nex0_patch_verify_bench`, `nex0_emit_c23`, `nex0_emit_opencl_and_abi`, `nex0_refresh_ai_map`. |

## Kernels de referencia

Cinco kernels `.nex` en `kernels/` (todos `@nostd`, verificados estáticamente): `biblioteca_vector_rrf`, `clinica_metricas_live`, `dsp_vad_pre`, `tributario_sii_clp`, `utf8_guardias_clinicas`. Usan structs `@soa`, uniones discriminadas, efectos `@pure`/`@par`, `par-for`, `reduce-sum`, `match` exhaustivo y `export-fn`.

## Mapa de IA (`.nemo/MAP.sil`)

La herramienta `nex0_refresh_ai_map` parsea todos los `*.nex` de `kernels/` y escribe de forma atómica (`.tmp` + `rename`) el mapa compacto `.nemo/MAP.sil`:

```
#AXIR-MAP v1
M biblioteca_vector_rrf  [@nostd] uses: inv:1
F buscar_coseno_filtrado par  [@export] [L9:L38] (corpus:buf(f32),query:buf(f32),...) -> i64 deps: hash:0000b0e0
...
```

Cada módulo (`M`), struct (`S`), union (`U`) y función (`F`) ocupa ~1 línea con nombre, efecto, rango de líneas, parámetros, tipo de retorno, dependencias y hash FNV-1a de firma.

## Servidor MCP STDIO

Punto de entrada STDIO JSON-RPC 2.0. Ejemplo de refresco del mapa de IA:

```bash
printf '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"nex0_refresh_ai_map","arguments":{"kernels_dir":"kernels","out_path":".nemo/MAP.sil"}}}\n' | \
  TMPDIR="$PWD/.cache/tmp" cargo run -q -p nex0-mcp
```

Respuesta esperada: `{"ok":true,"kernels_parsed":5,"out_path":".nemo/MAP.sil"}`.

## Verificación

Los temporales quedan dentro del árbol del proyecto (`.cache/tmp`), nunca fuera ni en `C:`:

```bash
export TMPDIR="$PWD/.cache/tmp"
export TEMP="$PWD/.cache/tmp"
export TMP="$PWD/.cache/tmp"

# Suite completa del workspace (4 crates)
TMPDIR="$PWD/.cache/tmp" cargo test --workspace
```

Esto ejecuta: parseo y verificación estática de los 5 kernels (incluidos 5 casos negativos P0: `E_PURE_CALLS_PAR`, `E_PAR_DATA_RACE`, `E_REDUCE_INVALID_STMT`, `E_ALIAS_MUT_BUF`, `E_EXHAUSTIVE_MATCH`), emisión de `#AXIR-MAP v1` con ahorro >= 65 % de bytes, patch transaccional válido + rollback byte-exacto, emisión C23 `@nostd` (cero `__builtin_cpu_init`, `#pragma omp`, `NEX0_EXPORT`) compilable con `gcc -std=c23 -ffreestanding`, OpenMP con umbral 16384, kernels OpenCL `float4`/`half4`/`char4 i8`, despachador Optimus (D3cold vs residente, ahorro f16/i8), `PersistentSoAArena` (presupuesto VRAM, alineación 128 B), caché `.clbin` atómico con cuota, sondeo OpenCL headless sin panic, puentes FFI/koffi/AudioWorklet y las 5 herramientas MCP.

## Licencia

MIT License — see [LICENSE](LICENSE).
