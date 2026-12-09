# AGENTS.md — axir-lang (rama `release/nex0-v1.3.0`)

## Politica absoluta CERO PYTHON (PYTHON-ZERO)

Queda **prohibido** escribir, editar, parchar o mantener cualquier código `.py` en este repositorio.

- Solo se permiten lenguajes: **Rust** (`.rs`, `Cargo.toml`), **NEX-0** (`.nex`), **Markdown** y **TOML**.
- El directorio `_ref_python/` (y `_ref_python/tests/`) es **referencia congelada de solo lectura**: contiene el código Python heredado archivado con `git mv`. No se modifica, no se ejecuta como fuente de verdad, solo se consulta como referencia histórica.
- Cualquier archivo `.py` nuevo debe ser rechazado. Si aparece uno, moverse inmediatamente a `_ref_python/` o eliminarse.

## Norte del proyecto NEX-0

El código debe optimizarse para:

1. **Entendimiento, lectura y modificacion por IA** (cero ergonomia humana): simbolos autodescriptivos, poca abstraccion innecesaria, tipos explicitos, comentado denso de intencion, estructuras planas y predecibles.
2. **Maximo aprovechamiento del hardware**:
   - CPU: Intel i5-10300H (AVX2 + FMA).
   - GPU: NVIDIA GTX 1650, Turing, SM 7.5, OpenCL.
   - WASM: SIMD128.
   - Sistema objetivo: NextZero OS (`@nostd`, sin stdlib pesada donde sea posible).
3. **Maxima eficiencia energetica, de potencia y de tiempo**: minimizar ciclos, allocations y movimientos de memoria; favorecer algoritmos lineales y cache-friendly.

## Aislamiento de temporales

Ningun temporal se escribe en `C:` ni fuera del arbol del proyecto salvo:
- `NEX0_TMPDIR` / `.cache/tmp` (raiz del repo), exportado en cada sesion:
  ```sh
  export TMPDIR="$PWD/.cache/tmp"
  export TEMP="$PWD/.cache/tmp"
  export TMP="$PWD/.cache/tmp"
  ```
- Los temporales de compilación de Rust (`target/`) quedan gestionados por Cargo y `.gitignore`.

## Trabajo en rama

Trabajar **EXCLUSIVAMENTE** en `release/nex0-v1.3.0`. No tocar `main`, `ta-silicio` ni `nemo-gate`.
