# AXIR — Lenguaje de Programación Compilado Nativo para IA (v0.6.2)

[Read in English](README.md)

**AXIR** (*AI-Executable Intermediate Representation*) es un lenguaje de programación compilado diseñado desde cero para que **agentes de inteligencia artificial** escriban, verifiquen y optimicen sistemas de alto rendimiento sin la fricción de la sintaxis humana, priorizando **velocidad, mínimo consumo de memoria y eficiencia energética** en CPU y GPU.

## Pilares del Proyecto

- **Sintaxis canónica densa en tokens:** S-expressions sin ambigüedades, con tipos estrictos, propiedad explícita (`own`, `ref`, `mut`), efectos (`@pure`, `@par`, `@io`) y sin *garbage collector*.
- **Motor anti-pérdida de contexto (`axir_project_map` y `axir_slice`):** Genera mapas de interfaz `.axir.sig` (sin implementaciones) y corta únicamente el subgrafo mínimo de dependencias junto con memoria de arquitectura incrustada (`intent` / `invariant`).
- **Listo para *bare-metal* (`@nostd`):** Prohíbe llamadas al sistema operativo o *heap* dinámico y valida compilación limpia con `gcc -ffreestanding -c`.
- **Memoria `@soa` óptima para caché y energía:** `(struct-soa ...)` organiza los campos en columnas contiguas alineadas para SIMD/GPU, reduciendo a la mitad la RAM y el tráfico de memoria con `f32`.
- **Adaptativo a cualquier hardware (CPU + GPU):**
  - `profile="adaptive"` genera **un solo binario `.dll`/`.so` universal** que elige en vivo entre **AVX-512**, **AVX2+FMA** y **SSE4.2**.
  - Runtime GPU OpenCL dinámico sin instalar CUDA Toolkit (`OpenCL.dll` / `libOpenCL.so.1` vía `ctypes`, compatible con NVIDIA, AMD e Intel) con **autocalibración PCIe en vivo (~5 ms)** guardada en `~/.axir_hw_cache.json` y *fallback* automático a CPU.
- **Servidor MCP nativo para Google Antigravity IDE:** 10 herramientas sin dependencias externas listas para conectar.

## Benchmarks Reales Verificados

### 1. Física de partículas 2D (3,000,000 partículas × 100 pasos = 300M actualizaciones)
*Equipo real: Notebook Windows — Intel Core 10.ª Gen (8 hilos, AVX2+FMA) + NVIDIA GeForce GTX 1650 (4 GB VRAM, OpenCL sin instalar CUDA), ejecutado desde Google Antigravity IDE.*

| Implementación | Tiempo (ms) | Rendimiento | RAM | Aceleración vs. CPU AVX2 |
| :--- | ---: | ---: | ---: | ---: |
| **AXIR v0.6.1 GPU (GTX 1650, cómputo en VRAM)** | **73.91 ms** | **4,058.9 M act./s** | 57.2 MB | **5.40×** |
| **AXIR v0.6.1 GPU Total (incl. 17.03 ms PCIe)** | **90.94 ms** | **3,298.9 M act./s** | 57.2 MB | **4.39×** |
| **AXIR v0.5 CPU Adaptativa (`@soa f32`, AVX2)** | **398.82 ms** | 752.2 M act./s | 57.2 MB | 1.00× |

*(En el mismo equipo para 10 pasos / 30M actualizaciones: Python puro tardó **13,232.78 ms**, AXIR AoS `f64` **116.25 ms**, AXIR `@soa f32` CPU **44.31–48.92 ms** y AXIR GPU total **37.52 ms**).*

### 2. Escalamiento en Servidor (Intel Xeon 6985P-C, AVX-512, Linux)
- **3M partículas × 10 pasos (`adaptive` → 512-bit AVX-512):** `@soa f32` **12.13 ms** (**2,472.9 M act./s**, 57.2 MB RAM) vs. AoS `f64` **56.01 ms** (114.4 MB RAM) → **4.62× más rápido y 50% menos RAM**.
- **5M `float64` AXPY+ReLU + Producto Punto:** AXIR **3.46 ms** vs. C experto **3.62 ms** vs. C estándar (`gcc -O3`) **11.13 ms** (**3.2× más rápido**) vs. NumPy **39.13 ms** (**11.2× más rápido**).

## Inicio Rápido en Google Antigravity IDE

Requisitos: **Python 3.10+** y **GCC** (en Windows vía MinGW-w64/MSYS2).

1. Descomprime la carpeta `axir-lang`.
2. Registra el servidor MCP en `~/.gemini/config/mcp_config.json` (o `.agents/mcp_config.json`):

```json
{
  "mcpServers": {
    "axir": {
      "command": "python",
      "args": ["C:\\ruta\\a\\axir-lang\\axir_mcp_server.py"]
    }
  }
}
```
3. Reinicia Antigravity y ejecuta `python tests/test_v062_full.py` para verificar tu CPU, tu GPU OpenCL y la autocalibración PCIe.

## Licencia
Licencia MIT — ver [LICENSE](LICENSE).
