# AXIR — AI-Executable Intermediate Representation (v0.6.2)

[Leer en Español](README.es.md)

**AXIR** is an experimental, AI-native compiled programming language designed for **AI agents rather than human ergonomics**. Instead of forcing LLMs to write human-oriented boilerplate or fight slow interpreted runtimes, AXIR pairs a token-dense canonical S-expression AST with strict static verification, anti-context-loss tooling, cache-optimal `@soa` memory layouts, and hardware-adaptive CPU + GPU compilation.

## Core Design Pillars

- **Token-Dense Canonical Grammar:** Unambiguous S-expression syntax with explicit types, ownership (`own`, `ref`, `mut`), and effects (`@pure`, `@par`, `@io`). Zero garbage collector.
- **Anti-Context-Loss Engine (`axir_project_map` & `axir_slice`):** Automatically strips implementation bodies into `.axir.sig` interface maps and extracts minimal dependency subgraphs with embedded `(intent ...)` and `(invariant ...)` architectural memory.
- **Bare-Metal Ready (`@nostd`):** Enforces zero OS/heap/IO dependencies and verifies freestanding compilation (`gcc -ffreestanding -c`).
- **Cache- & Energy-Optimal `@soa` Memory:** `(struct-soa ...)` automatically lowers struct arrays into contiguous, SIMD-friendly column buffers (50% less RAM and bandwidth when paired with `f32`).
- **Hardware-Adaptive Execution (CPU + GPU):**
  - `profile="adaptive"` compiles **one universal `.dll`/`.so`** with runtime CPUID dispatch (`AVX-512` → `AVX2+FMA` → `SSE4.2`).
  - Zero-install dynamic OpenCL GPU runtime (`OpenCL.dll` / `libOpenCL.so.1` via pure `ctypes` — works on NVIDIA, AMD, and Intel GPUs without installing CUDA Toolkit), with **live ~5 ms PCIe bandwidth auto-calibration** (`~/.axir_hw_cache.json`) and automatic CPU fallback.
- **Native MCP Server for Agentic IDEs:** Zero-dependency STDIO JSON-RPC 2.0 server ready for **Google Antigravity IDE**, Cursor, VS Code, and JetBrains AI Assistant.

## Verified Real-World Benchmarks

### 1. 2D Particle Physics (3,000,000 particles × 100 steps = 300M updates)
*Hardware: Windows Laptop — Intel Core 10th Gen (8 threads, AVX2+FMA) + NVIDIA GeForce GTX 1650 (4 GB VRAM, OpenCL without CUDA Toolkit), compiled & run directly from Google Antigravity IDE.*

| Implementation | Time (ms) | Throughput | RAM | Speedup vs. CPU AVX2 |
| :--- | ---: | ---: | ---: | ---: |
| **AXIR v0.6.1 GPU (GTX 1650, VRAM compute)** | **73.91 ms** | **4,058.9 M updates/s** | 57.2 MB | **5.40×** |
| **AXIR v0.6.1 GPU Total (incl. 17.03 ms PCIe)** | **90.94 ms** | **3,298.9 M updates/s** | 57.2 MB | **4.39×** |
| **AXIR v0.5 CPU Adaptive (`@soa f32`, AVX2)** | **398.82 ms** | 752.2 M updates/s | 57.2 MB | 1.00× |

*(On the same laptop for 10 steps / 30M updates: Pure Python took **13,232.78 ms**, AXIR AoS `f64` took **116.25 ms**, AXIR `@soa f32` CPU took **44.31–48.92 ms**, and AXIR GPU total took **37.52 ms**.)*

### 2. Server CPU Scaling (Intel Xeon 6985P-C, AVX-512, Linux)
- **3M particles × 10 steps (`adaptive` auto-dispatched to 512-bit AVX-512):** `@soa f32` **12.13 ms** (**2,472.9 M updates/s**, 57.2 MB RAM) vs. AoS `f64` **56.01 ms** (114.4 MB RAM) → **4.62× faster & 50% less RAM**.
- **5M `float64` Fused AXPY+ReLU + Dot Product:** AXIR **3.46 ms** vs. Hand-tuned C (`-O3 -march=native -fopenmp`) **3.62 ms** vs. Standard C (`gcc -O3`) **11.13 ms** (**3.2× faster**) vs. NumPy **39.13 ms** (**11.2× faster**).

## Quick Start with Google Antigravity IDE

Prerequisites: **Python 3.10+** and **GCC** (Linux/macOS built-in; Windows via MinGW-w64/MSYS2). No external Python packages required for the compiler or MCP server (`numpy` optional for benchmark scripts).

1. Clone or unzip this repository (e.g. `C:\axir-lang` or `~/axir-lang`).
2. Add the server to `~/.gemini/config/mcp_config.json` (or `.agents/mcp_config.json`):

```json
{
  "mcpServers": {
    "axir": {
      "command": "python",
      "args": ["/absolute/path/to/axir-lang/axir_mcp_server.py"]
    }
  }
}
```
*(Use `"python3"` on Linux/macOS and escaped backslashes `\\` on Windows.)*

3. Restart Antigravity, open the folder, and run the automated end-to-end test:
```bash
python tests/test_v062_full.py
```

## Roadmap
- **v0.7:** Direct MLIR/LLVM IR emission (eliminating the C11 lowering stage) + persistent VRAM arenas.
- **v0.8:** Optional CUDA Tensor Core backend + string/byte slices + standalone `.exe`/ELF builds.
- **Long-term:** AI-native heterogeneous runtime and zero-copy systems layer.

## License
MIT License — see [LICENSE](LICENSE).
