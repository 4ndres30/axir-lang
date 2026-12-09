//! `nex0-codegen` — generación de kernels OpenCL y descriptor ABI para NEX-0 v1.3.0.
//!
//! Norte NEX-0: código optimizado para entendimiento, lectura y modificación por IA
//! (cero ergonomía humana). Símbolos autodescriptivos, tipos explícitos, pocas
//! abstracciones innecesarias y comentado denso de intención.

/// Generación de kernels OpenCL (float4 / half4 / char4 i8 SoA cosine).
pub mod opencl;

/// Emisión de descriptor ABI JSON compacto de un `ModuleIr`.
pub mod abi;

/// Emisión de código C23 (modo `@nostd`/freestanding y modo host con OpenMP).
pub mod c23;

/// Puentes de emisión multiplataforma: Rust FFI, TypeScript koffi y WASM AudioWorklet.
pub mod bridges;
