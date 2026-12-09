//! `nex0-opencl` — Enlace OpenCL, Roofline/Optimus, Arena SoA y caché `.clbin`
//! para NEX-0 v1.3.0.
//!
//! Cero dependencias externas (solo stdlib). Detecta dispositivos OpenCL
//! reales vía carga dinámica sin fallar en entornos headless sin ICD.

pub mod arena;
pub mod clbin_cache;
pub mod ffi;
pub mod roofline;

// Re-exportes convenientes.
pub use arena::{ArenaError, PersistentSoAArena};
pub use clbin_cache::ClbinCache;
pub use ffi::{probe_opencl, probe_opencl_headless, OpenClProbe};
pub use roofline::{
    decide_optimus, HardwareProfile, OptimusDecision, PrecisionProfile,
    TrafficStats, WorkloadDesc,
};
