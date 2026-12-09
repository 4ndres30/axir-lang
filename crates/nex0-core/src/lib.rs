//! `nex0-core` — núcleo del motor NEX-0.
//!
//! Norte NEX-0: código optimizado para entendimiento, lectura y modificación por IA
//! (cero ergonomía humana). Símbolos autodescriptivos, tipos explícitos, pocas
//! abstracciones innecesarias y comentado denso de intención.
//!
//! Hardware objetivo: i5-10300H (AVX2 + FMA), GTX 1650 Turing SM 7.5 OpenCL,
//! WASM SIMD128, NextZero OS (@nostd).
//!
//! Este archivo es un stub inicial. El dominio real se irá rellenando en Rust
//! a partir de la referencia congelada bajo `_ref_python/`.

/// Punto de entrada lógico del núcleo NEX-0.
///
/// Por ahora no realiza operación alguna; devuelve un marcador de estado
/// inactivo para permitir que el workspace compile y los tests pasen.
pub fn nex0_core_status() -> CoreStatus {
    CoreStatus::Idle
}

/// Estado reportado por `nex0_core_status`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum CoreStatus {
    /// El núcleo está inicializado pero sin carga de trabajo activa.
    Idle,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// El estado por defecto del núcleo tras inicialización debe ser `Idle`.
    #[test]
    fn nex0_core_default_status_is_idle() {
        assert_eq!(nex0_core_status(), CoreStatus::Idle);
    }
}
