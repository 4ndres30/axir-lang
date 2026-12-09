//! `nex0-core` — núcleo del motor NEX-0.
//!
//! Norte NEX-0: código optimizado para entendimiento, lectura y modificación por IA
//! (cero ergonomía humana). Símbolos autodescriptivos, tipos explícitos, pocas
//! abstracciones innecesarias y comentado denso de intención.
//!
//! Hardware objetivo: i5-10300H (AVX2 + FMA), GTX 1650 Turing SM 7.5 OpenCL,
//! WASM SIMD128, NextZero OS (@nostd).
//!
//! Módulos del núcleo NEX-0.
pub mod ast;
pub mod lexer;
pub mod parser;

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

    /// Lee un archivo kernel desde ../../kernels/<name>.nex relativo al crate.
    fn read_kernel(name: &str) -> String {
        use std::fs;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("kernels")
            .join(format!("{}.nex", name));
        fs::read_to_string(&path).unwrap_or_else(|_| panic!("No se pudo leer {}", path.display()))
    }

    /// El estado por defecto del núcleo tras inicialización debe ser `Idle`.
    #[test]
    fn nex0_core_default_status_is_idle() {
        assert_eq!(nex0_core_status(), CoreStatus::Idle);
    }

    #[test]
    fn parse_kernel_tributario_sii_clp() {
        let src = read_kernel("tributario_sii_clp");
        let m = crate::parser::parse_module(&src, "tributario_sii_clp").unwrap();
        assert!(!m.name.is_empty());
        assert!(m.nostd);
        assert!(!m.structs.is_empty());
        assert!(!m.unions.is_empty());
        assert!(!m.fns.is_empty());
    }

    #[test]
    fn parse_kernel_clinica_metricas_live() {
        let src = read_kernel("clinica_metricas_live");
        let m = crate::parser::parse_module(&src, "clinica_metricas_live").unwrap();
        assert!(!m.name.is_empty());
        assert!(!m.fns.is_empty());
    }

    #[test]
    fn parse_kernel_dsp_vad_pre() {
        let src = read_kernel("dsp_vad_pre");
        let m = crate::parser::parse_module(&src, "dsp_vad_pre").unwrap();
        assert!(!m.name.is_empty());
        assert!(!m.fns.is_empty());
    }

    #[test]
    fn parse_kernel_utf8_guardias_clinicas() {
        let src = read_kernel("utf8_guardias_clinicas");
        let m = crate::parser::parse_module(&src, "utf8_guardias_clinicas").unwrap();
        assert!(!m.name.is_empty());
        assert!(!m.fns.is_empty());
    }

    #[test]
    fn parse_kernel_biblioteca_vector_rrf() {
        let src = read_kernel("biblioteca_vector_rrf");
        let m = crate::parser::parse_module(&src, "biblioteca_vector_rrf").unwrap();
        assert!(!m.name.is_empty());
        assert!(!m.fns.is_empty());
    }
}
