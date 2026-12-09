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
pub mod ai_map;
pub mod ast;
pub mod lexer;
pub mod parser;
pub mod verifier;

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

    /// Verifica que un kernel real pase la verificacion estatica sin diagnosticos.
    fn verify_kernel_passes(name: &str) {
        let src = read_kernel(name);
        let m = crate::parser::parse_module(&src, name).unwrap_or_else(|e| {
            panic!("Parse fallo para '{name}': {:?}", e)
        });
        match crate::verifier::verify_module(&m) {
            Ok(()) => {}
            Err(d) => panic!(
                "Kernel '{name}' tuvo diagnosticos inesperados: {:?}",
                d
            ),
        }
    }

    #[test]
    fn verify_kernel_tributario_sii_clp() {
        verify_kernel_passes("tributario_sii_clp");
    }

    #[test]
    fn verify_kernel_clinica_metricas_live() {
        verify_kernel_passes("clinica_metricas_live");
    }

    #[test]
    fn verify_kernel_dsp_vad_pre() {
        verify_kernel_passes("dsp_vad_pre");
    }

    #[test]
    fn verify_kernel_utf8_guardias_clinicas() {
        verify_kernel_passes("utf8_guardias_clinicas");
    }

    #[test]
    fn verify_kernel_biblioteca_vector_rrf() {
        verify_kernel_passes("biblioteca_vector_rrf");
    }

    /// 5 casos negativos P0: cada uno debe producir el codigo de error esperado.
    fn expect_error(src: &str, mod_name: &str, expected_code: &str) {
        let m = crate::parser::parse_module(src, mod_name).unwrap_or_else(|e| {
            panic!("Parse fallo en caso negativo '{expected_code}': {:?}", e)
        });
        match crate::verifier::verify_module(&m) {
            Ok(()) => panic!("Se esperaba diagnostico '{expected_code}' pero no hubo ninguno"),
            Err(d) => {
                assert!(
                    d.iter().any(|x| x.error_code == expected_code),
                    "Se esperaba '{expected_code}' en: {:?}",
                    d
                );
            }
        }
    }

    #[test]
    fn verify_negative_pure_calls_par() {
        let src = r#"(mod m @nostd
  (fn foo @par ((x val i64)) i64 (ret x))
  (fn bar @pure ((x val i64)) i64 (ret (call foo x))))"#;
        expect_error(src, "m", "E_PURE_CALLS_PAR");
    }

    #[test]
    fn verify_negative_par_data_race() {
        let src = r#"(mod m @nostd
  (fn foo @par ((lote mut (buf i64)) (n val i64)) void
    (var acc i64 0)
    (par-for i 0 n
      (set acc (+ acc 1)))))"#;
        expect_error(src, "m", "E_PAR_DATA_RACE");
    }

    #[test]
    fn verify_negative_reduce_invalid_stmt() {
        let src = r#"(mod m @nostd
  (fn foo @pure ((lote mut (buf i64)) (n val i64)) i64
    (var total i64 0)
    (reduce-sum total i 0 n (ret 5))))"#;
        expect_error(src, "m", "E_REDUCE_INVALID_STMT");
    }

    #[test]
    fn verify_negative_alias_mut_buf() {
        // Mismo identificador de buffer `buf1` pasado a un parametro `mut` y a uno `ref`
        // en una (call ...): alias prohibido (E_ALIAS_MUT_BUF).
        let src = r#"(mod m @nostd
  (fn foo @par ((a mut (buf f32)) (b ref (buf f32)) (n val i64)) void
    (par-for i 0 n
      (store a i (f32 0.0))))
  (fn bar @pure ((buf1 mut (buf f32)) (n val i64)) void
    (call foo buf1 buf1 n)))"#;
        expect_error(src, "m", "E_ALIAS_MUT_BUF");
    }

    #[test]
    fn verify_negative_exhaustive_match() {
        let src = r#"(mod m @nostd
  (union Estado (A i64) (B i64))
  (fn foo @pure ((s val Estado)) i64
    (match s
      (A x (ret x)))))"#;
        expect_error(src, "m", "E_EXHAUSTIVE_MATCH");
    }
}
