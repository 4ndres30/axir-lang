//! `ai_map.rs` — Mapa nativo de IA para NEX-0 v1.3.0.
//!
//! Genera el `#AXIR-MAP v1` compacto, un slice bidireccional de simbolos
//! (`SymbolSlice`) y un parcheador transaccional (`patch_symbol_transactional`)
//! que valida antes de escribir y hace rollback byte-exacto ante fallo.
//! Cero dependencias externas. Solo stdlib de Rust.

use crate::ast::{Diagnostic, FnIr, ModuleIr, Span};
use crate::parser::parse_module;
use crate::verifier::verify_module;
use std::path::Path;

/// FNV-1a 64-bit sobre bytes de `s`, truncado a 8 hex (16 bits de collisión
/// aceptable para el mapa compacto de simbolos).
pub fn fnv1a_8hex(s: &str) -> String {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h: u64 = FNV_OFFSET;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    format!("{:08x}", h & 0xFFFF)
}

/// NxType plano a string para comparar / hashear firmas.
fn nx_type_to_str(ty: &crate::ast::NxType) -> String {
    match ty {
        crate::ast::NxType::U8 => "u8".to_string(),
        crate::ast::NxType::I8 => "i8".to_string(),
        crate::ast::NxType::U16 => "u16".to_string(),
        crate::ast::NxType::I16 => "i16".to_string(),
        crate::ast::NxType::U32 => "u32".to_string(),
        crate::ast::NxType::I32 => "i32".to_string(),
        crate::ast::NxType::U64 => "u64".to_string(),
        crate::ast::NxType::I64 => "i64".to_string(),
        crate::ast::NxType::F16 => "f16".to_string(),
        crate::ast::NxType::F32 => "f32".to_string(),
        crate::ast::NxType::F64 => "f64".to_string(),
        crate::ast::NxType::Bool => "bool".to_string(),
        crate::ast::NxType::Void => "void".to_string(),
        crate::ast::NxType::Buf(inner) => format!("buf({})", nx_type_to_str(inner)),
        crate::ast::NxType::Struct(n) => n.clone(),
        crate::ast::NxType::Union(n) => n.clone(),
    }
}

/// Hash de firma de una FnIr: `name(p1:t1,p2:t2):ret`.
fn sig_hash_of_fn(f: &FnIr) -> String {
    let mut parts: Vec<String> = Vec::new();
    parts.push(f.name.clone());
    parts.push("(".to_string());
    for (i, p) in f.params.iter().enumerate() {
        if i > 0 {
            parts.push(",".to_string());
        }
        parts.push(format!("{}:{}", p.name, nx_type_to_str(&p.ty)));
    }
    parts.push("):".to_string());
    parts.push(nx_type_to_str(&f.ret_type));
    fnv1a_8hex(&parts.join(""))
}

/// Tipo NxType como nombre simple para `transitive_types`.
fn nx_type_name(ty: &crate::ast::NxType) -> Option<String> {
    match ty {
        crate::ast::NxType::Struct(n) => Some(n.clone()),
        crate::ast::NxType::Union(n) => Some(n.clone()),
        crate::ast::NxType::Buf(inner) => nx_type_name(inner),
        _ => None,
    }
}

/// Tipos transitivos (structs/unions) referenciados en la firma de una fn.
fn transitive_types_of_fn(f: &FnIr) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for p in &f.params {
        if let Some(n) = nx_type_name(&p.ty) {
            if !out.contains(&n) {
                out.push(n);
            }
        }
    }
    if let Some(n) = nx_type_name(&f.ret_type) {
        if !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// Llamadas `(call fn ...)` contenidas en un cuerpo de SExprs (callees directos).
fn callees_of_body(body: &[crate::ast::SExpr]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for stmt in body {
        collect_callees(stmt, &mut out);
    }
    out
}

fn collect_callees(sexpr: &crate::ast::SExpr, out: &mut Vec<String>) {
    match sexpr {
        crate::ast::SExpr::List { items, .. } => {
            if items.is_empty() {
                return;
            }
            let is_call = matches!(&items[0], crate::ast::SExpr::Atom {
                kind: crate::ast::AtomKind::Sym,
                val,
                ..
            } if val == "call");
            if is_call && items.len() >= 2 {
                if let crate::ast::SExpr::Atom {
                    kind: crate::ast::AtomKind::Sym,
                    val,
                    ..
                } = &items[1]
                {
                    if !out.contains(val) {
                        out.push(val.clone());
                    }
                }
            }
            for item in &items[1..] {
                collect_callees(item, out);
            }
        }
        crate::ast::SExpr::Atom { .. } => {}
    }
}

/// Devuelve el `Span` de la primera declaración de nivel superior cuyo nombre
/// coincida con `symbol`, buscando en `top_level_spans` de `raw_source`.
fn span_of_symbol_in_source(m: &ModuleIr, symbol: &str) -> Option<Span> {
    // Buscar por nombre entre structs/unions/fns y usar su span directo.
    for s in &m.structs {
        if s.name == symbol {
            return Some(s.span.clone());
        }
    }
    for u in &m.unions {
        if u.name == symbol {
            return Some(u.span.clone());
        }
    }
    for f in &m.fns {
        if f.name == symbol {
            return Some(f.span.clone());
        }
    }
    None
}

/// Línea de inicio y fin (1-based) a partir de byte offsets en `raw_source`.
fn byte_range_to_lines(source: &str, start: usize, end: usize) -> (usize, usize) {
    let mut start_line = 1usize;
    let mut end_line = 1usize;
    let mut cur = 0usize;
    for (i, ch) in source.char_indices() {
        if cur >= start && start_line == 1 {
            // start_line ya se fija al primer salto de linea antes de start.
        }
        if ch == '\n' {
            let line_end = cur + 1;
            if line_end <= start {
                start_line += 1;
            }
            if line_end <= end {
                end_line += 1;
            }
        }
        cur = i + 1;
    }
    // Ajuste: contar saltos de linea estrictamente antes de start/end.
    start_line = 1 + source[..start.min(source.len())].matches('\n').count();
    end_line = 1 + source[..end.min(source.len())].matches('\n').count();
    (start_line, end_line)
}

/// Resumen compacto `#AXIR-MAP v1`: ~1 linea por simbolo.
pub fn emit_ai_map(modules: &[&ModuleIr]) -> String {
    let mut out: String = String::from("#AXIR-MAP v1\n");
    for m in modules.iter() {
        let nostd_tag = if m.nostd { " [@nostd]" } else { "" };
        out.push_str(&format!(
            "M {} {} uses:{} inv:{}\n",
            m.name,
            nostd_tag,
            m.uses.join(","),
            m.invariants.len()
        ));
        for s in &m.structs {
            let soa_tag = if s.is_soa { " @soa" } else if s.packed { " @packed" } else { "" };
            let (ls, le) = byte_range_to_lines(&m.raw_source, s.span.start, s.span.end);
            out.push_str(&format!(
                "S {} {} [L{}:L{}] fields:{}\n",
                s.name,
                soa_tag,
                ls,
                le,
                s.fields.len()
            ));
        }
        for u in &m.unions {
            let (ls, le) = byte_range_to_lines(&m.raw_source, u.span.start, u.span.end);
            out.push_str(&format!(
                "U {} [L{}:L{}] variants:{}\n",
                u.name, ls, le, u.variants.len()
            ));
        }
        for f in &m.fns {
            let export_tag = if f.exported { " [@export]" } else { "" };
            let (ls, le) = byte_range_to_lines(&m.raw_source, f.span.start, f.span.end);
            let params: String = f
                .params
                .iter()
                .map(|p| format!("{}:{}", p.name, nx_type_to_str(&p.ty)))
                .collect::<Vec<_>>()
                .join(",");
            let deps: String = callees_of_body(&f.body).join(",");
            let hash = sig_hash_of_fn(f);
            out.push_str(&format!(
                "F {} {} {} [L{}:L{}] ({})->{} deps:{} hash:{}\n",
                f.name,
                f.effect,
                export_tag,
                ls,
                le,
                params,
                nx_type_to_str(&f.ret_type),
                deps,
                hash
            ));
        }
    }
    out
}

/// Slice bidireccional de un simbolo dentro de un modulo.
pub struct SymbolSlice {
    pub symbol: String,
    pub kind: String,        // "fn" | "struct" | "union"
    pub span_lines: (usize, usize),
    pub source: String,      // raw_source[start..end]
    pub callers: Vec<String>, // otras FnIr que contienen (call <symbol> ...)
    pub callees: Vec<String>, // llamadas directas dentro del simbolo
    pub transitive_types: Vec<String>,
    pub module_invariants: Vec<String>,
    pub sig_hash: String,
}

/// Busca el simbolo en `m.fns`/`m.structs`/`m.unions`, extrae `source` usando
/// `span.start..span.end` sobre `m.raw_source`, recolecta callees/callers,
/// transitive_types y sig_hash.
pub fn slice_symbol(m: &ModuleIr, symbol: &str) -> Option<SymbolSlice> {
    // Determinar kind y span.
    let (kind, span, sig_hash) = if let Some(f) = m.fns.iter().find(|f| f.name == symbol) {
        ("fn".to_string(), f.span.clone(), sig_hash_of_fn(f))
    } else if let Some(s) = m.structs.iter().find(|s| s.name == symbol) {
        ("struct".to_string(), s.span.clone(), String::new())
    } else if let Some(u) = m.unions.iter().find(|u| u.name == symbol) {
        ("union".to_string(), u.span.clone(), String::new())
    } else {
        return None;
    };

    let source = m.raw_source[span.start..span.end].to_string();
    let span_lines = byte_range_to_lines(&m.raw_source, span.start, span.end);

    // Callees directos del simbolo.
    let callees = match m.fns.iter().find(|f| f.name == symbol) {
        Some(f) => callees_of_body(&f.body),
        None => Vec::new(),
    };

    // Callers: otras FnIr cuyo cuerpo contiene (call <symbol> ...).
    let mut callers: Vec<String> = Vec::new();
    for f in &m.fns {
        if f.name == symbol {
            continue;
        }
        if callees_of_body(&f.body).iter().any(|c| c == symbol) {
            callers.push(f.name.clone());
        }
    }

    // Transitive types de la firma (solo fn).
    let transitive_types = match m.fns.iter().find(|f| f.name == symbol) {
        Some(f) => transitive_types_of_fn(f),
        None => Vec::new(),
    };

    Some(SymbolSlice {
        symbol: symbol.to_string(),
        kind,
        span_lines,
        source,
        callers,
        callees,
        transitive_types,
        module_invariants: m.invariants.clone(),
        sig_hash,
    })
}

/// Parche transaccional: lee archivo, parsea `ModuleIr`, busca `Span` del
/// simbolo, reemplaza en memoria `raw_source[..start] + replacement +
/// raw_source[end..]`, valida `parse_module` + identidad del simbolo +
/// `verify_module` ANTES de escribir a `<path>.tmp` y renombrar con
/// `std::fs::rename`. Rollback byte-exacto ante cualquier fallo.
pub fn patch_symbol_transactional(
    path: &Path,
    symbol: &str,
    replacement: &str,
) -> Result<String, Vec<Diagnostic>> {
    let original = std::fs::read_to_string(path)
        .map_err(|_| vec![Diagnostic {
            error_code: "E_IO_READ".to_string(),
            message: format!("No se pudo leer {}", path.display()),
            line: 1,
            col: 1,
            fix_hint: "Verifique la ruta del archivo".to_string(),
        }])?;

    let mut m = parse_module(&original, path.file_name().unwrap_or_default().to_string_lossy().as_ref())
        .map_err(|e| vec![e])?;

    let span = span_of_symbol_in_source(&m, symbol)
        .ok_or_else(|| vec![Diagnostic {
            error_code: "E_SYMBOL_NOT_FOUND".to_string(),
            message: format!("Simbolo '{}' no encontrado en {}", symbol, path.display()),
            line: 1,
            col: 1,
            fix_hint: "Verifique el nombre del simbolo".to_string(),
        }])?;

    // Reemplazo en memoria sobre raw_source.
    let mut patched_source = String::new();
    patched_source.push_str(&original[..span.start]);
    patched_source.push_str(replacement);
    patched_source.push_str(&original[span.end..]);

    // Re-parsear el parche para confirmar identidad del simbolo.
    let patched_m = parse_module(&patched_source, &m.name).map_err(|e| vec![e])?;
    let symbol_still_exists = patched_m.fns.iter().any(|f| f.name == symbol)
        || patched_m.structs.iter().any(|s| s.name == symbol)
        || patched_m.unions.iter().any(|u| u.name == symbol);
    if !symbol_still_exists {
        return Err(vec![Diagnostic {
            error_code: "E_SYMBOL_LOST".to_string(),
            message: format!("El parche elimina el simbolo '{}'", symbol),
            line: span.line,
            col: span.col,
            fix_hint: "El replacement debe conservar la declaracion del simbolo".to_string(),
        }]);
    }

    // Verificar estatica antes de escribir.
    verify_module(&patched_m).map_err(|d| d)?;

    // Escribir a <path>.tmp y renombrar (atomic en el mismo filesystem).
    let tmp_path = path.with_extension("tmp");
    std::fs::write(&tmp_path, &patched_source).map_err(|_| {
        vec![Diagnostic {
            error_code: "E_IO_WRITE_TMP".to_string(),
            message: format!("No se pudo escribir {}", tmp_path.display()),
            line: 1,
            col: 1,
            fix_hint: "Verifique permisos de escritura".to_string(),
        }]
    })?;
    std::fs::rename(&tmp_path, path).map_err(|_| {
        // Intento de rollback: eliminar el .tmp si queda.
        let _ = std::fs::remove_file(&tmp_path);
        vec![Diagnostic {
            error_code: "E_IO_RENAME".to_string(),
            message: format!("No se pudo renombrar {} a {}", tmp_path.display(), path.display()),
            line: 1,
            col: 1,
            fix_hint: "Verifique que ambos paths esten en el mismo filesystem".to_string(),
        }]
    })?;

    Ok(patched_source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::ModuleIr;
    use std::path::PathBuf;

    /// Lee un kernel desde ../../kernels/<name>.nex relativo al crate.
    fn read_kernel(name: &str) -> String {
        use std::fs;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("kernels")
            .join(format!("{}.nex", name));
        fs::read_to_string(&path).unwrap_or_else(|_| panic!("No se pudo leer {}", path.display()))
    }

    /// Parse los 5 kernels como ModuleIr.
    fn parse_all_kernels() -> Vec<ModuleIr> {
        let names = [
            "biblioteca_vector_rrf",
            "clinica_metricas_live",
            "dsp_vad_pre",
            "tributario_sii_clp",
            "utf8_guardias_clinicas",
        ];
        let mut mods: Vec<ModuleIr> = Vec::new();
        for n in names {
            let src = read_kernel(n);
            let m = crate::parser::parse_module(&src, n).unwrap_or_else(|e| {
                panic!("Parse fallo para '{n}': {:?}", e)
            });
            mods.push(m);
        }
        mods
    }

    /// 1) emit_ai_map sobre los 5 kernels: cabecera y ahorro >= 65% bytes.
    #[test]
    fn emit_ai_map_five_kernels_savings_ge_65pct() {
        let mods: Vec<ModuleIr> = parse_all_kernels();
        let refs: Vec<&ModuleIr> = mods.iter().collect();
        let map = emit_ai_map(&refs);
        assert!(map.starts_with("#AXIR-MAP v1"), "mapa debe iniciar con cabecera");

        let total_original: usize = mods.iter().map(|m| m.raw_source.len()).sum();
        let total_map: usize = map.len();
        let savings = 1.0 - (total_map as f64 / total_original as f64);
        assert!(
            savings >= 0.65,
            "ahorro del mapa {:.1}% < 65% (orig={} map={})",
            savings * 100.0,
            total_original,
            total_map
        );
    }

    /// 2) slice_symbol sobre tributario_sii_clp: `calcular_bhe_sii` tiene a
    /// `liquidar_estado_mp` en callers.
    #[test]
    fn slice_symbol_tributario_calcular_bhe_sii_callers() {
        let src = read_kernel("tributario_sii_clp");
        let m = crate::parser::parse_module(&src, "tributario_sii_clp").unwrap();
        let slice = slice_symbol(&m, "calcular_bhe_sii").expect("simbolo calcular_bhe_sii");
        assert_eq!(slice.kind, "fn");
        assert!(!slice.source.is_empty());
        assert!(slice.callers.contains(&"liquidar_estado_mp".to_string()),
            "callers de calcular_bhe_sii: {:?}", slice.callers);
        // sig_hash no vacio para fn.
        assert!(!slice.sig_hash.is_empty());
        assert_eq!(slice.sig_hash.len(), 8);
    }

    /// 3) patch_symbol_transactional en ../../.cache/tmp/test_patch.nex:
    /// parche valido y rollback byte-exacto ante parche con E_PURE_CALLS_PAR.
    #[test]
    fn patch_symbol_transactional_valid_and_rollback() {
        std::fs::create_dir_all(std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".cache")
            .join("tmp"))
            .unwrap();
        let tmp_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".cache")
            .join("tmp");
        let path = tmp_dir.join("test_patch.nex");

        let original = r#"(mod m @nostd
  (fn foo @par ((x val i64)) i64 (ret x))
  (fn bar @pure ((x val i64)) i64 (ret (call foo x))))"#;
        std::fs::write(&path, original).unwrap();

        // Parche valido: `foo` pasa a @pure para que `bar` @pure pueda llamarlo
        // sin violar E_PURE_CALLS_PAR.
        let replacement = r#"(fn foo @pure ((x val i64)) i64 (ret (+ x 1)))"#;
        let result = patch_symbol_transactional(&path, "foo", replacement);
        assert!(result.is_ok(), "parche valido debe pasar: {:?}", result.err());
        let after = std::fs::read_to_string(&path).unwrap();
        assert!(after.contains("(ret (+ x 1))"));
        // Volver a original para el siguiente test.
        std::fs::write(&path, original).unwrap();

        // Parche invalido: `bar` @pure llama a `foo` @par -> E_PURE_CALLS_PAR.
        // Reemplazamos `bar` por una version que sigue llamando a `foo` (invalido).
        let bad_replacement = r#"(fn bar @pure ((x val i64)) i64 (ret (call foo x)))"#;
        let before_again = std::fs::read_to_string(&path).unwrap();
        let result_bad = patch_symbol_transactional(&path, "bar", bad_replacement);
        assert!(result_bad.is_err(), "parche invalido debe fallar");
        // Rollback byte-exacto: el archivo no cambio.
        let after_bad = std::fs::read_to_string(&path).unwrap();
        assert_eq!(after_bad, before_again, "rollback byte-exacto fallo");
    }
}
