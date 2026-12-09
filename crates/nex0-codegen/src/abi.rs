//! `abi.rs` — Emisión de ABI JSON para NEX-0 v1.3.0.
//! Genera un descriptor JSON compacto de un `ModuleIr` con direccionalidad
//! de parámetros (`in` / `out` / `inout`).

use nex0_core::ast::{ModuleIr, NxType};
use nex0_core::ai_map::fnv1a_8hex;

/// Direccionalidad de un parámetro en la ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamDir {
    In,
    Out,
    InOut,
}

impl ParamDir {
    /// Resuelve la direccionalidad a partir del `mode` de `ParamIr` y el nombre.
    ///
    /// - `ref` -> `in`
    /// - `mut` -> `out` si el nombre empieza por `out_`, si no `inout`
    /// - `val` (y cualquier otro) -> `in`
    pub fn from_mode_and_name(mode: &str, name: &str) -> ParamDir {
        match mode {
            "ref" => ParamDir::In,
            "mut" => {
                if name.starts_with("out_") {
                    ParamDir::Out
                } else {
                    ParamDir::InOut
                }
            }
            _ => ParamDir::In,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ParamDir::In => "in",
            ParamDir::Out => "out",
            ParamDir::InOut => "inout",
        }
    }
}

/// Escapa una cadena para incluirla como literal JSON.
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Representa un tipo NxType como string para la ABI.
fn nx_type_abi_str(ty: &NxType) -> String {
    match ty {
        NxType::U8 => "u8".to_string(),
        NxType::I8 => "i8".to_string(),
        NxType::U16 => "u16".to_string(),
        NxType::I16 => "i16".to_string(),
        NxType::U32 => "u32".to_string(),
        NxType::I32 => "i32".to_string(),
        NxType::U64 => "u64".to_string(),
        NxType::I64 => "i64".to_string(),
        NxType::F16 => "f16".to_string(),
        NxType::F32 => "f32".to_string(),
        NxType::F64 => "f64".to_string(),
        NxType::Bool => "bool".to_string(),
        NxType::Void => "void".to_string(),
        NxType::Buf(inner) => format!("buf({})", nx_type_abi_str(inner)),
        NxType::Struct(n) => n.clone(),
        NxType::Union(n) => n.clone(),
    }
}

/// Emite el descriptor ABI JSON compacto de un módulo.
///
/// Formato: `{"abi":"nex0/1.3","mod":"...","hash":"0x...","types":[...],"fns":[...]}`
pub fn emit_abi_json(m: &ModuleIr) -> String {
    let hash = fnv1a_8hex(&m.name);
    let mut types_collected: Vec<String> = Vec::new();

    fn collect_types(ty: &NxType, out: &mut Vec<String>) {
        match ty {
            NxType::Struct(n) | NxType::Union(n) => {
                if !out.contains(n) {
                    out.push(n.clone());
                }
            }
            NxType::Buf(inner) => collect_types(inner, out),
            _ => {}
        }
    }

    for f in &m.fns {
        for p in &f.params {
            collect_types(&p.ty, &mut types_collected);
        }
        collect_types(&f.ret_type, &mut types_collected);
    }
    for s in &m.structs {
        if !types_collected.contains(&s.name) {
            types_collected.push(s.name.clone());
        }
    }
    for u in &m.unions {
        if !types_collected.contains(&u.name) {
            types_collected.push(u.name.clone());
        }
    }

    let mut out = String::new();
    out.push_str("{\"abi\":\"nex0/1.3\",\"mod\":\"");
    out.push_str(&json_escape(&m.name));
    out.push_str("\",\"hash\":\"0x");
    out.push_str(&hash);
    out.push_str("\",\"types\":[");
    for (i, t) in types_collected.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\"");
        out.push_str(&json_escape(t));
        out.push_str("\"");
    }
    out.push_str("],\"fns\":[");
    for (fi, f) in m.fns.iter().enumerate() {
        if fi > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":\"");
        out.push_str(&json_escape(&f.name));
        out.push_str("\",\"exported\":");
        out.push_str(if f.exported { "true" } else { "false" });
        out.push_str(",\"effect\":\"");
        out.push_str(&json_escape(&f.effect));
        out.push_str("\",\"ret_type\":\"");
        out.push_str(&json_escape(&nx_type_abi_str(&f.ret_type)));
        out.push_str("\",\"params\":[");
        for (pi, p) in f.params.iter().enumerate() {
            if pi > 0 {
                out.push(',');
            }
            let dir = ParamDir::from_mode_and_name(&p.mode, &p.name);
            out.push_str("{\"name\":\"");
            out.push_str(&json_escape(&p.name));
            out.push_str("\",\"dir\":\"");
            out.push_str(dir.as_str());
            out.push_str("\",\"type\":\"");
            out.push_str(&json_escape(&nx_type_abi_str(&p.ty)));
            out.push_str("\"}");
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use nex0_core::ast::*;

    fn make_span() -> Span {
        Span { line: 1, col: 1, start: 0, end: 0 }
    }

    fn mk_module() -> ModuleIr {
        ModuleIr {
            name: "test_mod".to_string(),
            nostd: true,
            uses: Vec::new(),
            intents: Vec::new(),
            invariants: Vec::new(),
            structs: vec![StructIr {
                name: "Vec3".to_string(),
                is_soa: false,
                packed: false,
                fields: vec![FieldIr {
                    name: "x".to_string(),
                    ty: NxType::F32,
                    span: make_span(),
                }],
                span: make_span(),
            }],
            unions: Vec::new(),
            fns: vec![
                FnIr {
                    name: "cos_sim".to_string(),
                    exported: true,
                    effect: "@pure".to_string(),
                    params: vec![
                        ParamIr {
                            name: "a".to_string(),
                            mode: "ref".to_string(),
                            ty: NxType::Buf(Box::new(NxType::F32)),
                            span: make_span(),
                        },
                        ParamIr {
                            name: "out_result".to_string(),
                            mode: "mut".to_string(),
                            ty: NxType::F32,
                            span: make_span(),
                        },
                    ],
                    ret_type: NxType::F32,
                    body: Vec::new(),
                    intents: Vec::new(),
                    invariants: Vec::new(),
                    span: make_span(),
                },
                FnIr {
                    name: "noop".to_string(),
                    exported: false,
                    effect: "@par".to_string(),
                    params: vec![ParamIr {
                        name: "x".to_string(),
                        mode: "val".to_string(),
                        ty: NxType::I32,
                        span: make_span(),
                    }],
                    ret_type: NxType::Void,
                    body: Vec::new(),
                    intents: Vec::new(),
                    invariants: Vec::new(),
                    span: make_span(),
                },
            ],
            raw_source: "(mod test_mod @nostd)".to_string(),
            top_level_spans: Vec::new(),
        }
    }

    #[test]
    fn emit_abi_json_structure_and_directions() {
        let m = mk_module();
        let json = emit_abi_json(&m);
        assert!(json.starts_with("{\"abi\":\"nex0/1.3\",\"mod\":\"test_mod\",\"hash\":\"0x"));
        assert!(json.contains("\"types\":[\"Vec3\"]"));
        assert!(json.contains("\"name\":\"cos_sim\""));
        assert!(json.contains("\"dir\":\"in\""));
        assert!(json.contains("\"dir\":\"out\""));
        assert!(json.contains("\"name\":\"noop\""));
        assert!(json.ends_with("]}"));
    }
}
