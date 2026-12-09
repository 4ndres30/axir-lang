//! `bridges.rs` — Puentes de emisión multiplataforma para NEX-0 v1.3.0.
//! Genera bindings Rust FFI, TypeScript koffi y WASM AudioWorklet a partir
//! de un `ModuleIr`. Norte NEX-0: cero doble evaluación, tipos explícitos,
//! comentarios densos de intención, sin dependencias de Python.

use nex0_core::ast::*;

/// Emite bindings Rust FFI (`extern "C"`) desde un `ModuleIr`.
///
/// Reglas:
/// - Struct `packed`  → `#[repr(C, packed)]` sin `#[derive(Debug)]`.
/// - Struct normal   → `#[repr(C)]` + `#[derive(Debug, Clone, Copy)]`.
/// - Union           → `#[repr(C)] pub struct <Name> { tag: i32, payload: <Name>Payload }`
///                    + `#[repr(C)] pub union <Name>Payload`.
/// - Bloque `extern "C"` con `nex0_active_simd_bits()` y cada `export-fn`.
pub fn emit_rust_ffi(m: &ModuleIr) -> String {
    let mut out = String::new();
    out.push_str("// Rust FFI bindings generadas por nex0-codegen (NEX-0 v1.3.0).\n");
    out.push_str("#![allow(non_camel_case_types, non_snake_case, dead_code, unused)]\n");
    out.push_str("\n");

    // Structs
    for s in &m.structs {
        out.push_str(&emit_rust_struct(s));
    }
    // Unions
    for u in &m.unions {
        out.push_str(&emit_rust_union(u));
    }

    // Bloque extern "C"
    out.push_str("extern \"C\" {\n");
    out.push_str("    pub fn nex0_active_simd_bits() -> i32;\n");
    for f in &m.fns {
        if f.exported {
            out.push_str(&emit_rust_fn_decl(f));
        }
    }
    out.push_str("}\n");
    out
}

/// Emite un struct Rust FFI.
fn emit_rust_struct(s: &StructIr) -> String {
    let mut out = String::new();
    if s.packed {
        out.push_str(&format!("#[repr(C, packed)]\npub struct {} {{\n", s.name));
    } else {
        out.push_str(&format!(
            "#[repr(C)]\n#[derive(Debug, Clone, Copy)]\npub struct {} {{\n",
            s.name
        ));
    }
    for field in &s.fields {
        out.push_str(&format!("    pub {}: {},\n", field.name, nx_type_to_rust(&field.ty)));
    }
    out.push_str("}\n\n");
    out
}

/// Emite un union Rust FFI como struct con tag + payload union.
fn emit_rust_union(u: &UnionIr) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "#[repr(C)]\npub struct {} {{\n    pub tag: i32,\n    pub payload: {}Payload,\n}}\n\n",
        u.name, u.name
    ));
    out.push_str(&format!("#[repr(C)]\npub union {}Payload {{\n", u.name));
    for v in &u.variants {
        out.push_str(&format!("    pub {}: {},\n", v.name, nx_type_to_rust(&v.ty)));
    }
    out.push_str("}\n\n");
    out
}

/// Emite una declaración de función FFI para una `export-fn`.
fn emit_rust_fn_decl(f: &FnIr) -> String {
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| format!("{}: {}", p.name, nx_type_to_rust(&p.ty)))
        .collect();
    let ret = nx_type_to_rust(&f.ret_type);
    format!("    pub fn {}_ffi({}) -> {};\n", f.name, params.join(", "), ret)
}

/// Convierte un `NxType` a su nombre de tipo Rust FFI.
fn nx_type_to_rust(ty: &NxType) -> String {
    match ty {
        NxType::U8 => "u8".into(),
        NxType::I8 => "i8".into(),
        NxType::U16 => "u16".into(),
        NxType::I16 => "i16".into(),
        NxType::U32 => "u32".into(),
        NxType::I32 => "i32".into(),
        NxType::U64 => "u64".into(),
        NxType::I64 => "i64".into(),
        NxType::F32 => "f32".into(),
        NxType::F64 => "f64".into(),
        NxType::Bool => "bool".into(),
        NxType::Void => "()".into(),
        NxType::Struct(name) => name.clone(),
        NxType::Union(name) => format!("{}Payload", name),
        NxType::Buf(_) => "*mut c_void".into(),
        NxType::F16 => "u16".into(),
    }
}

/// Emite bindings TypeScript koffi desde un `ModuleIr`.
///
/// Reglas:
/// - `import koffi from 'koffi';`.
/// - `koffi.struct(...)` para structs y unions.
/// - Parametros `mode == "mut"` o cuyo nombre empieza por `"out_"` se marcan
///   como `koffi.out(koffi.pointer(...))`.
pub fn emit_ts_koffi(m: &ModuleIr) -> String {
    let mut out = String::new();
    out.push_str("// TypeScript koffi bindings generadas por nex0-codegen (NEX-0 v1.3.0).\n");
    out.push_str("import koffi from 'koffi';\n\n");

    // Structs como koffi.struct
    for s in &m.structs {
        out.push_str(&emit_ts_struct(s));
    }
    // Unions como koffi.struct (tag + payload)
    for u in &m.unions {
        out.push_str(&emit_ts_union(u));
    }

    // Funciones exportadas
    for f in &m.fns {
        if f.exported {
            out.push_str(&emit_ts_fn(f));
        }
    }
    out
}

/// Emite una declaracion koffi.struct para un StructIr.
fn emit_ts_struct(s: &StructIr) -> String {
    let fields: Vec<String> = s
        .fields
        .iter()
        .map(|f| format!("    '{}': '{}'", f.name, nx_type_to_ts(&f.ty)))
        .collect();
    format!(
        "const {} = koffi.struct('{}', {{\n{}\n}});\n\n",
        s.name,
        s.name,
        fields.join(",\n")
    )
}

/// Emite una declaracion koffi.struct para un UnionIr (tag + payload).
fn emit_ts_union(u: &UnionIr) -> String {
    let mut fields: Vec<String> = vec!["    'tag': 'int32'".to_string()];
    for v in &u.variants {
        fields.push(format!("    '{}': '{}'", v.name, nx_type_to_ts(&v.ty)));
    }
    format!(
        "const {}Payload = koffi.struct('{}Payload', {{\n{}\n}});\nconst {} = koffi.struct('{}', {{\n    'tag': 'int32',\n    'payload': '{}Payload'\n}});\n\n",
        u.name,
        u.name,
        fields.join(",\n"),
        u.name,
        u.name,
        u.name
    )
}

/// Emite una declaracion de funcion koffi para una export-fn.
fn emit_ts_fn(f: &FnIr) -> String {
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let ts_ty = nx_type_to_ts(&p.ty);
            let dir = if p.mode == "mut" || p.name.starts_with("out_") {
                format!("koffi.out(koffi.pointer('{}'))", ts_ty)
            } else {
                format!("koffi.pointer('{}')", ts_ty)
            };
            format!("    '{}': {}", p.name, dir)
        })
        .collect();
    let ret = nx_type_to_ts(&f.ret_type);
    format!(
        "const {} = koffi.func('{}', [\n{}\n], '{}');\n\n",
        f.name,
        f.name,
        params.join(",\n"),
        ret
    )
}

/// Convierte un `NxType` a su nombre de tipo koffi.
fn nx_type_to_ts(ty: &NxType) -> String {
    match ty {
        NxType::U8 => "uint8".into(),
        NxType::I8 => "int8".into(),
        NxType::U16 => "uint16".into(),
        NxType::I16 => "int16".into(),
        NxType::U32 => "uint32".into(),
        NxType::I32 => "int32".into(),
        NxType::U64 => "uint64".into(),
        NxType::I64 => "int64".into(),
        NxType::F32 => "float".into(),
        NxType::F64 => "double".into(),
        NxType::Bool => "int8".into(),
        NxType::Void => "void".into(),
        NxType::Struct(name) | NxType::Union(name) => name.clone(),
        NxType::Buf(_) => "pointer".into(),
        NxType::F16 => "uint16".into(),
    }
}

/// Emite un AudioWorkletProcessor WASM sincrono desde un `ModuleIr`.
///
/// Reglas:
/// - Clase JS `extends AudioWorkletProcessor` con `process()` sincrono (sin `async`).
/// - Cacheo de vistas `Float32Array` sobre `this.memory.buffer`:
///   `if (!this.f32 || this.f32.buffer !== this.memory.buffer)`.
/// - Parametro `out_ptr` explicito cuando una `export-fn` retorna `NxType::Struct(_)`.
pub fn emit_wasm_audioworklet(m: &ModuleIr) -> String {
    let mut out = String::new();
    out.push_str("// WASM AudioWorklet generado por nex0-codegen (NEX-0 v1.3.0).\n");
    out.push_str("class NxAudioWorklet extends AudioWorkletProcessor {\n");
    out.push_str("  constructor() {\n");
    out.push_str("    super();\n");
    out.push_str("    this.memory = null;\n");
    out.push_str("    this.f32 = null;\n");
    out.push_str("  }\n\n");
    out.push_str("  process(inputs, outputs, parameters) {\n");
    out.push_str("    if (!this.memory) return true;\n");
    out.push_str("    if (!this.f32 || this.f32.buffer !== this.memory.buffer) {\n");
    out.push_str("      this.f32 = new Float32Array(this.memory.buffer);\n");
    out.push_str("    }\n");
    for f in &m.fns {
        if f.exported {
            out.push_str(&emit_wasm_fn_call(f));
        }
    }
    out.push_str("    return true;\n");
    out.push_str("  }\n");
    out.push_str("}\n");
    out.push_str("registerProcessor('nx-audio-worklet', NxAudioWorklet);\n");
    out
}

/// Emite la llamada WASM a una export-fn dentro de process().
fn emit_wasm_fn_call(f: &FnIr) -> String {
    let mut args: Vec<String> = Vec::new();
    for p in &f.params {
        let is_buf = matches!(&p.ty, NxType::Buf(_));
        if is_buf {
            args.push(format!("this.f32.subarray(0, {})", p.name));
        } else {
            args.push(p.name.clone());
        }
    }
    let needs_out_ptr = matches!(&f.ret_type, NxType::Struct(_));
    if needs_out_ptr {
        args.push("out_ptr".to_string());
    }
    format!(
        "    // export-fn {}@{}\n    this.instance.exports.{}({});\n",
        f.name, f.effect, f.name, args.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nex0_core::parser::parse_module;

    #[test]
    fn rust_ffi_packed_omits_derive_debug() {
        let src = r#"(mod m @nostd
  (struct-packed Cabecera (magic u32) (len u32))
  (struct Normal (a i32) (b i32)))"#;
        let m = parse_module(src, "m").unwrap();
        let ffi = emit_rust_ffi(&m);
        assert!(
            ffi.contains("#[repr(C, packed)]\npub struct Cabecera"),
            "debe emitir repr(C, packed) para struct-packed: {:?}",
            ffi
        );
        assert!(
            !ffi.contains("#[derive(Debug)]"),
            "struct-packed no debe contener #[derive(Debug)]: {:?}",
            ffi
        );
        assert!(
            ffi.contains("#[derive(Debug, Clone, Copy)]\npub struct Normal"),
            "struct normal debe llevar derive Debug Clone Copy: {:?}",
            ffi
        );
    }

    #[test]
    fn ts_koffi_marks_out_params_for_biblioteca() {
        let src = std::fs::read_to_string("../../kernels/biblioteca_vector_rrf.nex")
            .expect("no se pudo leer ../../kernels/biblioteca_vector_rrf.nex");
        let m = parse_module(&src, "biblioteca_vector_rrf").unwrap();
        let ts = emit_ts_koffi(&m);
        assert!(
            ts.contains("koffi.out("),
            "debe marcar params mut/out_ con koffi.out(: {:?}",
            ts
        );
        assert!(
            ts.contains("import koffi from 'koffi';"),
            "debe incluir import koffi: {:?}",
            ts
        );
    }

    #[test]
    fn wasm_audioworklet_uses_out_ptr_and_cached_views() {
        let src = std::fs::read_to_string("../../kernels/dsp_vad_pre.nex")
            .expect("no se pudo leer ../../kernels/dsp_vad_pre.nex");
        let m = parse_module(&src, "dsp_vad_pre").unwrap();
        let wasm = emit_wasm_audioworklet(&m);
        assert!(
            wasm.contains("this.f32.buffer !== this.memory.buffer"),
            "debe cachear vistas Float32Array comparando buffer: {:?}",
            wasm
        );
        // evaluar_trama_vad y transicionar_vad y crear_estado_vad_silencio retornan Struct MetricasTramaVad/EstadoVad
        assert!(
            wasm.contains("out_ptr"),
            "export-fn que retorna Struct debe usar out_ptr: {:?}",
            wasm
        );
        assert!(
            !wasm.contains("async"),
            "process() debe ser sincrono, sin async: {:?}",
            wasm
        );
        assert!(
            wasm.contains("extends AudioWorkletProcessor"),
            "debe extender AudioWorkletProcessor: {:?}",
            wasm
        );
    }
}
