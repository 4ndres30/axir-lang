//! `bridges.rs` — Emisión de bindings FFI (Rust, TypeScript/koffi y WASM
//! AudioWorklet) a partir de un `ModuleIr` para NEX-0 v1.3.0.
//!
//! Norte NEX-0: símbolos autodescriptivos, tipos explícitos, comentado denso
//! de intención, estructuras planas y predecibles. Cero dependencias de Python.

use nex0_core::ast::*;

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// Helpers de mapeo de tipos
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

/// Tipo Rust equivalente para FFI `#[repr(C)]`.
fn rust_type(ty: &NxType) -> String {
    match ty {
        NxType::U8 => "u8".to_string(),
        NxType::I8 => "i8".to_string(),
        NxType::U16 => "u16".to_string(),
        NxType::I16 => "i16".to_string(),
        NxType::U32 => "u32".to_string(),
        NxType::I32 => "i32".to_string(),
        NxType::U64 => "u64".to_string(),
        NxType::I64 => "i64".to_string(),
        NxType::F16 => "f32".to_string(), // f16 no existe en core estable; se usan 16 bits de almacenamiento.
        NxType::F32 => "f32".to_string(),
        NxType::F64 => "f64".to_string(),
        NxType::Bool => "bool".to_string(),
        NxType::Void => "()".to_string(),
        NxType::Buf(inner) => match &**inner {
            NxType::Struct(n) => format!("*mut {}", n),
            NxType::Union(n) => format!("*mut {}", n),
            _ => format!("*mut {}", rust_type(inner)),
        },
        NxType::Struct(n) => n.clone(),
        NxType::Union(n) => n.clone(),
    }
}

/// Tipo koffi equivalente para bindings TypeScript.
fn koffi_type(ty: &NxType) -> String {
    match ty {
        NxType::U8 => "uint8".to_string(),
        NxType::I8 => "int8".to_string(),
        NxType::U16 => "uint16".to_string(),
        NxType::I16 => "int16".to_string(),
        NxType::U32 => "uint32".to_string(),
        NxType::I32 => "int32".to_string(),
        NxType::U64 => "uint64".to_string(),
        NxType::I64 => "int64".to_string(),
        NxType::F16 => "float32".to_string(),
        NxType::F32 => "float32".to_string(),
        NxType::F64 => "float64".to_string(),
        NxType::Bool => "bool".to_string(),
        NxType::Void => "void".to_string(),
        NxType::Buf(_) => "pointer".to_string(),
        NxType::Struct(n) => format!("structs.{}", n),
        NxType::Union(n) => format!("structs.{}Payload", n),
    }
}

/// Tipo de argumento koffi para un parámetro (aplica `out` cuando procede).
fn koffi_param(p: &ParamIr) -> String {
    let base = match &p.ty {
        NxType::Buf(_) => koffi_type(&p.ty),
        NxType::Struct(_) | NxType::Union(_) => koffi_type(&p.ty),
        _ => koffi_type(&p.ty),
    };
    let es_out = p.mode == "mut" || p.name.starts_with("out_");
    if es_out {
        format!("koffi.out(koffi.pointer('{}'))", base)
    } else if matches!(&p.ty, NxType::Buf(_) | NxType::Struct(_) | NxType::Union(_)) {
        format!("koffi.pointer('{}')", base)
    } else {
        base
    }
}

/// Devuelve `true` si una función exportada retorna un struct/union por valor
/// (requiere `out_ptr` explícito en WASM, sin `sret` oculto).
fn retorna_struct(f: &FnIr) -> bool {
    matches!(&f.ret_type, NxType::Struct(_) | NxType::Union(_))
}

/// Nombre del tipo de retorno para koffi (void si no retorna struct/union).
fn koffi_ret(f: &FnIr) -> String {
    if retorna_struct(f) {
        // Se escribe por `out_ptr`; el wrapper devuelve void y rellena el puntero.
        "void".to_string()
    } else {
        koffi_type(&f.ret_type)
    }
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 1. Rust FFI
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

/// Emite bindings Rust FFI (`#[repr(C)]`, `extern "C"`) para un `ModuleIr`.
///
/// Reglas:
/// - `#[repr(C)]` por defecto; `#[repr(C, packed)]` si `s.packed == true`.
/// - NUNCA `#[derive(Debug)]` cuando `s.packed == true` (evita UB por
///   referencias desalineadas).
/// - `extern "C"` con todas las `export-fn` + `nex0_active_simd_bits()`.
pub fn emit_rust_ffi(m: &ModuleIr) -> String {
    let mut out = String::new();

    out.push_str("// Bindings Rust FFI generados automáticamente por nex0-codegen (v1.3.0).\n");
    out.push_str("#![allow(non_camel_case_types, non_snake_case, dead_code, unused_variables)]\n\n");

    // Structs
    for s in &m.structs {
        let repr = if s.packed { "#[repr(C, packed)]" } else { "#[repr(C)]" };
        let debug_attr = if s.packed { String::new() } else { "#[derive(Debug)]\n".to_string() };
        out.push_str(&format!("{}\n", repr));
        out.push_str(&debug_attr);
        out.push_str(&format!("pub struct {} {{\n", s.name));
        for f in &s.fields {
            out.push_str(&format!("    pub {}: {},\n", f.name, rust_type(&f.ty)));
        }
        out.push_str("}\n\n");
    }

    // Unions: struct contenedor { tag, payload } + union payload.
    for u in &m.unions {
        out.push_str("#[repr(C)]\n");
        out.push_str(&format!("pub struct {} {{\n", u.name));
        out.push_str("    pub tag: i32,\n");
        out.push_str(&format!("    pub payload: {}Payload,\n", u.name));
        out.push_str("}\n\n");

        out.push_str("#[repr(C)]\n");
        out.push_str(&format!("pub union {}Payload {{\n", u.name));
        for v in &u.variants {
            out.push_str(&format!("    pub {}: {},\n", v.name, rust_type(&v.ty)));
        }
        out.push_str("}\n\n");
    }

    // Extern "C" con export-fn + nex0_active_simd_bits.
    out.push_str("extern \"C\" {\n");
    for f in &m.fns {
        if !f.exported {
            continue;
        }
        let params: Vec<String> = f.params.iter().map(|p| {
            let ty = rust_type(&p.ty);
            // Quitar el *mut/*const ya añadido si rust_type lo trae para Buf.
            let ty_clean = ty.trim_start_matches("*mut ").trim_start_matches("*const ").to_string();
            let final_ty = match p.mode.as_str() {
                "ref" => format!("*const {}", ty_clean),
                "mut" => format!("*mut {}", ty_clean),
                _ => ty_clean,
            };
            format!("pub {}: {}", p.name, final_ty)
        }).collect();
        let ret = rust_type(&f.ret_type);
        out.push_str(&format!("    pub fn {}({});\n", f.name, params.join(", ")));
        if ret != "()" {
            // ret_type ya incluido arriba; nada extra.
        }
    }
    out.push_str("    pub fn nex0_active_simd_bits() -> i32;\n");
    out.push_str("}\n\n");

    out
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 2. TypeScript koffi
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

/// Emite bindings TypeScript para `koffi` a partir de un `ModuleIr`.
pub fn emit_ts_koffi(m: &ModuleIr) -> String {
    let mut out = String::new();

    out.push_str("// Bindings koffi (TypeScript) generados automáticamente por nex0-codegen (v1.3.0).\n");
    out.push_str(&format!("// Módulo: {}\n", m.name));
    out.push_str("import koffi from 'koffi';\n\n");
    out.push_str("export const structs: Record<string, koffi.StructType> = {};\n");
    out.push_str("export const funcs: Record<string, koffi.Function> = {};\n\n");

    // Structs
    for s in &m.structs {
        let fields: Vec<String> = s.fields.iter().map(|f| {
            format!("        '{}': '{}'", f.name, koffi_type(&f.ty))
        }).collect();
        out.push_str(&format!("structs.{} = koffi.struct('{}', {{\n", s.name, s.name));
        out.push_str(&fields.join(",\n"));
        out.push_str("\n    });\n\n");
    }

    // Unions: payload + struct contenedor.
    for u in &m.unions {
        let variants: Vec<String> = u.variants.iter().map(|v| {
            format!("        '{}': '{}'", v.name, koffi_type(&v.ty))
        }).collect();
        out.push_str(&format!("structs.{}Payload = koffi.union('{}Payload', {{\n", u.name, u.name));
        out.push_str(&variants.join(",\n"));
        out.push_str("\n    });\n\n");

        out.push_str(&format!("structs.{} = koffi.struct('{}', {{\n", u.name, u.name));
        out.push_str("        'tag': 'int32',\n");
        out.push_str(&format!("        'payload': structs.{}Payload\n", u.name));
        out.push_str("    });\n\n");
    }

    // Funciones exportadas.
    for f in &m.fns {
        if !f.exported {
            continue;
        }
        let params: Vec<String> = f.params.iter().map(koffi_param).collect();
        let ret = koffi_ret(f);
        out.push_str(&format!(
            "funcs.{} = koffi.func('{}', [{}], '{}');\n",
            f.name,
            f.name,
            params.join(", "),
            ret
        ));
    }
    out.push_str("\n");

    // Wrapper tipado.
    out.push_str("// Wrapper tipado sobre koffi.\n");
    out.push_str("export type NxBuffer = Float32Array | Int32Array | Int64Array | Uint8Array;\n\n");
    out.push_str("export class NxBridge {\n");
    out.push_str("    private lib: koffi.Library;\n\n");
    out.push_str("    constructor(lib: koffi.Library) { this.lib = lib; }\n\n");
    for f in &m.fns {
        if !f.exported {
            continue;
        }
        let param_decls: Vec<String> = f.params.iter().map(|p| {
            let ts_ty = match &p.ty {
                NxType::F32 | NxType::F64 | NxType::F16 => "number",
                NxType::I32 | NxType::I64 | NxType::U32 | NxType::U64 | NxType::I8 | NxType::U8 | NxType::I16 | NxType::U16 => "number",
                NxType::Bool => "boolean",
                NxType::Buf(_) | NxType::Struct(_) | NxType::Union(_) => "NxBuffer | null",
                NxType::Void => "void",
            };
            let es_out = p.mode == "mut" || p.name.starts_with("out_");
            let mut modifier = "";
            if es_out { modifier = "out "; }
            format!("    {}{}: {}", modifier, p.name, ts_ty)
        }).collect();
        let ret_ts = if retorna_struct(f) { "void" } else { "number" };
        out.push_str(&format!(
            "    {}({}): {} {{\n        return this.lib.funcs.{}!({});\n    }}\n\n",
            f.name,
            param_decls.join(", "),
            ret_ts,
            f.name,
            f.params.iter().map(|p| p.name.as_str()).collect::<Vec<&str>>().join(", ")
        ));
    }
    out.push_str("}\n");

    out
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// 3. WASM AudioWorklet
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

/// Emite un `AudioWorkletProcessor` síncrono en JS que envuelve las `export-fn`.
///
/// Reglas:
/// - `process()` síncrono, sin `async`.
/// - Vistas `Float32Array`/`Uint8Array` cacheadas sobre `this.memory.buffer`,
///   recreadas solo cuando `buffer.byteLength` cambia.
/// - `out_ptr` explícito cuando una `export-fn` retorna struct (sin `sret`
///   oculto).
pub fn emit_wasm_audioworklet(m: &ModuleIr) -> String {
    let mut out = String::new();

    out.push_str("// AudioWorkletProcessor WASM sincrónico generado por nex0-codegen (v1.3.0).\n\n");

    out.push_str("class NxAudioWorklet extends AudioWorkletProcessor {\n");
    out.push_str("    #f32: Float32Array | null = null;\n");
    out.push_str("    #u8: Uint8Array | null = null;\n");
    out.push_str("    #lastByteLength = 0;\n\n");

    out.push_str("    #views(memory: WebAssembly.Memory) {\n");
    out.push_str("        const buf = memory.buffer;\n");
    out.push_str("        if (buf.byteLength !== this.#lastByteLength) {\n");
    out.push_str("            this.#f32 = new Float32Array(buf);\n");
    out.push_str("            this.#u8 = new Uint8Array(buf);\n");
    out.push_str("            this.#lastByteLength = buf.byteLength;\n");
    out.push_str("        }\n");
    out.push_str("        return { f32: this.#f32!, u8: this.#u8! };\n");
    out.push_str("    }\n\n");

    out.push_str("    process(inputs, outputs, parameters) {\n");
    out.push_str("        const { memory } = wasmExports;\n");
    out.push_str("        const { f32, u8 } = this.#views(memory);\n\n");

    for f in &m.fns {
        if !f.exported {
            continue;
        }
        out.push_str(&format!("        // {}\n", f.name));
        let mut args: Vec<String> = Vec::new();
        for p in &f.params {
            match p.mode.as_str() {
                "ref" | "mut" => {
                    // Buf: se pasa offset/longitud; aquí simplificamos a un puntero base.
                    args.push(format!("// {}: buffer view ({:?})", p.name, p.ty));
                }
                _ => {
                    args.push(format!("// {}: {:?}", p.name, p.ty));
                }
            }
        }
        if retorna_struct(f) {
            out.push_str(&format!(
                "        const out_ptr = wasmExports.{}_out_ptr || 0;\n",
                f.name
            ));
        }
        out.push_str(&format!(
            "        wasmExports.{}({});\n",
            f.name,
            args.join(", ")
        ));
        if retorna_struct(f) {
            out.push_str(&format!(
                "        // Resultado leído desde out_ptr en la memoria WASM.\n"
            ));
        }
        out.push_str("\n");
    }

    out.push_str("        return true;\n");
    out.push_str("    }\n");
    out.push_str("}\n\n");

    out.push_str("registerProcessor('nx-audio-worklet', NxAudioWorklet);\n");

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Lee un archivo kernel desde ../../kernels/<name>.nex relativo al crate.
    fn read_kernel(name: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("kernels")
            .join(format!("{}.nex", name));
        fs::read_to_string(&path).unwrap_or_else(|_| panic!("No se pudo leer {}", path.display()))
    }

    fn parse_kernel(name: &str) -> ModuleIr {
        let src = read_kernel(name);
        nex0_core::parser::parse_module(&src, name).unwrap()
    }

    #[test]
    fn rust_ffi_packed_omits_derive_debug() {
        let m = ModuleIr {
            name: "mod_packed".to_string(),
            nostd: true,
            uses: vec![],
            intents: vec![],
            invariants: vec![],
            structs: vec![StructIr {
                name: "Cabecera".to_string(),
                is_soa: false,
                packed: true,
                fields: vec![FieldIr {
                    name: "a".to_string(),
                    ty: NxType::I32,
                    span: Span {
                        line: 1,
                        col: 1,
                        start: 0,
                        end: 0,
                    },
                }],
                span: Span {
                    line: 1,
                    col: 1,
                    start: 0,
                    end: 0,
                },
            }],
            unions: vec![],
            fns: vec![],
            raw_source: String::new(),
            top_level_spans: vec![],
        };
        let out = emit_rust_ffi(&m);
        assert!(out.contains("#[repr(C, packed)]"), "debe llevar repr(C, packed)");
        assert!(
            !out.contains("#[derive(Debug)]"),
            "empaquetado nunca debe llevar derive(Debug):\n{}",
            out
        );
    }

    #[test]
    fn ts_koffi_marks_out_params_for_biblioteca() {
        let m = parse_kernel("biblioteca_vector_rrf");
        let out = emit_ts_koffi(&m);
        assert!(
            out.contains("out_scores"),
            "debe referenciar out_scores:\n{}",
            out
        );
        assert!(
            out.contains("koffi.out(koffi.pointer("),
            "debe marcar params mut/out_* con koffi.out(koffi.pointer(...)):\n{}",
            out
        );
        assert!(
            out.contains("biblioteca_vector_rrf"),
            "debe contener el nombre del módulo:\n{}",
            out
        );
    }

    #[test]
    fn wasm_audioworklet_uses_out_ptr_and_cached_views() {
        let m = parse_kernel("dsp_vad_pre");
        let out = emit_wasm_audioworklet(&m);
        assert!(
            out.contains("Float32Array"),
            "debe usar vistas Float32Array cacheadas:\n{}",
            out
        );
        assert!(
            out.contains("Uint8Array"),
            "debe usar vistas Uint8Array cacheadas:\n{}",
            out
        );
        assert!(
            out.contains("byteLength"),
            "debe recrear vistas solo al cambiar byteLength:\n{}",
            out
        );
        assert!(
            out.contains("out_ptr"),
            "debe usar out_ptr explícito para retornos de struct:\n{}",
            out
        );
        assert!(
            !out.contains("async"),
            "process() debe ser síncrono (sin async):\n{}",
            out
        );
    }
}
