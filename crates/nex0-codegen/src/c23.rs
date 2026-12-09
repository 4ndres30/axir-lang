//! `c23.rs` — Emisión de código C23 para NEX-0 v1.3.0.
//! Genera C (C23) a partir de un `ModuleIr`, con modo `@nostd`/freestanding
//! (sin libm, sin OpenMP, sin `NEX0_EXPORT`) y modo con OpenMP energético
//! (`#pragma omp parallel for simd ... if((_nx_end - _nx_s) >= 16384)`).
//! Norte NEX-0: cero doble evaluación en helpers, tipos explícitos, comentarios
//! densos de intención, sin dependencias de Python.

use nex0_core::ast::*;

/// Emite un módulo C23 completo desde un `ModuleIr`.
///
/// `nostd_freestanding == true` → modo NextZero OS: CERO `__builtin_cpu_init`,
// CERO OpenMP, CERO `NEX0_EXPORT`, y `fma` baja a `((a)*(b)+(c))` bajo
// `#if !defined(__FMA__) && !defined(__ARM_FEATURE_FMA)`.
///
/// `nostd_freestanding == false` → modo host: funciones `@par` emiten OpenMP
/// energético en `par-for` / `reduce-sum` / `reduce-max`, y `#pragma omp simd`
/// en `for` secuencial.
pub fn emit_c23_module(m: &ModuleIr, nostd_freestanding: bool) -> String {
    let mut out = String::new();
    out.push_str(&emit_header(nostd_freestanding));
    for s in &m.structs {
        out.push_str(&emit_struct(s));
    }
    for u in &m.unions {
        out.push_str(&emit_union(u));
    }
    for f in &m.fns {
        out.push_str(&emit_fn(f, nostd_freestanding, nostd_freestanding));
    }
    out
}

/// Cabecera del archivo C23: includes estándar o definiciones freestanding.
fn emit_header(nostd_freestanding: bool) -> String {
    let mut s = String::new();
    if nostd_freestanding {
        s.push_str("// Modo freestanding / NextZero OS (@nostd): sin libm, sin OpenMP, sin exportacion dinamica.\n");
        s.push_str("#if !defined(__STDC_HOSTED__)\n");
        s.push_str("  #define _NEX0_FREESTANDING 1\n");
        s.push_str("#endif\n");
        s.push_str("#include <stdint.h>\n");
        s.push_str("#include <stdbool.h>\n");
        s.push_str("#include <stddef.h>\n");
        s.push('\n');
        s.push_str("/* fma sin fuga a libm: baja a ((a)*(b)+(c)) salvo que el target tenga FMA nativo. */\n");
        s.push_str("#if !defined(__FMA__) && !defined(__ARM_FEATURE_FMA)\n");
        s.push_str("  #define _nx_fma_raw(a, b, c) ((a) * (b) + (c))\n");
        s.push_str("#else\n");
        s.push_str("  #define _nx_fma_raw(a, b, c) __builtin_fma(a, b, c)\n");
        s.push_str("#endif\n");
        s.push('\n');
    } else {
        s.push_str("// Modo host: libm disponible, OpenMP activo para @par.\n");
        s.push_str("#include <stdint.h>\n");
        s.push_str("#include <stdbool.h>\n");
        s.push_str("#include <stddef.h>\n");
        s.push_str("#include <math.h>\n");
        s.push('\n');
    }
    s
}

/// Convierte un `NxType` a su nombre de tipo C23.
fn c_type(ty: &NxType) -> String {
    match ty {
        NxType::U8 => "uint8_t".into(),
        NxType::I8 => "int8_t".into(),
        NxType::U16 => "uint16_t".into(),
        NxType::I16 => "int16_t".into(),
        NxType::U32 => "uint32_t".into(),
        NxType::I32 => "int32_t".into(),
        NxType::U64 => "uint64_t".into(),
        NxType::I64 => "int64_t".into(),
        NxType::F16 => "_Float16".into(),
        NxType::F32 => "float".into(),
        NxType::F64 => "double".into(),
        NxType::Bool => "bool".into(),
        NxType::Void => "void".into(),
        NxType::Buf(inner) => match &**inner {
            NxType::Struct(name) => format!("struct {} *", name),
            NxType::Union(name) => format!("union {} *", name),
            _ => format!("{} *", c_type(inner)),
        },
        NxType::Struct(name) => format!("struct {}", name),
        NxType::Union(name) => format!("union {}", name),
    }
}

/// Emite una declaración de `struct` (o `struct-soa`).
fn emit_struct(s: &StructIr) -> String {
    let mut out = String::new();
    if s.is_soa {
        // struct-soa: columnas `* restrict`, una por campo.
        out.push_str(&format!("typedef struct {}\n{{\n", s.name));
        for f in &s.fields {
            out.push_str(&format!("    {} *restrict {};\n", c_type(&f.ty), f.name));
        }
        out.push_str(&format!("}} {};\n", s.name));
        out.push('\n');
    } else {
        out.push_str(&format!("typedef struct {}\n{{\n", s.name));
        for f in &s.fields {
            out.push_str(&format!("    {} {};\n", c_type(&f.ty), f.name));
        }
        out.push_str(&format!("}} {};\n", s.name));
        out.push('\n');
    }
    out
}

/// Emite una `union` taggeada:
/// `typedef struct { int32_t tag; union { ...variants... } v; } Name;`
/// seguido de un enum `NameTag` con las constantes `TAG_<Variante>`.
fn emit_union(u: &UnionIr) -> String {
    let mut out = String::new();
    out.push_str(&format!("typedef struct {}\n{{\n", u.name));
    out.push_str("    int32_t tag;\n");
    out.push_str("    union {\n");
    for v in &u.variants {
        out.push_str(&format!("        {} {};\n", c_type(&v.ty), v.name));
    }
    out.push_str("    } v;\n");
    out.push_str(&format!("}} {};\n", u.name));
    out.push_str("typedef enum {\n");
    for (i, v) in u.variants.iter().enumerate() {
        out.push_str(&format!("    TAG_{} = {},\n", v.name, i));
    }
    out.push_str(&format!("}} {}Tag;\n", u.name));
    out.push('\n');
    out
}

/// Emite una función completa.
fn emit_fn(f: &FnIr, _module_nostd: bool, freestanding: bool) -> String {
    let mut out = String::new();
    let export_attr = if !freestanding && f.exported { "NEX0_EXPORT " } else { "" };
    out.push_str(&format!("static inline {} {} {}(\n", export_attr, c_type(&f.ret_type), f.name));
    for (i, p) in f.params.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        out.push_str(&format!("    {} {}", c_type(&p.ty), p.name));
    }
    out.push_str(") {\n");
    for stmt in &f.body {
        out.push_str(&emit_stmt(stmt, 1, freestanding, f.effect.as_str()));
    }
    out.push_str("}\n\n");
    out
}

/// Emite una sentencia con nivel de indentación dado.
fn emit_stmt(stmt: &SExpr, indent: usize, freestanding: bool, effect: &str) -> String {
    let pad = "    ".repeat(indent);
    match stmt {
        SExpr::List { items, .. } => {
            if items.is_empty() {
                return format!("{};\n", pad);
            }
            match &items[0] {
                SExpr::Atom { kind: AtomKind::Sym, val, .. } => match val.as_str() {
                    "intent" | "invariant" => String::new(),
                    "ret" => {
                        if items.len() < 2 {
                            return format!("{}return;\n", pad);
                        }
                        let e = emit_expr(&items[1], freestanding);
                        format!("{}return {};\n", pad, e)
                    }
                    "let" => {
                        // (let name type expr)
                        if items.len() < 4 {
                            return format!("{};\n", pad);
                        }
                        let name = atom_name(&items[1]);
                        let ty = parse_nx_type_from_sexpr(&items[2]);
                        let e = emit_expr(&items[3], freestanding);
                        format!("{} {} {} = {};\n", pad, c_type(&ty), name, e)
                    }
                    "var" => {
                        // (var name type init)
                        if items.len() < 4 {
                            return format!("{};\n", pad);
                        }
                        let name = atom_name(&items[1]);
                        let ty = parse_nx_type_from_sexpr(&items[2]);
                        let e = emit_expr(&items[3], freestanding);
                        format!("{} {} {} = {};\n", pad, c_type(&ty), name, e)
                    }
                    "set" => {
                        // (set place expr)
                        if items.len() < 3 {
                            return format!("{};\n", pad);
                        }
                        let place = emit_place(&items[1]);
                        let e = emit_expr(&items[2], freestanding);
                        format!("{} {} = {};\n", pad, place, e)
                    }
                    "set-field" => {
                        // (set-field obj idx field value). `obj` es un puntero a struct-soa (buf), por tanto `->`.
                        if items.len() < 5 {
                            return format!("{};\n", pad);
                        }
                        let obj = emit_expr(&items[1], freestanding);
                        let idx = emit_expr(&items[2], freestanding);
                        let field = atom_name(&items[3]);
                        let val = emit_expr(&items[4], freestanding);
                        format!("{} {}->{}[{}] = {};\n", pad, obj, field, idx, val)
                    }
                    "when" => {
                        // (cond body...)
                        if items.len() < 3 {
                            return format!("{};\n", pad);
                        }
                        let cond = emit_expr(&items[1], freestanding);
                        let mut s = format!("{}if ({}) {{\n", pad, cond);
                        for b in &items[2..] {
                            s.push_str(&emit_stmt(b, indent + 1, freestanding, effect));
                        }
                        s.push_str(&format!("{}}}\n", pad));
                        s
                    }
                    "if" => {
                        // (if cond then else?)  → ternario o if/else
                        if items.len() < 3 {
                            return format!("{};\n", pad);
                        }
                        let cond = emit_expr(&items[1], freestanding);
                        let then_e = emit_expr(&items[2], freestanding);
                        if items.len() >= 4 {
                            let else_e = emit_expr(&items[3], freestanding);
                            format!("{} ({} ? {} : {});\n", pad, cond, then_e, else_e)
                        } else {
                            format!("{}if ({}) {};\n", pad, cond, then_e)
                        }
                    }
                    "for" => {
                        // (for var start end body...)  → bucle secuencial
                        if items.len() < 5 {
                            return format!("{};\n", pad);
                        }
                        let var = atom_name(&items[1]);
                        let start = emit_expr(&items[2], freestanding);
                        let end = emit_expr(&items[3], freestanding);
                        let mut s = String::new();
                        if effect == "par" && !freestanding {
                            s.push_str(&format!(
                                "{}#pragma omp simd\n{}for (int64_t {} = {}; {} < {}; {}++) {{\n",
                                pad, pad, var, start, var, end, var
                            ));
                        } else {
                            s.push_str(&format!(
                                "{}for (int64_t {} = {}; {} < {}; {}++) {{\n",
                                pad, var, start, var, end, var
                            ));
                        }
                        for b in &items[4..] {
                            s.push_str(&emit_stmt(b, indent + 1, freestanding, effect));
                        }
                        s.push_str(&format!("{}}}\n", pad));
                        s
                    }
                    "par-for" => {
                        // (par-for var start end body...)  → OpenMP paralelo
                        // El bloque { ... } acota _nx_s/_nx_end para evitar colisiones en bucles anidados.
                        if items.len() < 5 {
                            return format!("{};\n", pad);
                        }
                        let var = atom_name(&items[1]);
                        let start = emit_expr(&items[2], freestanding);
                        let end = emit_expr(&items[3], freestanding);
                        let mut s = String::new();
                        if !freestanding {
                            s.push_str(&format!(
                                "{}{{\n{}    int64_t _nx_s = {}; int64_t _nx_end = {};\n{}    #pragma omp parallel for simd schedule(static) if((_nx_end - _nx_s) >= 16384)\n{}    for (int64_t {} = _nx_s; {} < _nx_end; {}++) {{\n",
                                pad, pad, start, end, pad, pad, var, var, var
                            ));
                            for b in &items[4..] {
                                s.push_str(&emit_stmt(b, indent + 2, freestanding, effect));
                            }
                            s.push_str(&format!("{}    }}\n{}}}\n", pad, pad));
                        } else {
                            s.push_str(&format!(
                                "{}for (int64_t {} = {}; {} < {}; {}++) {{\n",
                                pad, var, start, var, end, var
                            ));
                            for b in &items[4..] {
                                s.push_str(&emit_stmt(b, indent + 1, freestanding, effect));
                            }
                            s.push_str(&format!("{}}}\n", pad));
                        }
                        s
                    }
                    "reduce-sum" => {
                        // (reduce-sum acc var start end expr)
                        if items.len() < 6 {
                            return format!("{};\n", pad);
                        }
                        let acc = atom_name(&items[1]);
                        let var = atom_name(&items[2]);
                        let start = emit_expr(&items[3], freestanding);
                        let end = emit_expr(&items[4], freestanding);
                        let expr = emit_expr(&items[5], freestanding);
                        let mut s = String::new();
                        if !freestanding {
                            s.push_str(&format!(
                                "{}{{\n{}    int64_t _nx_s = {}; int64_t _nx_end = {};\n{}    #pragma omp parallel for simd schedule(static) reduction(+: {}) if((_nx_end - _nx_s) >= 16384)\n{}    for (int64_t {} = _nx_s; {} < _nx_end; {}++) {{ {} += {}; }}\n{} }}\n",
                                pad, pad, start, end, pad, acc, pad, var, var, var, acc, expr, pad
                            ));
                        } else {
                            s.push_str(&format!(
                                "{}for (int64_t {} = {}; {} < {}; {}++) {{ {} += {}; }}\n",
                                pad, var, start, var, end, var, acc, expr
                            ));
                        }
                        s
                    }
                    "reduce-max" => {
                        // (reduce-max acc var start end expr)
                        if items.len() < 6 {
                            return format!("{};\n", pad);
                        }
                        let acc = atom_name(&items[1]);
                        let var = atom_name(&items[2]);
                        let start = emit_expr(&items[3], freestanding);
                        let end = emit_expr(&items[4], freestanding);
                        let expr = emit_expr(&items[5], freestanding);
                        let mut s = String::new();
                        if !freestanding {
                            s.push_str(&format!(
                                "{}{{\n{}    int64_t _nx_s = {}; int64_t _nx_end = {};\n{}    #pragma omp parallel for simd schedule(static) reduction(max: {}) if((_nx_end - _nx_s) >= 16384)\n{}    for (int64_t {} = _nx_s; {} < _nx_end; {}++) {{ if ({} > {}) {} = {}; }}\n{} }}\n",
                                pad, pad, start, end, pad, acc, pad, var, var, var, expr, acc, acc, expr, pad
                            ));
                        } else {
                            s.push_str(&format!(
                                "{}for (int64_t {} = {}; {} < {}; {}++) {{ if ({} > {}) {} = {}; }}\n",
                                pad, var, start, var, end, var, expr, acc, acc, expr
                            ));
                        }
                        s
                    }
                    "match" => {
                        // (match expr (variant bindings body...)...)
                        if items.len() < 3 {
                            return format!("{};\n", pad);
                        }
                        let scrut = emit_expr(&items[1], freestanding);
                        let mut s = format!("{}switch ({}.tag) {{\n", pad, scrut);
                        for arm in &items[2..] {
                            if let SExpr::List { items: aitems, .. } = arm {
                                if aitems.is_empty() {
                                    continue;
                                }
                                let vname = atom_name(&aitems[0]);
                                s.push_str(&format!("{}case TAG_{}: {{\n", pad, vname));
                                // bindings: símbolos consecutivos tras el nombre de variante; el resto son sentencias cuerpo.
                                let mut bind_end = 1;
                                while bind_end < aitems.len() {
                                    if let SExpr::Atom { kind: AtomKind::Sym, .. } = &aitems[bind_end] {
                                        bind_end += 1;
                                    } else {
                                        break;
                                    }
                                }
                                for item in aitems.iter().take(bind_end).skip(1) {
                                    let bname = atom_name(item);
                                    // Tipo de enlace por defecto int64_t (conversión implícita válida desde cualquier miembro de union).
                                    s.push_str(&format!(
                                        "{}    int64_t {} = {}.v.{};\n",
                                        pad, bname, scrut, vname
                                    ));
                                }
                                for item in aitems.iter().skip(bind_end) {
                                    s.push_str(&emit_stmt(item, indent + 2, freestanding, effect));
                                }
                                s.push_str(&format!("{}    break;\n{}}}\n", pad, pad));
                            }
                        }
                        s.push_str(&format!("{}}}\n", pad));
                        s
                    }
                    "call" => {
                        // (callee arg...)  → expresión de llamada
                        let e = emit_call_expr(&items[1..], freestanding);
                        format!("{} {};\n", pad, e)
                    }
                    "struct-init" => {
                        // (struct-init Name val...)  → expresión de inicialización
                        let e = emit_struct_init(&items[1..]);
                        format!("{} {};\n", pad, e)
                    }
                    "union-init" => {
                        // (union-init Name Variant val)  → expresión de inicialización
                        let e = emit_union_init(&items[1..]);
                        format!("{} {};\n", pad, e)
                    }
                    "fma" => {
                        // (fma a b c)  → expresión
                        let e = emit_fma_expr(&items[1..], freestanding);
                        format!("{} {};\n", pad, e)
                    }
                    _ => format!("{}/* desconocido: {} */;\n", pad, val),
                },
                _ => format!("{}/* lista anónima */;\n", pad),
            }
        }
        SExpr::Atom { .. } => format!("{}/* átomo suelto */;\n", pad),
    }
}

/// Emite una expresión general.
fn emit_expr(sexpr: &SExpr, freestanding: bool) -> String {
    match sexpr {
        SExpr::Atom { kind, val, .. } => match kind {
            AtomKind::Int => val.clone(),
            AtomKind::Float => {
                // Asegurar sufijo .0 para float/double.
                if val.contains('.') {
                    val.clone()
                } else {
                    format!("{}.0", val)
                }
            }
            AtomKind::Bool => if val == "true" { "true" } else { "false" }.into(),
            AtomKind::Str => format!("\"{}\"", val),
            AtomKind::Sym => val.clone(),
        },
        SExpr::List { items, .. } => {
            if items.is_empty() {
                return "0".into();
            }
            match &items[0] {
                SExpr::Atom { kind: AtomKind::Sym, val, .. } => match val.as_str() {
                    "call" => emit_call_expr(&items[1..], freestanding),
                    "fma" => emit_fma_expr(&items[1..], freestanding),
                    "struct-init" => emit_struct_init(&items[1..]),
                    "union-init" => emit_union_init(&items[1..]),
                    "+" => binop_expr(&items[1..], "+", freestanding),
                    "-" => binop_expr(&items[1..], "-", freestanding),
                    "*" => binop_expr(&items[1..], "*", freestanding),
                    "/" => binop_expr(&items[1..], "/", freestanding),
                    "%" => binop_expr(&items[1..], "%", freestanding),
                    "==" => binop_expr(&items[1..], "==", freestanding),
                    "!=" => binop_expr(&items[1..], "!=", freestanding),
                    "<" => binop_expr(&items[1..], "<", freestanding),
                    "<=" => binop_expr(&items[1..], "<=", freestanding),
                    ">" => binop_expr(&items[1..], ">", freestanding),
                    ">=" => binop_expr(&items[1..], ">=", freestanding),
                    "and" => binop_expr(&items[1..], "&&", freestanding),
                    "or" => binop_expr(&items[1..], "||", freestanding),
                    "not" => {
                        if items.len() < 2 {
                            "!0".into()
                        } else {
                            format!("!({})", emit_expr(&items[1], freestanding))
                        }
                    }
                    "if" => {
                        // (if cond then else)
                        if items.len() < 4 {
                            "0".into()
                        } else {
                            format!(
                                "({} ? {} : {})",
                                emit_expr(&items[1], freestanding),
                                emit_expr(&items[2], freestanding),
                                emit_expr(&items[3], freestanding)
                            )
                        }
                    }
                    "load" => {
                        // (load buf idx)
                        if items.len() < 3 {
                            "0".into()
                        } else {
                            format!("({}[{}])", emit_expr(&items[1], freestanding), emit_expr(&items[2], freestanding))
                        }
                    }
                    "field" => {
                        // (field obj idx name). `obj` es un puntero a struct-soa (buf), por tanto `->`.
                        if items.len() < 4 {
                            "0".into()
                        } else {
                            format!(
                                "({}->{}[{}])",
                                emit_expr(&items[1], freestanding),
                                atom_name(&items[3]),
                                emit_expr(&items[2], freestanding)
                            )
                        }
                    }
                    "i32" | "i64" | "f32" | "f64" | "u8" | "i8" | "u16" | "i16" | "u32" | "u64" => {
                        // cast (tipo valor)
                        if items.len() < 2 {
                            "0".into()
                        } else {
                            let cty = match val.as_str() {
                                "i32" => "int32_t",
                                "i64" => "int64_t",
                                "f32" => "float",
                                "f64" => "double",
                                "u8" => "uint8_t",
                                "i8" => "int8_t",
                                "u16" => "uint16_t",
                                "i16" => "int16_t",
                                "u32" => "uint32_t",
                                "u64" => "uint64_t",
                                _ => "int64_t",
                            };
                            format!("(({}) {})", cty, emit_expr(&items[1], freestanding))
                        }
                    }
                    _ => "0".into(),
                },
                _ => "0".into(),
            }
        }
    }
}

/// Emite una expresión de llamada `callee(arg...)`.
fn emit_call_expr(items: &[SExpr], _freestanding: bool) -> String {
    if items.is_empty() {
        return "0".into();
    }
    let callee = atom_name(&items[0]);
    let mut args = String::new();
    for (i, a) in items[1..].iter().enumerate() {
        if i > 0 {
            args.push_str(", ");
        }
        args.push_str(&emit_expr(a, false));
    }
    format!("{}({})", callee, args)
}

/// Emite `fma(a, b, c)` con guardia freestanding.
fn emit_fma_expr(items: &[SExpr], freestanding: bool) -> String {
    if items.len() < 3 {
        return "0".into();
    }
    let a = emit_expr(&items[0], freestanding);
    let b = emit_expr(&items[1], freestanding);
    let c = emit_expr(&items[2], freestanding);
    if freestanding {
        format!("_nx_fma_raw({}, {}, {})", a, b, c)
    } else {
        format!("fma({}, {}, {})", a, b, c)
    }
}

/// Emite binop `(op a b)`.
fn binop_expr(items: &[SExpr], op: &str, _freestanding: bool) -> String {
    if items.len() < 2 {
        return "0".into();
    }
    let mut s = String::new();
    s.push('(');
    s.push_str(&emit_expr(&items[0], false));
    s.push_str(&format!(" {} ", op));
    s.push_str(&emit_expr(&items[1], false));
    s.push(')');
    s
}

/// Emite `struct-init Name val...`.
fn emit_struct_init(items: &[SExpr]) -> String {
    if items.is_empty() {
        return "0".into();
    }
    let name = atom_name(&items[0]);
    let mut vals = String::new();
    for (i, v) in items[1..].iter().enumerate() {
        if i > 0 {
            vals.push_str(", ");
        }
        vals.push_str(&emit_expr(v, false));
    }
    format!("({}){{{}}}", name, vals)
}

/// Emite `union-init Name Variant val` como un literal compuesto válido en C23:
/// `(Name){ .tag = TAG_Variant, .v = { .Variant = <cast val> } }`.
fn emit_union_init(items: &[SExpr]) -> String {
    if items.len() < 2 {
        return "0".into();
    }
    let name = atom_name(&items[0]);
    let variant = atom_name(&items[1]);
    let val = if items.len() >= 3 {
        emit_expr(&items[2], false)
    } else {
        "0".into()
    };
    format!("({}){{ .tag = TAG_{}, .v = {{ .{} = {} }} }}", name, variant, variant, val)
}

/// Emite un `place` (lvalue) para `set`.
fn emit_place(sexpr: &SExpr) -> String {
    atom_name(sexpr)
}

/// Nombre de un átomo símbolo.
fn atom_name(sexpr: &SExpr) -> String {
    match sexpr {
        SExpr::Atom { val, .. } => val.clone(),
        SExpr::List { items, .. } => {
            let mut s = String::from("(");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    s.push(' ');
                }
                s.push_str(&atom_name(item));
            }
            s.push(')');
            s
        }
    }
}

/// Intenta interpretar un SExpr como tipo NxType (para `let`/`var`).
fn parse_nx_type_from_sexpr(sexpr: &SExpr) -> NxType {
    match sexpr {
        SExpr::Atom { kind: AtomKind::Sym, val, .. } => match val.as_str() {
            "u8" => NxType::U8,
            "i8" => NxType::I8,
            "u16" => NxType::U16,
            "i16" => NxType::I16,
            "u32" => NxType::U32,
            "i32" => NxType::I32,
            "u64" => NxType::U64,
            "i64" => NxType::I64,
            "f16" => NxType::F16,
            "f32" => NxType::F32,
            "f64" => NxType::F64,
            "bool" => NxType::Bool,
            "void" => NxType::Void,
            other => NxType::Struct(other.to_string()),
        },
        _ => NxType::I64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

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
        crate_deps_parser_parse_module(&src, name)
    }

    fn crate_deps_parser_parse_module(src: &str, name: &str) -> ModuleIr {
        // Usar el parser de nex0-core vía re-exportación no disponible; parseo ligero local.
        // Reutilizamos parse_sexprs + lógica mínima si el módulo expusiera parse_module.
        // Como nex0-core::parser es pub, lo usamos directamente.
        nex0_core::parser::parse_module(src, name).unwrap()
    }

    #[test]
    fn emit_c23_nostd_five_kernels_no_builtins_no_omp_no_fma() {
        for name in [
            "tributario_sii_clp",
            "clinica_metricas_live",
            "dsp_vad_pre",
            "utf8_guardias_clinicas",
            "biblioteca_vector_rrf",
        ] {
            let m = parse_kernel(name);
            let c = emit_c23_module(&m, true);
            assert!(!c.contains("__builtin_cpu_init"), "{name} contiene __builtin_cpu_init");
            assert!(!c.contains("#pragma omp"), "{name} contiene #pragma omp");
            assert!(!c.contains("NEX0_EXPORT"), "{name} contiene NEX0_EXPORT");
            // fma sólo bajo guardia: toda ocurrencia de "fma(" debe ser parte de
            // "__builtin_fma(" (macro interna del header freestanding). Cero llamadas
            // desprotegidas a fma(.
            let fma_occ = c.match_indices("fma(").count();
            let builtin_fma_occ = c.match_indices("__builtin_fma(").count();
            assert_eq!(
                fma_occ,
                builtin_fma_occ,
                "{name} contiene llamadas sin guardia a fma( (fma(={}, __builtin_fma(={}))",
                fma_occ,
                builtin_fma_occ
            );
        }
    }

    #[test]
    fn emit_c23_host_par_16384() {
        for name in ["tributario_sii_clp", "biblioteca_vector_rrf"] {
            let m = parse_kernel(name);
            let c = emit_c23_module(&m, false);
            assert!(
                c.contains("if((_nx_end - _nx_s) >= 16384)") || c.contains("if((_nx_end - _nx_s)>=16384)"),
                "{name} no contiene el umbral OpenMP 16384"
            );
        }
    }

    #[test]
    fn emit_c23_dsp_vad_compiles_with_gcc() {
        // Bonus: compilar dsp_vad_pre.nex (freestanding) con gcc -std=c23 si gcc está disponible.
        let gcc_ok = std::process::Command::new("gcc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !gcc_ok {
            return; // gcc no disponible: saltar bonus
        }
        let m = parse_kernel("dsp_vad_pre");
        let c = emit_c23_module(&m, true);
        let tmp = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".cache/tmp");
        fs::create_dir_all(&tmp).ok();
        let c_path = tmp.join("test_vad.c");
        let o_path = tmp.join("test_vad.o");
        fs::write(&c_path, &c).unwrap();
        let status = std::process::Command::new("gcc")
            .args([
                "-std=c23",
                "-ffreestanding",
                "-fno-tree-loop-distribute-patterns",
                "-Wall",
                "-c",
            ])
            .arg(&c_path)
            .arg("-o")
            .arg(&o_path)
            .status()
            .unwrap();
        assert!(status.success(), "gcc falló compilando dsp_vad_pre.c (freestanding C23)");
    }

    #[test]
    fn compile_c23_nostd_gcc_freestanding_zero_undef() {
        // Emite C23 freestanding (@nostd) para dos kernels y, si gcc está disponible,
        // verifica que compilen con -std=c23 -ffreestanding -O2 -Wall -Wextra -c y que
        // `nm -u` no reporte símbolos fma / sqrt / __builtin_cpu_init (cero libm/CPU).
        let names = ["tributario_sii_clp", "clinica_metricas_live"];
        let tmp = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".cache/tmp");
        fs::create_dir_all(&tmp).ok();
        let gcc_ok = std::process::Command::new("gcc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !gcc_ok {
            return; // gcc no disponible: saltar verificación de compilación
        }
        for name in names {
            let m = parse_kernel(name);
            let c = emit_c23_module(&m, true);
            let c_path = tmp.join(format!("{}.c", name));
            let o_path = tmp.join(format!("{}.o", name));
            fs::write(&c_path, &c)
                .unwrap_or_else(|e| panic!("no se pudo escribir {c_path:?}: {e}"));
            let status = std::process::Command::new("gcc")
                .args([
                    "-std=c23", "-ffreestanding", "-O2", "-Wall", "-Wextra", "-c",
                ])
                .arg(&c_path)
                .arg("-o")
                .arg(&o_path)
                .status()
                .unwrap_or_else(|e| panic!("no se pudo ejecutar gcc para {name}: {e}"));
            assert!(
                status.success(),
                "gcc -std=c23 -ffreestanding -O2 -Wall -Wextra -c falló para {name}"
            );
            let nm_output = std::process::Command::new("nm")
                .args(["-u"])
                .arg(&o_path)
                .output()
                .unwrap_or_else(|e| panic!("no se pudo ejecutar nm para {name}: {e}"));
            let nm_text = String::from_utf8_lossy(&nm_output.stdout);
            for sym in ["fma", "sqrt", "__builtin_cpu_init"] {
                assert!(
                    !nm_text.contains(sym),
                    "{name}: nm -u reporta símbolo prohibido '{sym}' (freestanding debe tener cero símbolos de libm/CPU)"
                );
            }
        }
    }
}
