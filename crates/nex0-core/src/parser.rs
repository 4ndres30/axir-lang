//! `parser.rs` — Parser NEX-0 v1.3.0 sobre tokens del lexer.
//! Cero dependencias externas. Solo stdlib.
//! Convierte una secuencia de tokens en S-expresiones y luego en ModuleIr.

use crate::ast::{
    Diagnostic, FieldIr, FnIr, ModuleIr, NxType, ParamIr, Span, SExpr, StructIr, UnionIr,
    VariantIr,
};
use crate::lexer::{lex, LexResult, Token, TokenKind};

/// Resultado del parseo de S-expresiones.
#[derive(Debug, Clone)]
pub struct SExprResult {
    pub exprs: Vec<SExpr>,
    pub source: String,
}

/// Cursor sobre tokens con spans.
struct Tokens {
    items: Vec<Token>,
    pos: usize,
}

impl Tokens {
    fn new(tokens: Vec<Token>) -> Self {
        Self { items: tokens, pos: 0 }
    }

    fn peek(&self) -> Option<&Token> {
        self.items.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        let tok = self.items.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }
}

/// Convierte un diagnostico auxiliar.
/// `message` acepta cualquier cosa convertible a `String`; `span` acepta
/// `Span` o `&Span` gracias a `Borrow<Span>`. Esto evita los errores E0308
/// de tipos no coincidentes en las llamadas a `diag`.
fn diag(code: &str, message: impl Into<String>, span: impl std::borrow::Borrow<Span>) -> Diagnostic {
    let span = span.borrow();
    Diagnostic {
        error_code: code.to_string(),
        message: message.into(),
        line: span.line,
        col: span.col,
        fix_hint: "Revise la sintaxis NEX-0 en esa posicion".to_string(),
    }
}

/// Convierte un span de token a span de SExpr (end ajustado).
fn span_of(tok: &Token) -> Span {
    tok.span.clone()
}

/// Parsea una lista completa de tokens en S-expresiones de nivel superior.
/// Devuelve las expresiones y el source ya sin BOM (para offsets consistentes).
pub fn parse_sexprs(src: &str) -> Result<(Vec<SExpr>, String), Diagnostic> {
    let LexResult { tokens, source } = lex(src)?;
    let mut toks = Tokens::new(tokens);
    let mut exprs = Vec::new();
    while toks.peek().is_some() {
        exprs.push(parse_sexpr(&mut toks)?);
    }
    Ok((exprs, source))
}

/// Parsea un S-expresion: `Atom` o `List`.
fn parse_sexpr(toks: &mut Tokens) -> Result<SExpr, Diagnostic> {
    let tok = toks.next().ok_or_else(|| diag("E_UNEXPECTED_EOF", "EOF inesperado".to_string(), &Span { line: 1, col: 1, start: 0, end: 0 }))?;
    match tok.kind {
        TokenKind::LParen => {
            let start = tok.span.start;
            let mut items = Vec::new();
            loop {
                match toks.peek() {
                    None => {
                        return Err(diag("E_UNTERMINATED_LIST", "Lista no cerrada con ')'".to_string(), &tok.span));
                    }
                    Some(t) if matches!(t.kind, TokenKind::RParen) => {
                        let end_span = toks.next().unwrap().span;
                        return Ok(SExpr::List {
                            items,
                            span: Span { line: tok.span.line, col: tok.span.col, start, end: end_span.end },
                        });
                    }
                    Some(_) => items.push(parse_sexpr(toks)?),
                }
            }
        }
        TokenKind::RParen => Err(diag("E_UNEXPECTED_RPAREN", "Parentesis de cierre inesperado ')'".to_string(), &tok.span)),
        TokenKind::Int(v) => Ok(SExpr::Atom { kind: crate::ast::AtomKind::Int, val: v.to_string(), span: span_of(&tok) }),
        TokenKind::Float(v) => Ok(SExpr::Atom { kind: crate::ast::AtomKind::Float, val: v.to_string(), span: span_of(&tok) }),
        TokenKind::Bool(b) => Ok(SExpr::Atom { kind: crate::ast::AtomKind::Bool, val: b.to_string(), span: span_of(&tok) }),
        TokenKind::String(ref s) => Ok(SExpr::Atom { kind: crate::ast::AtomKind::Str, val: s.clone(), span: span_of(&tok) }),
        TokenKind::Sym(ref s) => Ok(SExpr::Atom { kind: crate::ast::AtomKind::Sym, val: s.clone(), span: span_of(&tok) }),
    }
}

/// Extrae el valor string de un átomo S-expresion.
/// Si recibe un string literal usa su `val`; si recibe un SExpr (lista) lo
/// serializa a string compacto sin hacer panic.
fn atom_string(atom: &SExpr) -> Result<String, Diagnostic> {
    match atom {
        SExpr::Atom { kind: crate::ast::AtomKind::Str, val, .. } => Ok(val.clone()),
        SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => Ok(val.clone()),
        SExpr::List { .. } => Ok(sexpr_to_compact_string(atom)),
        other => Err(diag("E_EXPECT_STRING_OR_SYM", format!("Se esperaba string o simbolo, se encontro {:?}", other), other.span())),
    }
}

/// Serializa un SExpr a su representacion compacta en una linea: `()` o `(a b)`.
fn sexpr_to_compact_string(sexpr: &SExpr) -> String {
    match sexpr {
        SExpr::Atom { val, .. } => val.clone(),
        SExpr::List { items, .. } => {
            let mut s = String::from("(");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    s.push(' ');
                }
                s.push_str(&sexpr_to_compact_string(item));
            }
            s.push(')');
            s
        }
    }
}

/// Serializa un S-expresion a su representacion string (para invariants que aceptan string o S-expr).
fn sexpr_to_string(sexpr: &SExpr) -> Result<String, Diagnostic> {
    match sexpr {
        SExpr::Atom { val, .. } => Ok(val.clone()),
        SExpr::List { items, .. } => {
            let mut out = String::from("(");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                out.push_str(&sexpr_to_string(item)?);
            }
            out.push(')');
            Ok(out)
        }
    }
}

/// Parsea un modulo completo: (mod name @nostd ...)
pub fn parse_module(src: &str, default_name: &str) -> Result<ModuleIr, Diagnostic> {
    let (exprs, source) = parse_sexprs(src)?;
    if exprs.is_empty() {
        return Err(diag("E_EMPTY_SOURCE", "Source vacio, se esperaba un (mod ...)".to_string(), &Span { line: 1, col: 1, start: 0, end: 0 }));
    }
    let first = &exprs[0];
    let (_mod_span, name, nostd, body) = match first {
        SExpr::List { items, span } => {
            if items.is_empty() {
                return Err(diag("E_EMPTY_MOD", "Lista (mod) vacia".to_string(), &span.clone()));
            }
            match &items[0] {
                SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } if val == "mod" => {}
                _ => return Err(diag("E_EXPECT_MOD", "Se esperaba '(mod ...)' como primera declaracion".to_string(), items[0].span())),
            }
            if items.len() < 2 {
                return Err(diag("E_EXPECT_MOD_NAME", "Falta nombre de modulo en (mod ...)".to_string(), &span.clone()));
            }
            let name = match &items[1] {
                SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.clone(),
                _ => default_name.to_string(),
            };
            let mut nostd = false;
            let mut body_start = 2;
            while body_start < items.len() {
                match &items[body_start] {
                    SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } if val == "@nostd" => {
                        nostd = true;
                        body_start += 1;
                    }
                    _ => break,
                }
            }
            let body: Vec<&SExpr> = items[body_start..].iter().collect();
            (span.clone(), name, nostd, body)
        }
        _ => return Err(diag("E_EXPECT_MOD", "Se esperaba '(mod ...)' como primera declaracion".to_string(), first.span())),
    };

    let mut uses: Vec<String> = Vec::new();
    let mut intents: Vec<String> = Vec::new();
    let mut invariants: Vec<String> = Vec::new();
    let mut structs: Vec<StructIr> = Vec::new();
    let mut unions: Vec<UnionIr> = Vec::new();
    let mut fns: Vec<FnIr> = Vec::new();
    let mut top_level_spans: Vec<(usize, usize, usize, usize)> = Vec::new();

    for decl in body {
        match decl {
            SExpr::List { items, span } => {
                if items.is_empty() { continue; }
                match &items[0] {
                    SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => {
                        let kw = val.as_str();
                        let span_clone = span.clone();
                        match kw {
                            "use" => {
                                if items.len() < 2 {
                                    return Err(diag("E_EXPECT_USE_TARGET", "Falta objetivo en (use ...)".to_string(), &span_clone));
                                }
                                uses.push(atom_string(&items[1])?);
                            }
                            "intent" => {
                                if items.len() < 2 {
                                    return Err(diag("E_EXPECT_INTENT", "Falta valor en (intent ...)".to_string(), &span_clone));
                                }
                                intents.push(atom_string(&items[1])?);
                            }
                            "invariant" => {
                                if items.len() < 2 {
                                    return Err(diag("E_EXPECT_INVARIANT", "Falta valor en (invariant ...)".to_string(), &span_clone));
                                }
                                invariants.push(sexpr_to_string(&items[1])?);
                            }
                            "struct" | "struct-soa" | "struct-packed" => {
                                let s = parse_struct(items, kw == "struct-soa" || kw == "struct-packed", kw == "struct-packed", span_clone)?;
                                structs.push(s);
                            }
                            "union" => {
                                let u = parse_union(items, span_clone)?;
                                unions.push(u);
                            }
                            "fn" | "export-fn" => {
                                let f = parse_fn(items, kw == "export-fn", span_clone)?;
                                fns.push(f);
                            }
                            _ => return Err(diag("E_UNKNOWN_DECL", format!("Declaracion de modulo desconocida '{}'", kw), &span_clone)),
                        }
                    }
                    _ => return Err(diag("E_EXPECT_DECL_KEYWORD", "Se esperaba una palabra clave de declaracion".to_string(), items[0].span())),
                }
                top_level_spans.push((span.start, span.end, span.line, span.col));
            }
            SExpr::Atom { .. } => {
                return Err(diag("E_EXPECT_LIST_DECL", "Se esperaba una lista de declaracion en el cuerpo del modulo".to_string(), decl.span()));
            }
        }
    }

    Ok(ModuleIr {
        name,
        nostd,
        uses,
        intents,
        invariants,
        structs,
        unions,
        fns,
        raw_source: source,
        top_level_spans,
    })
}

/// Parsea (struct name [@soa] [@packed] (field ...) ...) o (struct-soa name ...)
fn parse_struct(items: &[SExpr], is_soa: bool, packed: bool, span: Span) -> Result<StructIr, Diagnostic> {
    if items.len() < 2 {
        return Err(diag("E_EXPECT_STRUCT_NAME", "Falta nombre en (struct ...)".to_string(), &span));
    }
    let name = match &items[1] {
        SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.clone(),
        _ => return Err(diag("E_EXPECT_STRUCT_NAME", "El nombre de struct debe ser un simbolo".to_string(), items[1].span())),
    };
    let mut fields: Vec<FieldIr> = Vec::new();
    let mut i = 2;
    while i < items.len() {
        match &items[i] {
            SExpr::List { items: fitems, span: fspan } => {
                if fitems.is_empty() {
                    return Err(diag("E_EMPTY_FIELD", "Campo vacio en struct".to_string(), &fspan.clone()));
                }
                let fname = match &fitems[0] {
                    SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.clone(),
                    _ => return Err(diag("E_EXPECT_FIELD_NAME", "Nombre de campo debe ser simbolo".to_string(), fitems[0].span())),
                };
                if fitems.len() < 2 {
                    return Err(diag("E_EXPECT_FIELD_TYPE", format!("Falta tipo del campo '{}'", fname), &fspan.clone()));
                }
                let ty = parse_nx_type(&fitems[1])?;
                fields.push(FieldIr { name: fname, ty, span: fspan.clone() });
                i += 1;
            }
            SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } if val == "@soa" => {
                i += 1;
            }
            SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } if val == "@packed" => {
                i += 1;
            }
            other => return Err(diag("E_UNEXPECTED_STRUCT_ITEM", format!("Item inesperado en struct: {:?}", other), other.span())),
        }
    }
    Ok(StructIr { name, is_soa, packed, fields, span })
}

/// Parsea (union name (variant ty) ...)
fn parse_union(items: &[SExpr], span: Span) -> Result<UnionIr, Diagnostic> {
    if items.len() < 2 {
        return Err(diag("E_EXPECT_UNION_NAME", "Falta nombre en (union ...)".to_string(), &span));
    }
    let name = match &items[1] {
        SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.clone(),
        _ => return Err(diag("E_EXPECT_UNION_NAME", "El nombre de union debe ser un simbolo".to_string(), items[1].span())),
    };
    let mut variants: Vec<VariantIr> = Vec::new();
    for item in &items[2..] {
        match item {
            SExpr::List { items: vitems, span: vspan } => {
                if vitems.is_empty() {
                    return Err(diag("E_EMPTY_VARIANT", "Variante vacia en union".to_string(), &vspan.clone()));
                }
                let vname = match &vitems[0] {
                    SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.clone(),
                    _ => return Err(diag("E_EXPECT_VARIANT_NAME", "Nombre de variante debe ser simbolo".to_string(), vitems[0].span())),
                };
                if vitems.len() < 2 {
                    return Err(diag("E_EXPECT_VARIANT_TYPE", format!("Falta tipo de la variante '{}'", vname), &vspan.clone()));
                }
                let ty = parse_nx_type(&vitems[1])?;
                variants.push(VariantIr { name: vname, ty, span: vspan.clone() });
            }
            other => return Err(diag("E_EXPECT_VARIANT_LIST", "Se esperaba una lista (nombre tipo) para cada variante".to_string(), other.span())),
        }
    }
    Ok(UnionIr { name, variants, span })
}

/// Parsea (fn|export-fn name @effect ((p mode ty)...) ret_type body...)
fn parse_fn(items: &[SExpr], exported: bool, span: Span) -> Result<FnIr, Diagnostic> {
    if items.len() < 2 {
        return Err(diag("E_EXPECT_FN_NAME", "Falta nombre en (fn ...)".to_string(), &span));
    }
    let name = match &items[1] {
        SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.clone(),
        _ => return Err(diag("E_EXPECT_FN_NAME", "El nombre de fn debe ser un simbolo".to_string(), items[1].span())),
    };
    let mut i = 2;
    let mut effect = String::new();
    // Efecto opcional @pure / @par
    if i < items.len() {
        match &items[i] {
            SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } if val.starts_with('@') => {
                effect = val.trim_start_matches('@').to_string();
                i += 1;
            }
            _ => {}
        }
    }
    // Parametros: lista de (name mode ty)
    let mut params: Vec<ParamIr> = Vec::new();
    if i < items.len() {
        match &items[i] {
            SExpr::List { items: plist, .. } => {
                for p in plist {
                    match p {
                        SExpr::List { items: pitems, span: pspan } => {
                            if pitems.len() < 3 {
                                return Err(diag("E_EXPECT_FN_PARAM", "Parametro debe ser (nombre modo tipo)".to_string(), &pspan.clone()));
                            }
                            let pname = match &pitems[0] {
                                SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.clone(),
                                _ => return Err(diag("E_EXPECT_PARAM_NAME", "Nombre de parametro debe ser simbolo".to_string(), pitems[0].span())),
                            };
                            let pmode = match &pitems[1] {
                                SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.clone(),
                                _ => return Err(diag("E_EXPECT_PARAM_MODE", "Modo de parametro (val|ref|mut) debe ser simbolo".to_string(), pitems[1].span())),
                            };
                            let pty = parse_nx_type(&pitems[2])?;
                            params.push(ParamIr { name: pname, mode: pmode, ty: pty, span: pspan.clone() });
                        }
                        other => return Err(diag("E_EXPECT_PARAM_LIST", "Se esperaba (nombre modo tipo) para cada parametro".to_string(), other.span())),
                    }
                }
                i += 1;
            }
            _ => return Err(diag("E_EXPECT_PARAM_LIST", "Se esperaba lista de parametros".to_string(), items[i].span())),
        }
    }
    // Tipo de retorno
    if i >= items.len() {
        return Err(diag("E_EXPECT_RET_TYPE", "Falta tipo de retorno en (fn ...)".to_string(), &span));
    }
    let ret_type = parse_nx_type(&items[i])?;
    i += 1;
    // Cuerpo: resto son S-expresiones
    let body: Vec<SExpr> = items[i..].iter().cloned().collect();

    Ok(FnIr { name, exported, effect, params, ret_type, body, intents: Vec::new(), invariants: Vec::new(), span })
}

/// Parsea un tipo NEX-0: simbolo simple o (buf TipoInterno).
fn parse_nx_type(sexpr: &SExpr) -> Result<NxType, Diagnostic> {
    match sexpr {
        SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, span: _ } => {
            let ty = match val.as_str() {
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
            };
            Ok(ty)
        }
        SExpr::List { items, span } => {
            if items.is_empty() {
                return Err(diag("E_EMPTY_TYPE", "Tipo vacio".to_string(), &span.clone()));
            }
            match &items[0] {
                SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } if val == "buf" => {
                    if items.len() < 2 {
                        return Err(diag("E_EXPECT_BUF_INNER", "Falta tipo interno en (buf ...)".to_string(), &span.clone()));
                    }
                    let inner = parse_nx_type(&items[1])?;
                    Ok(NxType::Buf(Box::new(inner)))
                }
                _ => Err(diag("E_EXPECT_TYPE", "Se esperaba un tipo".to_string(), &span.clone())),
            }
        }
        other => Err(diag("E_EXPECT_TYPE", format!("Tipo invalido: {:?}", other), other.span())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_simple_mod() {
        let r = parse_module("(mod foo @nostd (use bar))", "default");
        assert!(r.is_ok(), "{:?}", r.err());
        let m = r.unwrap();
        assert_eq!(m.name, "foo");
        assert!(m.nostd);
        assert_eq!(m.uses, vec!["bar"]);
    }

    #[test]
    fn parse_struct_and_union() {
        let src = r#"(mod m @nostd
  (struct Punto (x f64) (y f64))
  (union Estado (Activo i64) (Inactivo i64)))"#;
        let r = parse_module(src, "m");
        assert!(r.is_ok(), "{:?}", r.err());
        let m = r.unwrap();
        assert_eq!(m.structs.len(), 1);
        assert_eq!(m.structs[0].name, "Punto");
        assert_eq!(m.structs[0].fields.len(), 2);
        assert_eq!(m.unions.len(), 1);
        assert_eq!(m.unions[0].variants.len(), 2);
    }

    #[test]
    fn parse_struct_soa() {
        let src = "(mod m @nostd (struct-soa Lote (a i64) (b i64)))";
        let m = parse_module(src, "m").unwrap();
        assert_eq!(m.structs[0].is_soa, true);
    }

    #[test]
    fn parse_fn() {
        let src = r#"(mod m @nostd
  (export-fn sum @pure ((a val i64) (b val i64)) i64
    (ret (+ a b))))"#;
        let m = parse_module(src, "m").unwrap();
        assert_eq!(m.fns.len(), 1);
        let f = &m.fns[0];
        assert!(f.exported);
        assert_eq!(f.effect, "pure");
        assert_eq!(f.params.len(), 2);
        assert_eq!(f.params[0].mode, "val");
        assert_eq!(f.body.len(), 1);
    }

    #[test]
    fn parse_buf_type() {
        let src = "(mod m @nostd (export-fn f @pure ((x ref (buf f32))) void (ret)))";
        let m = parse_module(src, "m").unwrap();
        match &m.fns[0].params[0].ty {
            NxType::Buf(inner) => match &**inner { NxType::F32 => {} _ => panic!("esperaba f32") },
            _ => panic!("esperaba buf"),
        }
    }

    #[test]
    fn parse_intent_and_invariant() {
        let src = r#"(mod m @nostd
  (intent "hacer algo")
  (invariant "x > 0")
  (invariant (and (> x 0) (< x 100))))"#;
        let m = parse_module(src, "m").unwrap();
        assert_eq!(m.intents, vec!["hacer algo"]);
        assert_eq!(m.invariants.len(), 2);
    }

    #[test]
    fn parse_sexprs_basic() {
        let r = parse_sexprs("(mod foo) (use bar)");
        assert!(r.is_ok());
        assert_eq!(r.unwrap().0.len(), 2);
    }
}
