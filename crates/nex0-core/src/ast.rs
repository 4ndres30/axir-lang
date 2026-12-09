//! `ast.rs` — Tipos del Árbol Sintáctico Abstracto (AST) e IR de nivel módulo para NEX-0 v1.3.0.
//! Cero dependencias externas. Solo stdlib.

/// Rango de origen exacto de un token o declaración (linea, columna, bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
    pub start: usize,
    pub end: usize,
}

/// Tipo de átomo léxico.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AtomKind {
    Int,
    Float,
    Bool,
    Str,
    Sym,
}

/// Expresión S: átomo o lista.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SExpr {
    Atom { kind: AtomKind, val: String, span: Span },
    List { items: Vec<SExpr>, span: Span },
}

impl SExpr {
    /// Devuelve el span de origen de esta expresión S (átomo o lista).
    pub fn span(&self) -> &Span {
        match self {
            SExpr::Atom { span, .. } | SExpr::List { span, .. } => span,
        }
    }
}

/// Tipo NEX-0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NxType {
    U8, I8, U16, I16, U32, I32, U64, I64,
    F16, F32, F64,
    Bool, Void,
    Buf(Box<NxType>),
    Struct(String),
    Union(String),
}

/// Diagnóstico de léxico / parseo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub error_code: String,
    pub message: String,
    pub line: usize,
    pub col: usize,
    pub fix_hint: String,
}

/// Parámetro de función.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamIr {
    pub name: String,
    pub mode: String,   // "val" | "ref" | "mut"
    pub ty: NxType,
    pub span: Span,
}

/// Campo de struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldIr {
    pub name: String,
    pub ty: NxType,
    pub span: Span,
}

/// Variante de union.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantIr {
    pub name: String,
    pub ty: NxType,
    pub span: Span,
}

/// Struct declarado.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructIr {
    pub name: String,
    pub is_soa: bool,
    pub packed: bool,
    pub fields: Vec<FieldIr>,
    pub span: Span,
}

/// Union declarada.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnionIr {
    pub name: String,
    pub variants: Vec<VariantIr>,
    pub span: Span,
}

/// Función declarada.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnIr {
    pub name: String,
    pub exported: bool,
    pub effect: String,   // "@pure" | "@par"
    pub params: Vec<ParamIr>,
    pub ret_type: NxType,
    pub body: Vec<SExpr>,
    pub intents: Vec<String>,
    pub invariants: Vec<String>,
    pub span: Span,
}

/// Módulo NEX-0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleIr {
    pub name: String,
    pub nostd: bool,
    pub uses: Vec<String>,
    pub intents: Vec<String>,
    pub invariants: Vec<String>,
    pub structs: Vec<StructIr>,
    pub unions: Vec<UnionIr>,
    pub fns: Vec<FnIr>,
    pub raw_source: String,
    /// Rango de bytes de cada declaración de nivel superior (para slicing/patching).
    pub top_level_spans: Vec<(usize, usize, usize, usize)>, // (start_byte, end_byte, start_line, end_line)
}
