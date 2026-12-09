//! `lexer.rs` — Lexer limpio sobre `&str` para NEX-0 v1.3.0.
//! Maneja UTF-8 BOM, comentarios `;`, parentesis, strings con escapes,
//! numeros enteros y floats, booleanos y simbolos. Cero dependencias.

use crate::ast::{Diagnostic, Span};

/// Token producido por el lexer.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    LParen,
    RParen,
    String(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Sym(String),
}

/// Token con span de origen.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Resultado del lexer: tokens y el source con BOM removido (para offsets consistentes).
#[derive(Debug, Clone)]
pub struct LexResult {
    pub tokens: Vec<Token>,
    pub source: String, // source sin BOM
}

/// Lexer sobre `&str`.
pub struct Lexer<'a> {
    src: &'a str,
    chars: Vec<char>,   // indices por byte para manejo UTF-8 seguro
    byte_starts: Vec<usize>, // byte offset de cada char
    n: usize,
    i: usize,           // indice en chars
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        // Remover BOM UTF-8 si esta presente
        let src = src.strip_prefix('\u{FEFF}').unwrap_or(src);
        let chars: Vec<char> = src.chars().collect();
        let mut byte_starts = Vec::with_capacity(chars.len());
        let mut byte = 0;
        for ch in &chars {
            byte_starts.push(byte);
            byte += ch.len_utf8();
        }
        let n = chars.len();
        Self {
            src,
            chars,
            byte_starts,
            n,
            i: 0,
            line: 1,
            col: 1,
        }
    }

    /// Lexea todo el source y devuelve tokens.
    pub fn lex_all(mut self) -> Result<LexResult, Diagnostic> {
        let mut tokens = Vec::new();
        while self.i < self.n {
            self.skip_ws_and_comments()?;
            if self.i >= self.n {
                break;
            }
            let tok = self.next_token()?;
            tokens.push(tok);
        }
        Ok(LexResult {
            tokens,
            source: self.src.to_string(),
        })
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), Diagnostic> {
        loop {
            while self.i < self.n {
                let ch = self.chars[self.i];
                match ch {
                    ' ' | '\t' | '\r' => {
                        self.advance();
                    }
                    '\n' => {
                        self.line += 1;
                        self.col = 1;
                        self.advance();
                    }
                    ';' => {
                        // Comentario hasta fin de linea
                        while self.i < self.n && self.chars[self.i] != '\n' {
                            self.advance();
                        }
                    }
                    _ => break,
                }
            }
            if self.i >= self.n {
                break;
            }
            let ch = self.chars[self.i];
            if ch == ';' {
                while self.i < self.n && self.chars[self.i] != '\n' {
                    self.advance();
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    fn advance(&mut self) {
        let ch = self.chars[self.i];
        self.byte_starts[self.i]; // no-op, kept for clarity
        self.i += 1;
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
    }

    fn cur_span_start(&self) -> (usize, usize, usize) {
        (self.line, self.col, self.byte_starts[self.i])
    }

    fn next_token(&mut self) -> Result<Token, Diagnostic> {
        let (line, col, start) = self.cur_span_start();
        let ch = self.chars[self.i];

        // Parentesis
        if ch == '(' {
            self.advance();
            return Ok(Token { kind: TokenKind::LParen, span: Span { line, col, start, end: start + 1 } });
        }
        if ch == ')' {
            self.advance();
            return Ok(Token { kind: TokenKind::RParen, span: Span { line, col, start, end: start + 1 } });
        }

        // String literal
        if ch == '"' {
            return self.scan_string(line, col, start);
        }

        // Numero o simbolo
        self.scan_atom(line, col, start)
    }

    fn scan_string(&mut self, line: usize, col: usize, start: usize) -> Result<Token, Diagnostic> {
        // consumir '"' de apertura
        self.advance();
        let mut buf = String::new();
        let mut str_line = line;
        let mut str_col = col;
        while self.i < self.n {
            let ch = self.chars[self.i];
            if ch == '"' {
                let end = self.byte_starts[self.i] + 1;
                self.advance();
                return Ok(Token {
                    kind: TokenKind::String(buf),
                    span: Span { line, col, start, end },
                });
            }
            if ch == '\\' && self.i + 1 < self.n {
                let nxt = self.chars[self.i + 1];
                let esc = match nxt {
                    'n' => '\n',
                    't' => '\t',
                    '"' => '"',
                    '\\' => '\\',
                    _ => nxt,
                };
                if esc == '\n' {
                    str_line += 1;
                    str_col = 1;
                } else {
                    str_col += 1;
                }
                buf.push(esc);
                self.i += 2;
                // actualizar col/line aproximadas para el resto
                self.line = str_line;
                self.col = str_col;
                continue;
            }
            if ch == '\n' {
                str_line += 1;
                str_col = 1;
            } else {
                str_col += 1;
            }
            buf.push(ch);
            self.line = str_line;
            self.col = str_col;
            self.i += 1;
        }
        Err(Diagnostic {
            error_code: "E_UNTERMINATED_STRING".to_string(),
            message: "String literal no cerrado".to_string(),
            line,
            col,
            fix_hint: "Cierra el string con comillas dobles \"".to_string(),
        })
    }

    fn scan_atom(&mut self, line: usize, col: usize, start: usize) -> Result<Token, Diagnostic> {
        let mut end_byte = start;
        let mut raw = String::new();
        while self.i < self.n {
            let ch = self.chars[self.i];
            if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '(' || ch == ')' || ch == ';' || ch == '"' {
                break;
            }
            raw.push(ch);
            end_byte = self.byte_starts[self.i] + ch.len_utf8();
            self.advance();
        }

        // Int: -?[0-9]+  o  +?[0-9]+
        if is_int_literal(&raw) {
            match raw.parse::<i64>() {
                Ok(v) => {
                    return Ok(Token {
                        kind: TokenKind::Int(v),
                        span: Span { line, col, start, end: end_byte },
                    });
                }
                Err(_) => {
                    return Err(Diagnostic {
                        error_code: "E_INT_OVERFLOW".to_string(),
                        message: format!("Entero '{raw}' desborda i64"),
                        line, col,
                        fix_hint: "Usa un valor dentro del rango i64".to_string(),
                    });
                }
            }
        }

        // Float: empieza por digito o por . / - / + seguido de digito o punto; contiene '.' o 'e'
        if is_float_candidate(&raw) {
            if let Ok(v) = raw.parse::<f64>() {
                return Ok(Token {
                    kind: TokenKind::Float(v),
                    span: Span { line, col, start, end: end_byte },
                });
            }
        }

        // Booleanos
        if raw == "true" {
            return Ok(Token {
                kind: TokenKind::Bool(true),
                span: Span { line, col, start, end: end_byte },
            });
        }
        if raw == "false" {
            return Ok(Token {
                kind: TokenKind::Bool(false),
                span: Span { line, col, start, end: end_byte },
            });
        }

        // Simbolo por defecto
        Ok(Token {
            kind: TokenKind::Sym(raw),
            span: Span { line, col, start, end: end_byte },
        })
    }
}

/// `true` si raw es un literal entero valido: -?[0-9]+ o +?[0-9]+
fn is_int_literal(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    let bytes = raw.as_bytes();
    let start = if bytes[0] == b'-' || bytes[0] == b'+' { 1 } else { 0 };
    if start == 1 && bytes.len() == 1 {
        return false; // solo "-" o "+"
    }
    bytes[start..].iter().all(|b| b.is_ascii_digit())
}

/// `true` si raw es candidato a float (evita falsos positivos en simbolos con 'e').
fn is_float_candidate(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    let bytes = raw.as_bytes();
    let first = bytes[0];
    // Debe empezar por digito, o por . / - / + seguido de digito o punto
    let valid_start = first.is_ascii_digit()
        || (first == b'.' && raw.len() > 1 && raw.as_bytes()[1].is_ascii_digit())
        || ((first == b'-' || first == b'+') && raw.len() > 1 && (raw.as_bytes()[1].is_ascii_digit() || raw.as_bytes()[1] == b'.'));
    if !valid_start {
        return false;
    }
    // Debe contener '.' o 'e'/'E'
    raw.contains('.') || raw.contains('e') || raw.contains('E')
}

/// Punto de entrada publico: lexea un source completo.
pub fn lex(src: &str) -> Result<LexResult, Diagnostic> {
    Lexer::new(src).lex_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lex_basic_sexpr() {
        let r = lex("(mod foo @nostd (use bar))").unwrap();
        let kinds: Vec<String> = r.tokens.iter().map(|t| format!("{:?}", t.kind)).collect();
        assert!(kinds.iter().any(|k| k == "LParen"));
        assert!(kinds.iter().any(|k| k == "Sym(\"mod\")"));
    }

    #[test]
    fn lex_bom_removed() {
        let r = lex("\u{FEFF}(mod x)").unwrap();
        assert_eq!(r.source, "(mod x)");
        assert_eq!(r.tokens[0].kind, TokenKind::LParen);
    }

    #[test]
    fn lex_comments() {
        let r = lex("; comentario\n(mod x)").unwrap();
        let syms: Vec<&str> = r.tokens.iter().filter_map(|t| match &t.kind { TokenKind::Sym(s) => Some(s.as_str()), _ => None }).collect();
        assert_eq!(syms, vec!["mod", "x"]);
    }

    #[test]
    fn lex_strings_and_escapes() {
        let r = lex(r#"("hola\nmundo")"#).unwrap();
        match &r.tokens[1].kind {
            TokenKind::String(s) => assert_eq!(s, "hola\nmundo"),
            _ => panic!("esperaba string"),
        }
    }

    #[test]
    fn lex_ints_and_floats() {
        let r = lex("(-42 +3 3.14 1e10 .5 -.5)").unwrap();
        let mut ints = Vec::new();
        let mut floats = Vec::new();
        for t in &r.tokens {
            match &t.kind {
                TokenKind::Int(v) => ints.push(*v),
                TokenKind::Float(v) => floats.push(*v),
                _ => {}
            }
        }
        assert_eq!(ints, vec![-42, 3]);
        assert!(floats.iter().any(|v| (v - 3.14).abs() < f64::EPSILON));
        assert!(floats.iter().any(|v| (v - 1e10).abs() < f64::EPSILON));
        assert!(floats.iter().any(|v| (v - 0.5).abs() < f64::EPSILON));
        assert!(floats.iter().any(|v| (v - -0.5).abs() < f64::EPSILON));
    }

    #[test]
    fn lex_symbol_not_float() {
        // "e10" solo es simbolo si no empieza valido? e no es digito ni .+/- => simbolo
        let r = lex("(symbol_e10)").unwrap();
        match &r.tokens[1].kind {
            TokenKind::Sym(s) => assert_eq!(s, "symbol_e10"),
            _ => panic!("esperaba simbolo"),
        }
    }

    #[test]
    fn lex_bools() {
        let r = lex("(true false)").unwrap();
        match &r.tokens[1].kind { TokenKind::Bool(b) => assert!(*b), _ => panic!() }
        match &r.tokens[2].kind { TokenKind::Bool(b) => assert!(!*b), _ => panic!() }
    }

    #[test]
    fn lex_unterminated_string_err() {
        let r = lex("\"abc");
        assert!(r.is_err());
        let d = r.unwrap_err();
        assert_eq!(d.error_code, "E_UNTERMINATED_STRING");
    }
}
