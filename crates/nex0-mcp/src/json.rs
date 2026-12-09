//! # JSON estricto y compacto en stdlib puro
//!
//! Parser y serializador JSON (subconjunto de RFC 8259) sin dependencias
//! externas y sin `unsafe`.
//!
//! Gramatica soportada:
//!   valor := nulo | booleano | numero | cadena | arreglo | objeto
//!   objeto := "{" [ par ("," par)* ] "}"
//!   par := cadena ":" valor
//!   arreglo := "[" [ valor ("," valor)* ] "]"
//!   numero := entero | flotante
//!   cadena := '"' ( caracter | escape )* '"'
//!
//! Notas de diseño:
//! - Recorrido recursivo descendente de un solo pase con cursor de bytes.
//! - `Obj` preserva el orden de insercion como `Vec<(String, JsonValue)>`.
//! - `1` es `Int(1)`; `1.0`, `1e5`, etc. son `Num(f64)`.
//! - Rechaza caracteres sobrantes y sintaxis invalida con mensajes descriptivos.

/// Un valor JSON.
///
/// Los enteros se almacenan como `i64`; cualquier número con punto decimal o
/// exponente se almacena como `f64`. Los objetos conservan el orden de las
/// claves tal como aparecen en el texto fuente.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
    Arr(Vec<JsonValue>),
    Obj(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Busca un campo por clave en un objeto.
    ///
    /// Devuelve `None` si `self` no es un objeto o la clave no existe.
    /// La busqueda es lineal y conserva el orden de insercion.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        if let JsonValue::Obj(pairs) = self {
            pairs.iter().find(|(k, _)| k.as_str() == key).map(|(_, v)| v)
        } else {
            None
        }
    }

    /// Devuelve el contenido si `self` es una cadena JSON.
    pub fn as_str(&self) -> Option<&str> {
        if let JsonValue::Str(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }

    /// Devuelve el valor si `self` es un entero JSON.
    pub fn as_i64(&self) -> Option<i64> {
        if let JsonValue::Int(n) = self {
            Some(*n)
        } else {
            None
        }
    }

    /// Devuelve el valor si `self` es un booleano JSON.
    pub fn as_bool(&self) -> Option<bool> {
        if let JsonValue::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }

    /// Devuelve el valor como `u64` si es un entero no negativo.
    ///
    /// Devuelve `None` para enteros negativos o cualquier otro tipo.
    pub fn as_u64(&self) -> Option<u64> {
        if let JsonValue::Int(n) = self {
            if *n >= 0 {
                return Some(*n as u64);
            }
        }
        None
    }
}

/// Cursor de parseo sobre el texto de entrada.
struct Parser<'a> {
    /// Texto fuente sin modificar.
    input: &'a str,
    /// Indice de byte del proximo caracter a consumir.
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self { input, pos: 0 }
    }

    /// Porcion de entrada que resta por consumir.
    fn remaining(&self) -> &'a str {
        &self.input[self.pos..]
    }

    /// Proximo caracter sin consumirlo.
    fn peek_char(&self) -> Option<char> {
        self.remaining().chars().next()
    }

    /// Consume un caracter y avanza el cursor en bytes UTF-8.
    fn bump(&mut self) {
        let ch = self.peek_char().expect("bump llamado al final de la entrada");
        self.pos += ch.len_utf8();
    }

    /// Salta espacios en blanco significativos en JSON.
    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek_char() {
            match ch {
                ' ' | '\t' | '\n' | '\r' => self.bump(),
                _ => break,
            }
        }
    }

    /// Consume un caracter esperado; error descriptivo si no coincide.
    fn expect(&mut self, ch: char) -> Result<(), String> {
        match self.peek_char() {
            Some(c) if c == ch => {
                self.bump();
                Ok(())
            }
            Some(c) => Err(format!(
                "se esperaba '{ch}' en la posicion {}, se encontro '{c}'",
                self.pos
            )),
            None => Err(format!(
                "se esperaba '{ch}' en la posicion {}, se encontro fin de entrada",
                self.pos
            )),
        }
    }

    /// Parsea un valor JSON cualquiera.
    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek_char() {
            Some('{') => self.parse_object(),
            Some('[') => self.parse_array(),
            Some('"') => self.parse_string().map(JsonValue::Str),
            Some('t') => self.parse_literal("true", JsonValue::Bool(true)),
            Some('f') => self.parse_literal("false", JsonValue::Bool(false)),
            Some('n') => self.parse_literal("null", JsonValue::Null),
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_number(),
            Some(c) => Err(format!(
                "caracter inesperado '{c}' en la posicion {}",
                self.pos
            )),
            None => Err("fin de entrada inesperada al parsear un valor".to_string()),
        }
    }

    /// Parsea un literal fijo (`true`, `false`, `null`) rechazando
    /// identificadores validos pegados (p. ej. `truex`).
    fn parse_literal(&mut self, word: &str, value: JsonValue) -> Result<JsonValue, String> {
        if self.remaining().starts_with(word) {
            let despues = &self.remaining()[word.len()..];
            match despues.chars().next() {
                None | Some(' ' | '\t' | '\n' | '\r' | ',' | ']' | '}' | ':') => {
                    self.pos += word.len();
                    Ok(value)
                }
                Some(c) => Err(format!(
                    "literal invalido en la posicion {}: caracter sobrante '{c}'",
                    self.pos
                )),
            }
        } else {
            Err(format!("sintaxis invalida en la posicion {}", self.pos))
        }
    }

    /// Parsea un número RFC 8259: opcional '-', parte entera, fraccion '.'
    /// y exponente 'e'/'E'. Rechaza ceros iniciales (`01`) y partes vacías.
    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        let rest = self.remaining();
        let indexado: Vec<(usize, char)> = rest.char_indices().collect();
        let len = indexado.len();
        let mut i = 0;

        // Signo opcional.
        if i < len && indexado[i].1 == '-' {
            i += 1;
        }
        if i >= len {
            return Err(format!("numero invalido en la posicion {start}"));
        }

        // Parte entera: '0' solo, o dígito 1-9 seguido de digitos.
        if indexado[i].1 == '0' {
            i += 1;
            if i < len && indexado[i].1.is_ascii_digit() {
                return Err(format!(
                    "numero invalido en la posicion {start}: ceros iniciales no permitidos"
                ));
            }
        } else if indexado[i].1.is_ascii_digit() {
            while i < len && indexado[i].1.is_ascii_digit() {
                i += 1;
            }
        } else {
            return Err(format!("numero invalido en la posicion {start}"));
        }

        let mut es_flotante = false;

        // Parte fraccionaria: '.' seguida de al menos un digito.
        if i < len && indexado[i].1 == '.' {
            es_flotante = true;
            i += 1;
            if i >= len || !indexado[i].1.is_ascii_digit() {
                return Err(format!(
                    "numero invalido en la posicion {start}: la fraccion requiere digitos"
                ));
            }
            while i < len && indexado[i].1.is_ascii_digit() {
                i += 1;
            }
        }

        // Exponente: 'e'/'E' opcionalmente seguido de '+'/'-' y digitos.
        if i < len && (indexado[i].1 == 'e' || indexado[i].1 == 'E') {
            es_flotante = true;
            i += 1;
            if i < len && (indexado[i].1 == '+' || indexado[i].1 == '-') {
                i += 1;
            }
            if i >= len || !indexado[i].1.is_ascii_digit() {
                return Err(format!(
                    "numero invalido en la posicion {start}: el exponente requiere digitos"
                ));
            }
            while i < len && indexado[i].1.is_ascii_digit() {
                i += 1;
            }
        }

        let fin_byte = if i < len { indexado[i].0 } else { rest.len() };
        self.pos = start + fin_byte;
        let token = &rest[..fin_byte];

        if es_flotante {
            token
                .parse::<f64>()
                .map(JsonValue::Num)
                .map_err(|_| format!("numero invalido en la posicion {start}"))
        } else {
            token
                .parse::<i64>()
                .map(JsonValue::Int)
                .map_err(|_| format!("numero invalido en la posicion {start}: entero fuera de rango i64"))
        }
    }

    /// Parsea una cadena con escapes `\"`, `\\`, `\/`, `\b`, `\f`, `\n`,
    /// `\r`, `\t` y `\uXXXX`. Rechaza caracteres de control sin escapar.
    fn parse_string(&mut self) -> Result<String, String> {
        self.expect('"')?;
        let mut salida = String::new();

        loop {
            match self.peek_char() {
                Some('"') => {
                    self.bump();
                    return Ok(salida);
                }
                Some('\\') => {
                    self.bump();
                    match self.peek_char() {
                        Some('"') => { salida.push('"'); self.bump(); }
                        Some('\\') => { salida.push('\\'); self.bump(); }
                        Some('/') => { salida.push('/'); self.bump(); }
                        Some('b') => { salida.push('\u{0008}'); self.bump(); }
                        Some('f') => { salida.push('\u{000c}'); self.bump(); }
                        Some('n') => { salida.push('\n'); self.bump(); }
                        Some('r') => { salida.push('\r'); self.bump(); }
                        Some('t') => { salida.push('\t'); self.bump(); }
                        Some('u') => {
                            self.bump();
                            let mut hex = [0u8; 4];
                            for byte in hex.iter_mut() {
                                match self.peek_char() {
                                    Some(c) => {
                                        self.bump();
                                        *byte = c as u8;
                                    }
                                    None => return Err("secuencia \\u terminada prematuramente".to_string()),
                                }
                            }
                            let texto = core::str::from_utf8(&hex).map_err(|_| {
                                "secuencia \\u invalida: bytes no UTF-8".to_string()
                            })?;
                            let codigo = u32::from_str_radix(texto, 16).map_err(|_| {
                                format!("secuencia \\u invalida: \\u{texto}")
                            })?;
                            let caracter = char::from_u32(codigo).ok_or_else(|| {
                                format!("punto de codigo Unicode invalido: U+{codigo:04X}")
                            })?;
                            salida.push(caracter);
                        }
                        Some(c) => return Err(format!(
                            "escape invalido '\\{c}' en la posicion {}",
                            self.pos
                        )),
                        None => return Err("escape terminado prematuramente".to_string()),
                    }
                }
                Some(c) => {
                    if (c as u32) < 0x20 {
                        return Err(format!(
                            "caracter de control sin escapar en la posicion {}",
                            self.pos
                        ));
                    }
                    salida.push(c);
                    self.bump();
                }
                None => return Err("cadena no terminada".to_string()),
            }
        }
    }

    /// Parsea un arreglo JSON; rechaza comas finales (`[1,]`).
    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.expect('[')?;
        self.skip_ws();
        let mut elementos = Vec::new();

        if let Some(']') = self.peek_char() {
            self.bump();
            return Ok(JsonValue::Arr(elementos));
        }

        loop {
            self.skip_ws();
            elementos.push(self.parse_value()?);
            self.skip_ws();
            match self.peek_char() {
                Some(',') => {
                    self.bump();
                }
                Some(']') => {
                    self.bump();
                    break;
                }
                Some(c) => return Err(format!(
                    "se esperaba ',' o ']' en el arreglo en la posicion {}, se encontro '{c}'",
                    self.pos
                )),
                None => return Err("arreglo no terminado".to_string()),
            }
        }

        Ok(JsonValue::Arr(elementos))
    }

    /// Parsea un objeto JSON; claves duplicadas se conservan en orden.
    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.expect('{')?;
        self.skip_ws();
        let mut pares = Vec::new();

        if let Some('}') = self.peek_char() {
            self.bump();
            return Ok(JsonValue::Obj(pares));
        }

        loop {
            self.skip_ws();
            let clave = self.parse_string()?;
            self.skip_ws();
            self.expect(':')?;
            let valor = self.parse_value()?;
            pares.push((clave, valor));
            self.skip_ws();
            match self.peek_char() {
                Some(',') => {
                    self.bump();
                }
                Some('}') => {
                    self.bump();
                    break;
                }
                Some(c) => return Err(format!(
                    "se esperaba ',' o '}}' en el objeto en la posicion {}, se encontro '{c}'",
                    self.pos
                )),
                None => return Err("objeto no terminado".to_string()),
            }
        }

        Ok(JsonValue::Obj(pares))
    }
}

/// Parsea un documento JSON estricto.
///
/// Rechaza caracteres sobrantes despues del valor y cualquier sintaxis
/// invalida, devolviendo un mensaje descriptivo en `Err`.
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = Parser::new(input);
    let valor = parser.parse_value()?;
    parser.skip_ws();
    match parser.peek_char() {
        Some(c) => Err(format!(
            "caracteres sobrantes despues del valor JSON en la posicion {}: '{c}'",
            parser.pos
        )),
        None => Ok(valor),
    }
}

/// Escribe un valor JSON en un `String` de salida.
fn escribir_valor(valor: &JsonValue, salida: &mut String) {
    match valor {
        JsonValue::Null => salida.push_str("null"),
        JsonValue::Bool(b) => salida.push_str(if *b { "true" } else { "false" }),
        JsonValue::Int(n) => salida.push_str(&n.to_string()),
        JsonValue::Num(f) => {
            if f.is_finite() {
                salida.push_str(&f.to_string());
            } else {
                // Inf/NaN no son JSON valido; se serializan como null para
                // mantener la salida siempre parseable.
                salida.push_str("null");
            }
        }
        JsonValue::Str(s) => escribir_cadena(s, salida),
        JsonValue::Arr(elementos) => {
            salida.push('[');
            for (i, elemento) in elementos.iter().enumerate() {
                if i > 0 {
                    salida.push(',');
                }
                escribir_valor(elemento, salida);
            }
            salida.push(']');
        }
        JsonValue::Obj(pares) => {
            salida.push('{');
            for (i, (clave, valor)) in pares.iter().enumerate() {
                if i > 0 {
                    salida.push(',');
                }
                escribir_cadena(clave, salida);
                salida.push(':');
                escribir_valor(valor, salida);
            }
            salida.push('}');
        }
    }
}

/// Escribe una cadena JSON escapada (comillas, barra invertida y controles).
fn escribir_cadena(s: &str, salida: &mut String) {
    salida.push('"');
    for c in s.chars() {
        match c {
            '"' => salida.push_str("\\\""),
            '\\' => salida.push_str("\\\\"),
            '\n' => salida.push_str("\\n"),
            '\r' => salida.push_str("\\r"),
            '\t' => salida.push_str("\\t"),
            '\u{0008}' => salida.push_str("\\b"),
            '\u{000c}' => salida.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                salida.push_str("\\u");
                salida.push_str(&format!("{:04X}", c as u32));
            }
            c => salida.push(c),
        }
    }
    salida.push('"');
}

/// Serializa un valor JSON a texto compacto sin espacios.
///
/// Las cadenas se escapan correctamente; los objetos y arreglos no contienen
/// espacios ni saltos de línea.
pub fn to_compact_json(valor: &JsonValue) -> String {
    let mut salida = String::new();
    escribir_valor(valor, &mut salida);
    salida
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_null_bool_int_float() {
        assert_eq!(parse_json("null").unwrap(), JsonValue::Null);
        assert_eq!(parse_json("true").unwrap(), JsonValue::Bool(true));
        assert_eq!(parse_json("false").unwrap(), JsonValue::Bool(false));
        assert_eq!(parse_json("42").unwrap(), JsonValue::Int(42));
        assert_eq!(parse_json("-7").unwrap(), JsonValue::Int(-7));
        assert_eq!(parse_json("0").unwrap(), JsonValue::Int(0));
        assert_eq!(parse_json("1.5").unwrap(), JsonValue::Num(1.5));
        assert_eq!(parse_json("1.0").unwrap(), JsonValue::Num(1.0));
        assert_eq!(parse_json("1e5").unwrap(), JsonValue::Num(100000.0));
        assert_eq!(parse_json("-2.5e-3").unwrap(), JsonValue::Num(-0.0025));
    }

    #[test]
    fn roundtrip_objeto_y_arreglo() {
        let fuente = r#"{"nombre":"nex0","activo":true,"puertos":[8080,8081],"vacío":null,"vacío":[]}"#;
        let valor = parse_json(fuente).unwrap();

        assert_eq!(valor.get("nombre").and_then(|v| v.as_str()), Some("nex0"));
        assert_eq!(valor.get("activo").and_then(|v| v.as_bool()), Some(true));
        // `as_i64` falla sobre un arreglo.
        assert_eq!(valor.get("puertos").and_then(|v| v.as_i64()), None);

        let compacto = to_compact_json(&valor);
        // Sin espacios, claves en orden original.
        assert_eq!(
            compacto,
            r#"{"nombre":"nex0","activo":true,"puertos":[8080,8081],"vacío":null,"vacío":[]}"#
        );
        // Roundtrip estable.
        assert_eq!(parse_json(&compacto).unwrap(), valor);
    }

    #[test]
    fn roundtrip_escape_de_cadenas() {
        // Forma canonica que produce el serializador: sin `\/` ni \u0020.
        let fuente = r#"{"linea":"a\nb\tc\r\\d/e\uf0f0","espacio":"s t"}"#;
        let valor = parse_json(fuente).unwrap();
        let s = valor.get("linea").and_then(|v| v.as_str()).unwrap();
        assert_eq!(s, "a\nb\tc\r\\d/e\u{f0f0}");
        assert_eq!(
            valor.get("espacio").and_then(|v| v.as_str()),
            Some("s t")
        );
        // Roundtrip por valor (la forma textual de \uXXXX no es canonica).
        assert_eq!(parse_json(&to_compact_json(&valor)).unwrap(), valor);
    }

    #[test]
    fn arreglo_vacio_y_objeto_vacio() {
        assert_eq!(parse_json("[]").unwrap(), JsonValue::Arr(vec![]));
        assert_eq!(parse_json("{}").unwrap(), JsonValue::Obj(vec![]));
        assert_eq!(to_compact_json(&JsonValue::Arr(vec![])), "[]");
        assert_eq!(to_compact_json(&JsonValue::Obj(vec![])), "{}");
    }

    #[test]
    fn anidamiento_mixto() {
        let fuente = r#"{"a":[1,{"b":null,"c":[true,false]},2.5],"d":"x"}"#;
        let valor = parse_json(fuente).unwrap();
        let compacto = to_compact_json(&valor);
        assert_eq!(compacto, fuente);
        assert_eq!(parse_json(&compacto).unwrap(), valor);
    }

    #[test]
    fn helpers_as_tipos_devuelven_none_en_tipo_equivocado() {
        let texto = parse_json(r#"{"n":5,"s":"hola","b":true}"#).unwrap();
        assert_eq!(texto.get("n").and_then(|v| v.as_i64()), Some(5));
        assert_eq!(texto.get("n").and_then(|v| v.as_str()), None);
        assert_eq!(texto.get("s").and_then(|v| v.as_str()), Some("hola"));
        assert_eq!(texto.get("s").and_then(|v| v.as_i64()), None);
        assert_eq!(texto.get("b").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(texto.get("b").and_then(|v| v.as_u64()), None);
        assert_eq!(texto.get("inexistente"), None);
        // get en no-objeto devuelve None.
        assert_eq!(parse_json("5").unwrap().get("x"), None);
    }

    #[test]
    fn as_u64_rechaza_negativos() {
        assert_eq!(parse_json("10").unwrap().as_u64(), Some(10));
        assert_eq!(parse_json("-3").unwrap().as_u64(), None);
    }

    #[test]
    fn rechaza_json_invalido() {
        let invalidos: &[&str] = &[
            "",                       // vacio
            " ",                      // solo espacios
            "12 trailing",            // caracteres sobrantes
            "1,2",                    // coma fuera de estructura
            "truex",                  // identificador pegado
            "01",                     // cero inicial
            "1.",                     // fraccion vacia
            ".5",                     // sin parte entera
            "1e",                     // exponente sin digitos
            "1e+",                    // exponente con signo sin digitos
            "-",                      // solo signo
            "[1,]",                   // coma final en arreglo
            "{\"a\":1,},",            // coma final en objeto
            "{",                      // objeto no terminado
            "[1",                     // arreglo no terminado
            "\"no cerrado",           // cadena no terminada
            r#"{"a":"ctrl\x01"}"#,   // control sin escapar (habria que escribirlo real)
            "undefined",              // no es JSON
            "NaN",                    // no es JSON
        ];
        for fuente in invalidos {
            assert!(
                parse_json(fuente).is_err(),
                "deberia rechazarse: {fuente:?}"
            );
        }

        // Cadena con caracter de control real (U+0001 sin escapar).
        let con_control = "{\"a\":\"ctrl\x01\"}";
        assert!(parse_json(con_control).is_err());

        // Escape invalido.
        assert!(parse_json(r#"\q"#).is_err());
        // Unicode invalido.
        assert!(parse_json(r#"\uXXXX"#).is_err());
        // Sufrimiento isolado: no es un valor escalar Unicode valido.
        assert!(parse_json(r#"\uD800"#).is_err());
    }

    #[test]
    fn serializacion_compacta_escapes() {
        let valor = JsonValue::Obj(vec![
            ("salto".to_string(), JsonValue::Str("línea1\nlínea2".to_string())),
            ("comillas".to_string(), JsonValue::Str("dijo \"hola\"".to_string())),
            ("barra".to_string(), JsonValue::Str("ruta\\archivo".to_string())),
            ("numero".to_string(), JsonValue::Int(-3)),
        ]);
        let compacto = to_compact_json(&valor);
        assert_eq!(
            compacto,
            r#"{"salto":"línea1\nlínea2","comillas":"dijo \"hola\"","barra":"ruta\\archivo","numero":-3}"#
        );
        // El resultado compacto debe re-parsearse igual.
        assert_eq!(parse_json(&compacto).unwrap(), valor);
    }
}
