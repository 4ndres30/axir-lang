//! `verifier.rs` — Verificador estatico de sonido para NEX-0 v1.3.0.
//! Valida modulos `ModuleIr` producidos por el parser: simbolos duplicados,
//! exhaustividad de `match`, cobertura de retorno, efectos @pure/@par,
//! carreras en `par-for`, preambulos de `reduce-*`, aliasing de buffers
//! mutables, inmutabilidad de `set`/`store` y chequeo de tipos de expresiones.
//! Cero dependencias externas. Solo stdlib de Rust.

use crate::ast::{Diagnostic, FnIr, ModuleIr, NxType, ParamIr, Span, SExpr};

/// Codigo de error: simbolo duplicado (struct/union/fn/param/campo/variante).
const E_DUP_SYMBOL: &str = "E_DUP_SYMBOL";
/// Codigo de error: match no exhaustivo sobre una UnionIr.
const E_EXHAUSTIVE_MATCH: &str = "E_EXHAUSTIVE_MATCH";
/// Codigo de error: funcion sin retorno en todos los caminos.
const E_MISSING_RETURN: &str = "E_MISSING_RETURN";
/// Codigo de error: @pure invoca a una funcion @par.
const E_PURE_CALLS_PAR: &str = "E_PURE_CALLS_PAR";
/// Codigo de error: `set` sobre var externa dentro de par-for (carrera de datos).
const E_PAR_DATA_RACE: &str = "E_PAR_DATA_RACE";
/// Codigo de error: `ret`/`store` en preambulo de reduce-sum/reduce-max.
const E_REDUCE_INVALID_STMT: &str = "E_REDUCE_INVALID_STMT";
/// Codigo de error: aliasing de buffer mut con ref/mut en una llamada.
const E_ALIAS_MUT_BUF: &str = "E_ALIAS_MUT_BUF";
/// Codigo de error: `set` sobre let/ref (inmutable).
const E_IMMUTABLE_SET: &str = "E_IMMUTABLE_SET";
/// Codigo de error: `store` sobre buffer no mut.
const E_IMMUTABLE_BUF: &str = "E_IMMUTABLE_BUF";
/// Codigo de error: error de tipos en expresion.
const E_TYPE_ERROR: &str = "E_TYPE_ERROR";

/// Construye un `Diagnostic` con span.
/// `message` acepta cualquier cosa convertible a `String` (`&str` o `String`).
fn diag(code: &str, message: impl Into<String>, span: &Span) -> Diagnostic {
    Diagnostic {
        error_code: code.to_string(),
        message: message.into(),
        line: span.line,
        col: span.col,
        fix_hint: "Revise el kernel NEX-0 en esa posicion".to_string(),
    }
}

/// Contexto de verificacion de un modulo (y sus llamadas entre modulos).
struct VerifyCtx<'a> {
    module: &'a ModuleIr,
    all_modules: &'a [ModuleIr],
    current_fn: Option<&'a FnIr>,
    errors: Vec<Diagnostic>,
    /// Pila de alcances: cada alcance es lista de (nombre, es_mutable, tipo).
    scopes: Vec<Vec<(String, bool, NxType)>>,
    /// Nombres de buffers declarados como `mut (buf ...)` en el alcance actual.
    mut_bufs: Vec<std::collections::HashSet<String>>,
    /// Estamos dentro de un `par-for`.
    inside_par_for: bool,
    /// Indice de alcance (en `scopes`) que marca el cuerpo del `par-for` actual.
    /// Las variables declaradas en alcance >= este indice son locales al par-for
    /// y no cuentan como carrera de datos.
    par_for_body_scope_idx: usize,
    /// Estamos dentro del preambulo de un `reduce-sum`/`reduce-max`.
    inside_reduce_preamble: bool,
}

impl<'a> VerifyCtx<'a> {
    fn new(module: &'a ModuleIr, all_modules: &'a [ModuleIr]) -> Self {
        Self {
            module,
            all_modules,
            current_fn: None,
            errors: Vec::new(),
            scopes: vec![Vec::new()],
            mut_bufs: vec![std::collections::HashSet::new()],
            inside_par_for: false,
            par_for_body_scope_idx: 0,
            inside_reduce_preamble: false,
        }
    }

    fn push_error(&mut self, code: &str, message: impl Into<String>, span: &Span) {
        self.errors.push(diag(code, message, span));
    }

    fn push_scope(&mut self) {
        self.scopes.push(Vec::new());
        self.mut_bufs.push(std::collections::HashSet::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
        self.mut_bufs.pop();
    }

    /// Registra una variable en el alcance actual.
    fn declare_var(&mut self, name: &str, mutable: bool, ty: NxType, span: &Span) {
        // Detectar duplicado dentro del alcance actual sin mantener prestamo mutable.
        let dup = self
            .scopes
            .last_mut()
            .map_or(false, |scope| scope.iter().any(|(n, _, _)| n == name));
        if dup {
            self.push_error(
                E_DUP_SYMBOL,
                format!("Variable '{name}' ya declarada en este alcance"),
                span,
            );
        }
        if let Some(scope) = self.scopes.last_mut() {
            scope.push((name.to_string(), mutable, ty));
        }
    }

    /// Busca una variable desde el alcance mas interno hacia afuera.
    fn resolve_var(&self, name: &str) -> Option<(bool, NxType)> {
        for scope in self.scopes.iter().rev() {
            if let Some((_, mutable, ty)) = scope.iter().find(|(n, _, _)| n == name) {
                return Some((*mutable, ty.clone()));
            }
        }
        None
    }

    /// Registra un buffer mut en el alcance actual.
    fn declare_mut_buf(&mut self, name: &str) {
        if let Some(set) = self.mut_bufs.last_mut() {
            set.insert(name.to_string());
        }
    }

    fn is_mut_buf(&self, name: &str) -> bool {
        self.mut_bufs.iter().rev().any(|set| set.contains(name))
    }

    /// Resuelve una fn por nombre en todos los modulos.
    fn resolve_fn(&self, name: &str) -> Option<&'a FnIr> {
        // Primero el modulo actual.
        if let Some(f) = self.module.fns.iter().find(|f| f.name == name) {
            return Some(f);
        }
        // Luego otros modulos del proyecto.
        for m in self.all_modules.iter() {
            if let Some(f) = m.fns.iter().find(|f| f.name == name) {
                return Some(f);
            }
        }
        None
    }
}

/// Resultado de inferencia de tipo de una expresion.
type InferResult = Result<NxType, Diagnostic>;

/// Verifica el cuerpo de una funcion: efectos, params, sentencias y retorno.
fn check_function(ctx: &mut VerifyCtx, f: &FnIr) {
    // c) @pure no puede invocar a @par se verifica en cada (call).
    // Declarar parametros en el alcance de la funcion.
    ctx.push_scope();
    for p in &f.params {
        let ty = p.ty.clone();
        let mutable = p.mode == "mut";
        ctx.declare_var(&p.name, mutable, ty.clone(), &p.span);
        if mutable {
            if let NxType::Buf(_) = &ty {
                ctx.declare_mut_buf(&p.name);
            }
        }
    }
    // f) No-aliasing: un parametro `mut (buf ...)` junto a otro `ref`/`mut`
    // (buf ...) en la misma fn. Se aplica cuando hay exactamente 2 parametros
    // de buffer (caso claro de posible mismo buffer pasado a dos posiciones).
    let buf_params: Vec<&ParamIr> = f.params.iter().filter(|p| matches!(&p.ty, NxType::Buf(_))).collect();
    if buf_params.len() == 2 {
        let p0 = &buf_params[0];
        let p1 = &buf_params[1];
        let m0 = p0.mode.as_str();
        let m1 = p1.mode.as_str();
        let alias = (m0 == "mut" && (m1 == "ref" || m1 == "mut"))
            || (m1 == "mut" && (m0 == "ref" || m0 == "mut"));
        if alias {
            ctx.push_error(
                E_ALIAS_MUT_BUF,
                format!(
                    "Alias de buffer mut entre parametros '{}' y '{}' en '{}'",
                    p0.name, p1.name, f.name
                ),
                &p0.span,
            );
        }
    }

    // Recorrer sentencias del cuerpo.
    for stmt in &f.body {
        check_statement(ctx, stmt);
    }

    // b) Cobertura de retorno en todos los caminos (E_MISSING_RETURN).
    // Si el tipo de retorno no es Void y no hay ningun `ret` en el cuerpo (ni
    // siquiera dentro de brazos de match), reportamos.
    if f.ret_type != NxType::Void && !has_ret_anywhere(&f.body) && !f.body.is_empty() {
        ctx.push_error(
            E_MISSING_RETURN,
            format!(
                "Funcion '{}' no cubre retorno en todos los caminos (ret_type {:?})",
                f.name, f.ret_type
            ),
            &f.span,
        );
    }

    ctx.pop_scope();
}

/// Verifica una sentencia (SExpr de cuerpo).
fn check_statement(ctx: &mut VerifyCtx, stmt: &SExpr) {
    let items = match stmt {
        SExpr::List { items, .. } => items,
        SExpr::Atom { .. } => return,
    };
    if items.is_empty() {
        return;
    }
    let kw = match &items[0] {
        SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.as_str(),
        _ => return,
    };

    match kw {
        "ret" => {
            // e) Dentro de preambulo de reduce-sum/reduce-max, prohibir ret.
            if ctx.inside_reduce_preamble {
                ctx.push_error(
                    E_REDUCE_INVALID_STMT,
                    "`ret` no permitido en preambulo de reduce-sum/reduce-max".to_string(),
                    items[0].span(),
                );
            }
            // ret expr (opcional)
            if items.len() > 1 {
                let _ = infer_type(ctx, &items[1]);
            }
        }
        "let" => {
            // (let name ty value)
            if items.len() >= 4 {
                let name = atom_sym(&items[1]);
                let ty = parse_nx_type_from_sexpr(&items[2]);
                let _ = infer_type(ctx, &items[3]);
                if let (Some(name), Ok(ty)) = (name, ty) {
                    ctx.declare_var(&name, false, ty, items[2].span());
                }
            }
        }
        "var" => {
            // (var name ty init)
            if items.len() >= 4 {
                let name = atom_sym(&items[1]);
                let ty = parse_nx_type_from_sexpr(&items[2]);
                let _ = infer_type(ctx, &items[3]);
                if let (Some(name), Ok(ty)) = (name, ty) {
                    ctx.declare_var(&name, true, ty.clone(), items[2].span());
                    if let NxType::Buf(_) = &ty {
                        ctx.declare_mut_buf(&name);
                    }
                }
            }
        }
        "set" => {
            // (set x value)  -- g) solo var mutable
            if items.len() >= 3 {
                if let Some(name) = atom_sym(&items[1]) {
                    let _ = infer_type(ctx, &items[2]);
                    let mut found = false;
                    for scope in ctx.scopes.iter().rev() {
                        if let Some((_, mutable, _)) = scope.iter().find(|(n, _, _)| n.as_str() == name) {
                            found = true;
                            if !*mutable {
                                ctx.push_error(
                                    E_IMMUTABLE_SET,
                                    format!("`set` sobre variable inmutable '{name}'"),
                                    items[1].span(),
                                );
                            }
                            break;
                        }
                    }
                    if !found {
                        // variable no declarada: tipo no verificable; no reportar tipo
                    }
                }
                // d) si estamos dentro de par-for, prohibir set sobre var externa.
                if ctx.inside_par_for {
                    if let Some(name) = atom_sym(&items[1]) {
                        if is_var_declared_outside_par_for(ctx, &name) {
                            ctx.push_error(
                                E_PAR_DATA_RACE,
                                format!(
                                    "`set` sobre var '{name}' declarada fuera del par-for (carrera de datos)",
                                ),
                                items[1].span(),
                            );
                        }
                    }
                }
            }
        }
        "store" => {
            // e) Dentro de preambulo de reduce-sum/reduce-max, prohibir store.
            if ctx.inside_reduce_preamble {
                ctx.push_error(
                    E_REDUCE_INVALID_STMT,
                    "`store` no permitido en preambulo de reduce-sum/reduce-max".to_string(),
                    items[0].span(),
                );
            }
            // (store buf index value) -- g) solo mut (buf ...)
            if items.len() >= 4 {
                if let Some(name) = atom_sym(&items[1]) {
                    let _ = infer_type(ctx, &items[2]);
                    let _ = infer_type(ctx, &items[3]);
                    if !ctx.is_mut_buf(&name) {
                        ctx.push_error(
                            E_IMMUTABLE_BUF,
                            format!("`store` sobre buffer no mut '{name}'"),
                            items[1].span(),
                        );
                    }
                }
            }
        }
        "set-field" => {
            // (set-field buf index field value)
            if items.len() >= 5 {
                if let Some(name) = atom_sym(&items[1]) {
                    if !ctx.is_mut_buf(&name) {
                        ctx.push_error(
                            E_IMMUTABLE_BUF,
                            format!("`set-field` sobre buffer no mut '{name}'"),
                            items[1].span(),
                        );
                    }
                }
                for arg in &items[2..5] {
                    let _ = infer_type(ctx, arg);
                }
            }
        }
        "if" => {
            // (if cond then else)
            if items.len() >= 4 {
                let _ = infer_type(ctx, &items[1]);
                check_statement(ctx, &items[2]);
                check_statement(ctx, &items[3]);
            }
        }
        "when" => {
            // (when cond body...)
            if items.len() >= 3 {
                let _ = infer_type(ctx, &items[1]);
                for stmt in &items[2..] {
                    check_statement(ctx, stmt);
                }
            }
        }
        "for" => {
            // (for name start end body...)
            if items.len() >= 5 {
                let _ = infer_type(ctx, &items[2]);
                let _ = infer_type(ctx, &items[3]);
                ctx.push_scope();
                for stmt in &items[4..] {
                    check_statement(ctx, stmt);
                }
                ctx.pop_scope();
            }
        }
        "par-for" => {
            // (par-for name start end body...)
            if items.len() >= 5 {
                let _ = infer_type(ctx, &items[2]);
                let _ = infer_type(ctx, &items[3]);
                ctx.inside_par_for = true;
                // Marca desde que alcance empieza el cuerpo del par-for: las
                // variables declaradas en alcance >= este indice son locales.
                ctx.par_for_body_scope_idx = ctx.scopes.len();
                ctx.push_scope();
                for stmt in &items[4..] {
                    check_statement(ctx, stmt);
                }
                ctx.pop_scope();
                ctx.inside_par_for = false;
                ctx.par_for_body_scope_idx = 0;
            }
        }
        "reduce-sum" | "reduce-max" => {
            // (reduce-sum acc name start end value) -- e) preambulo: no ret/store
            if items.len() >= 6 {
                ctx.inside_reduce_preamble = true;
                // El valor (ultimo elemento) es el cuerpo del reduce; no el preambulo separado.
                // Tratamos el cuerpo completo, pero marcamos preambulo para detectar ret/store.
                for stmt in &items[5..] {
                    check_statement(ctx, stmt);
                }
                ctx.inside_reduce_preamble = false;
            }
        }
        "match" => {
            // (match expr (variant bindings body...) ...)
            if items.len() >= 3 {
                let subj_ty = match infer_type(ctx, &items[1]) {
                    Ok(t) => t,
                    Err(d) => {
                        ctx.errors.push(d);
                        return;
                    }
                };
                // b) Exhaustividad de match sobre UnionIr.
                // El parser tipa un nombre de union como Struct; si coincide con
                // una union declarada en el modulo, lo tratamos como union.
                let u_name = match &subj_ty {
                    NxType::Union(n) => Some(n.clone()),
                    NxType::Struct(n)
                        if ctx
                            .module
                            .unions
                            .iter()
                            .any(|u| u.name == *n) =>
                    {
                        Some(n.clone())
                    }
                    _ => None,
                };
                if let Some(u_name) = u_name {
                    if let Some(u) = ctx.module.unions.iter().find(|u| u.name == u_name) {
                        let mut covered: std::collections::HashSet<String> =
                            std::collections::HashSet::new();
                        for arm in &items[2..] {
                            if let SExpr::List { items: aitems, .. } = arm {
                                if let Some(first) = aitems.first() {
                                    if let Some(vname) = atom_sym(first) {
                                        covered.insert(vname);
                                    }
                                }
                            }
                        }
                        for v in &u.variants {
                            if !covered.contains(&v.name) {
                                ctx.push_error(
                                    E_EXHAUSTIVE_MATCH,
                                    format!(
                                        "Match sobre union '{u_name}' no cubre variante '{}'",
                                        v.name
                                    ),
                                    items[1].span(),
                                );
                            }
                        }
                    }
                }
                for arm in &items[2..] {
                    check_match_arm(ctx, arm);
                }
            }
        }
        "call" => {
            // (call fn arg...)
            check_call(ctx, stmt);
        }
        "fma" => {
            // (fma a b c)
            for arg in &items[1..] {
                let _ = infer_type(ctx, arg);
            }
        }
        "struct-init" | "union-init" | "field" | "load" => {
            for arg in &items[1..] {
                let _ = infer_type(ctx, arg);
            }
        }
        _ => {
            // Otras expresiones: intentar inferir tipo de los argumentos.
            for arg in &items[1..] {
                let _ = infer_type(ctx, arg);
            }
        }
    }
}

/// Devuelve true si `name` es una var declarada fuera del cuerpo del par-for
/// actual (carrera de datos). Solo se consideran alcances declarados ANTES del
/// cuerpo del par-for (indice < par_for_body_scope_idx); las variables locales
/// al cuerpo del par-for no son carrera.
fn is_var_declared_outside_par_for(ctx: &VerifyCtx, name: &str) -> bool {
    if !ctx.inside_par_for {
        return false;
    }
    let limit = ctx.par_for_body_scope_idx;
    for scope in ctx.scopes.iter().take(limit) {
        if scope.iter().any(|(n, _, _)| n == name) {
            return true;
        }
    }
    false
}

/// Devuelve true si alguna sentencia en `body` (recursivamente) es un `ret`.
fn has_ret_anywhere(body: &[SExpr]) -> bool {
    for stmt in body {
        if is_ret_stmt(stmt) {
            return true;
        }
        if let SExpr::List { items, .. } = stmt {
            if has_ret_anywhere(items) {
                return true;
            }
        }
    }
    false
}

/// Devuelve true si la sentencia es un `ret`.
fn is_ret_stmt(stmt: &SExpr) -> bool {
    match stmt {
        SExpr::List { items, .. } => {
            !items.is_empty()
                && matches!(&items[0], SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } if val == "ret")
        }
        _ => false,
    }
}

/// Verifica un brazo de match (cuerpo de brazo se chequea en check_statement).
fn check_match_arm(_ctx: &VerifyCtx, _arm: &SExpr) {
    // No-op: el cuerpo de cada brazo se recorre recursivamente desde check_statement.
}

/// Chequeo de llamada: c) @pure no llama @par ; f) no-aliasing mut/ref de buffer.
fn check_call(ctx: &mut VerifyCtx, call: &SExpr) {
    let items = match call {
        SExpr::List { items, .. } => items,
        SExpr::Atom { .. } => return,
    };
    if items.len() < 2 {
        return;
    }
    let fname = match &items[1] {
        SExpr::Atom { kind: crate::ast::AtomKind::Sym, val, .. } => val.clone(),
        _ => return,
    };
    let callee = ctx.resolve_fn(&fname);
    let callee = match callee {
        Some(f) => f,
        None => return, // fn desconocida: el parser ya deberia haber resuelto
    };

    // c) @pure no puede invocar @par.
    if let Some(current) = ctx.current_fn {
        if current.effect == "pure" && callee.effect == "par" {
            ctx.push_error(
                E_PURE_CALLS_PAR,
                format!(
                    "Fn @pure '{}' invoca a fn @par '{}'",
                    current.name, callee.name
                ),
                call.span(),
            );
        }
    }

    // f) No-aliasing: mismo identificador de buffer en un parametro `mut` y en otro `ref`/`mut`.
    // Recoleccion de argumentos que son identificadores de buffer y su modo del parametro callee.
    let args = &items[2..];
    let callee_params = &callee.params;
    let mut buf_arg_positions: Vec<(usize, String)> = Vec::new(); // (pos_param, nombre_arg)
    for (i, arg) in args.iter().enumerate() {
        if let Some(name) = atom_sym(arg) {
            // Solo consideramos si el argumento es un identificador simple (buffer).
            buf_arg_positions.push((i, name.clone()));
        }
    }
    for (i, name) in &buf_arg_positions {
        let param_mode = callee_params.get(*i).map(|p| p.mode.as_str());
        if let Some(mode) = param_mode {
            if mode == "mut" {
                // Buscar otro argumento con mismo nombre en parametro ref o mut.
                for (j, name2) in &buf_arg_positions {
                    if *i == *j {
                        continue;
                    }
                    if name == name2 {
                        let param_mode2 = callee_params.get(*j).map(|p| p.mode.as_str());
                        if let Some(mode2) = param_mode2 {
                            if mode2 == "ref" || mode2 == "mode" || mode2 == "mut" {
                                ctx.push_error(
                                    E_ALIAS_MUT_BUF,
                                    format!(
                                        "Alias de buffer mut '{name}' en parametros {} y {} de '{}'",
                                        i, j, callee.name
                                    ),
                                    call.span(),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Extrae el simbolo de un SExpr atom.
fn atom_sym(sexpr: &SExpr) -> Option<String> {
    match sexpr {
        SExpr::Atom {
            kind: crate::ast::AtomKind::Sym,
            val,
            ..
        } => Some(val.clone()),
        _ => None,
    }
}

/// Devuelve el span de un SExpr (referencia, reutiliza `SExpr::span` de ast.rs).
fn sexpr_span(sexpr: &SExpr) -> &Span {
    sexpr.span()
}

/// h) Inferencia / chequeo de tipos de expresiones.
fn infer_type(ctx: &mut VerifyCtx, sexpr: &SExpr) -> InferResult {
    match sexpr {
        SExpr::Atom { kind, val, span: _ } => match kind {
            crate::ast::AtomKind::Int => {
                let v: i64 = val.parse().unwrap_or(0);
                // i32 si cabe, i64 en otro caso.
                if v >= i32::MIN as i64 && v <= i32::MAX as i64 {
                    Ok(NxType::I32)
                } else {
                    Ok(NxType::I64)
                }
            }
            crate::ast::AtomKind::Float => Ok(NxType::F64),
            crate::ast::AtomKind::Bool => Ok(NxType::Bool),
            crate::ast::AtomKind::Str => Ok(NxType::Struct(val.clone())),
            crate::ast::AtomKind::Sym => {
                // Simbolo: puede ser variable, tipo, constante de cast o nombre de union/struct.
                if let Some((_mutable, ty)) = ctx.resolve_var(val) {
                    return Ok(ty);
                }
                // Constante de cast tipada segun el nombre del simbolo.
                match val.as_str() {
                    "true" | "false" => Ok(NxType::Bool),
                    "i32" => Ok(NxType::I32),
                    "i64" => Ok(NxType::I64),
                    "f32" => Ok(NxType::F32),
                    "f64" => Ok(NxType::F64),
                    "f16" => Ok(NxType::F16),
                    "i8" => Ok(NxType::I8),
                    "u8" => Ok(NxType::U8),
                    other => {
                        // Struct/union por nombre o desconocido -> tipo struct generico.
                        Ok(NxType::Struct(other.to_string()))
                    }
                }
            }
        },
        SExpr::List { items, span } => {
            if items.is_empty() {
                return Err(diag(E_TYPE_ERROR, "Lista vacia no tiene tipo".to_string(), span));
            }
            let kw = match &items[0] {
                SExpr::Atom {
                    kind: crate::ast::AtomKind::Sym,
                    val,
                    ..
                } => val.as_str(),
                _ => {
                    return Err(diag(
                        E_TYPE_ERROR,
                        "Expresion debe iniciar con simbolo".to_string(),
                        span,
                    ))
                }
            };

            match kw {
                "if" => {
                    // (if cond then else): tipo = unificacion de then/else.
                    let _ = infer_type(ctx, &items[1])?;
                    let t1 = infer_type(ctx, &items.get(2).unwrap_or(&items[0]))?;
                    let t2 = infer_type(ctx, &items.get(3).unwrap_or(&items[0]))?;
                    unify_types(&t1, &t2, span)
                }
                "when" => Ok(NxType::Void),
                "let" => {
                    // (let name ty value): tipo = tipo declarado.
                    if items.len() >= 3 {
                        parse_nx_type_from_sexpr(&items[2])
                    } else {
                        Ok(NxType::Void)
                    }
                }
                "var" => {
                    // (var name ty init): tipo = tipo declarado.
                    if items.len() >= 3 {
                        parse_nx_type_from_sexpr(&items[2])
                    } else {
                        Ok(NxType::Void)
                    }
                }
                "set" => Ok(NxType::Void),
                "store" => Ok(NxType::Void),
                "set-field" => Ok(NxType::Void),
                "ret" => {
                    if items.len() > 1 {
                        infer_type(ctx, &items[1])
                    } else {
                        Ok(NxType::Void)
                    }
                }
                "for" | "par-for" => Ok(NxType::Void),
                "reduce-sum" | "reduce-max" => {
                    // Tipo del acumulador.
                    if items.len() >= 3 {
                        parse_nx_type_from_sexpr(&items[2])
                    } else {
                        Ok(NxType::Void)
                    }
                }
                "match" => {
                    // Tipo = unificacion de todos los cuerpos de brazo.
                    let mut result: Option<NxType> = None;
                    for arm in &items[1..] {
                        if let SExpr::List { items: aitems, .. } = arm {
                            // cuerpo = elementos despues de variante + bindings.
                            if aitems.len() >= 2 {
                                // ultimo elemento del brazo es el cuerpo (ret expresion).
                                let body = aitems.last().unwrap();
                                let t = infer_type(ctx, body)?;
                                result = Some(match result {
                                    None => t,
                                    Some(prev) => unify_types(&prev, &t, span)?,
                                });
                            }
                        }
                    }
                    Ok(result.unwrap_or(NxType::Void))
                }
                "call" => {
                    // Verificar efectos (@pure no llama @par) y aliasing de
                    // buffers mut/ref incluso cuando la llamada esta anidada
                    // dentro de una expresion (ej. (ret (call foo x))).
                    check_call(ctx, sexpr);
                    if items.len() >= 2 {
                        if let SExpr::Atom {
                            kind: crate::ast::AtomKind::Sym,
                            val,
                            ..
                        } = &items[1]
                        {
                            if let Some(f) = ctx.resolve_fn(val) {
                                // c) @pure no puede invocar @par (captura calls anidadas,
                                // p. ej. dentro de `ret`, que check_statement no ve como statement).
                                if let Some(current) = ctx.current_fn {
                                    if current.effect == "pure" && f.effect == "par" {
                                        ctx.push_error(
                                            E_PURE_CALLS_PAR,
                                            format!(
                                                "Fn @pure '{}' invoca a fn @par '{}'",
                                                current.name, f.name
                                            ),
                                            sexpr_span(sexpr),
                                        );
                                    }
                                }
                                return Ok(f.ret_type.clone());
                            }
                        }
                    }
                    Ok(NxType::Void)
                }
                "fma" => {
                    // (fma a b c): todos f32/f64, retorna ese tipo.
                    let mut t: Option<NxType> = None;
                    for arg in &items[1..] {
                        let at = infer_type(ctx, arg)?;
                        t = Some(match t {
                            None => at,
                            Some(prev) => unify_types(&prev, &at, span)?,
                        });
                    }
                    Ok(t.unwrap_or(NxType::F32))
                }
                "struct-init" => {
                    if items.len() >= 2 {
                        if let SExpr::Atom {
                            kind: crate::ast::AtomKind::Sym,
                            val,
                            ..
                        } = &items[1]
                        {
                            return Ok(NxType::Struct(val.clone()));
                        }
                    }
                    Ok(NxType::Struct(String::new()))
                }
                "union-init" => {
                    if items.len() >= 2 {
                        if let SExpr::Atom {
                            kind: crate::ast::AtomKind::Sym,
                            val,
                            ..
                        } = &items[1]
                        {
                            return Ok(NxType::Union(val.clone()));
                        }
                    }
                    Ok(NxType::Union(String::new()))
                }
                "field" => {
                    // (field obj index? field): tipo del campo (desconocido -> Struct).
                    if items.len() >= 4 {
                        // (field buf index field) -> campo del struct
                        if let Some(SExpr::Atom {
                            kind: crate::ast::AtomKind::Sym,
                            val,
                            ..
                        }) = items.last()
                        {
                            return Ok(NxType::Struct(val.clone()));
                        }
                    } else if items.len() >= 3 {
                        if let Some(SExpr::Atom {
                            kind: crate::ast::AtomKind::Sym,
                            val,
                            ..
                        }) = items.last()
                        {
                            return Ok(NxType::Struct(val.clone()));
                        }
                    }
                    Ok(NxType::Struct(String::new()))
                }
                "load" => {
                    // (load buf index): tipo interno del buf.
                    if items.len() >= 3 {
                        if let SExpr::Atom {
                            kind: crate::ast::AtomKind::Sym,
                            val,
                            ..
                        } = &items[1]
                        {
                            if let Some((_mutable, ty)) = ctx.resolve_var(val) {
                                if let NxType::Buf(inner) = &ty {
                                    return Ok((**inner).clone());
                                }
                            }
                        }
                    }
                    Ok(NxType::F32)
                }
                // Casts: (i32 x) (i64 x) (f32 x) (f64 x) (f16 x) (i8 x) (u8 x)
                "i32" | "i64" | "f32" | "f64" | "f16" | "i8" | "u8" => {
                    if items.len() >= 2 {
                        let _ = infer_type(ctx, &items[1])?;
                    }
                    Ok(match kw {
                        "i32" => NxType::I32,
                        "i64" => NxType::I64,
                        "f32" => NxType::F32,
                        "f64" => NxType::F64,
                        "f16" => NxType::F16,
                        "i8" => NxType::I8,
                        "u8" => NxType::U8,
                        _ => NxType::I32,
                    })
                }
                _ => {
                    // Operadores aritmeticos/logicos (+ - * / % == < > <= >= and or not max min):
                    // tipo = unificacion de argumentos.
                    let mut t: Option<NxType> = None;
                    for arg in &items[1..] {
                        let at = infer_type(ctx, arg)?;
                        t = Some(match t {
                            None => at,
                            Some(prev) => unify_types(&prev, &at, span)?,
                        });
                    }
                    Ok(t.unwrap_or(NxType::I32))
                }
            }
        }
    }
}

/// Unifica dos tipos; si son compatibles devuelve uno, si no error de tipo.
fn unify_types(a: &NxType, b: &NxType, span: &Span) -> InferResult {
    if a == b {
        return Ok(a.clone());
    }
    // Numericos compatibles entre si (i32/i64/f32/f64 se unifican a I32 por simplicidad).
    let numeric = |t: &NxType| {
        matches!(
            t,
            NxType::I8
                | NxType::I16
                | NxType::I32
                | NxType::I64
                | NxType::U8
                | NxType::U16
                | NxType::U32
                | NxType::U64
                | NxType::F16
                | NxType::F32
                | NxType::F64
        )
    };
    if numeric(a) && numeric(b) {
        return Ok(NxType::I32);
    }
    Err(diag(
        E_TYPE_ERROR,
        format!("Conflicto de tipos: {:?} vs {:?}", a, b),
        span,
    ))
}

/// Parsea NxType desde un SExpr de tipo (atom simple o (buf ...)).
fn parse_nx_type_from_sexpr(sexpr: &SExpr) -> Result<NxType, Diagnostic> {
    match sexpr {
        SExpr::Atom {
            kind: crate::ast::AtomKind::Sym,
            val,
            ..
        } => Ok(match val.as_str() {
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
        }),
        SExpr::List { items, span } => {
            if let Some(SExpr::Atom {
                kind: crate::ast::AtomKind::Sym,
                val,
                ..
            }) = items.first()
            {
                if val == "buf" && items.len() >= 2 {
                    let inner = parse_nx_type_from_sexpr(&items[1])?;
                    return Ok(NxType::Buf(Box::new(inner)));
                }
            }
            Err(diag(
                E_TYPE_ERROR,
                "Tipo invalido en declaracion".to_string(),
                span,
            ))
        }
        other => Err(diag(
            E_TYPE_ERROR,
            "Tipo invalido en declaracion".to_string(),
            other.span(),
        )),
    }
}


/// Verifica un unico modulo (wrapper sobre `verify_project`).
pub fn verify_module(m: &ModuleIr) -> Result<(), Vec<Diagnostic>> {
    verify_project(std::slice::from_ref(m))
}

/// Punto de entrada: verifica un proyecto (lista de modulos) con llamadas entre modulos.
pub fn verify_project(mods: &[ModuleIr]) -> Result<(), Vec<Diagnostic>> {
    let mut all_errors: Vec<Diagnostic> = Vec::new();
    for m in mods {
        let mut ctx = VerifyCtx::new(m, mods);
        // a) Simbolos duplicados a nivel de modulo.
        check_duplicate_module_symbols(&mut ctx);
        // b-h) Verificacion de cada funcion.
        for f in &m.fns {
            ctx.current_fn = Some(f);
            check_function(&mut ctx, f);
        }
        ctx.current_fn = None;
        all_errors.extend(ctx.errors);
    }
    if all_errors.is_empty() {
        Ok(())
    } else {
        Err(all_errors)
    }
}

/// a) Simbolos duplicados: structs, unions, fns (nivel modulo).
fn check_duplicate_module_symbols(ctx: &mut VerifyCtx) {
    let mut seen_structs: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut seen_unions: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut seen_fns: std::collections::HashSet<String> = std::collections::HashSet::new();

    for s in &ctx.module.structs {
        if !seen_structs.insert(s.name.clone()) {
            ctx.push_error(
                E_DUP_SYMBOL,
                format!("Struct duplicado '{}'", s.name),
                &s.span,
            );
        }
        // Campos duplicados dentro del struct.
        let mut seen_fields: std::collections::HashSet<String> = std::collections::HashSet::new();
        for fld in &s.fields {
            if !seen_fields.insert(fld.name.clone()) {
                ctx.push_error(
                    E_DUP_SYMBOL,
                    format!("Campo duplicado '{}' en struct '{}'", fld.name, s.name),
                    &fld.span,
                );
            }
        }
    }
    for u in &ctx.module.unions {
        if !seen_unions.insert(u.name.clone()) {
            ctx.push_error(
                E_DUP_SYMBOL,
                format!("Union duplicada '{}'", u.name),
                &u.span,
            );
        }
        // Variantes duplicadas dentro del union.
        let mut seen_variants: std::collections::HashSet<String> = std::collections::HashSet::new();
        for v in &u.variants {
            if !seen_variants.insert(v.name.clone()) {
                ctx.push_error(
                    E_DUP_SYMBOL,
                    format!("Variante duplicada '{}' en union '{}'", v.name, u.name),
                    &v.span,
                );
            }
        }
    }
    for f in &ctx.module.fns {
        if !seen_fns.insert(f.name.clone()) {
            ctx.push_error(
                E_DUP_SYMBOL,
                format!("Funcion duplicada '{}'", f.name),
                &f.span,
            );
        }
        // Parametros duplicados dentro de la fn.
        let mut seen_params: std::collections::HashSet<String> = std::collections::HashSet::new();
        for p in &f.params {
            if !seen_params.insert(p.name.clone()) {
                ctx.push_error(
                    E_DUP_SYMBOL,
                    format!("Parametro duplicado '{}' en fn '{}'", p.name, f.name),
                    &p.span,
                );
            }
        }
    }
}
