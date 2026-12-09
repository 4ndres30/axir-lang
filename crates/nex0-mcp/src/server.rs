//! `server.rs` — Servidor MCP STDIO JSON-RPC 2.0 nativo para NEX-0 v1.3.0.
//! Cero dependencias externas, cero Python, solo stdlib + crates `nex0-*`.
//!
//! Expone 5 herramientas nativas de IA a traves de JSON-RPC 2.0 sobre STDIO:
//! `nex0_boot`, `nex0_patch_verify_bench`, `nex0_emit_c23`,
//! `nex0_emit_opencl_and_abi`, `nex0_refresh_ai_map`.

use crate::json::{parse_json, to_compact_json, JsonValue};
use nex0_codegen::abi::emit_abi_json;
use nex0_codegen::c23::emit_c23_module;
use nex0_codegen::opencl::{
    emit_char4_i8_soa_cosine, emit_half4_soa_cosine, emit_float4_soa_cosine,
};
use nex0_core::ai_map::{emit_ai_map, patch_symbol_transactional};
use nex0_core::parser::parse_module;
use nex0_core::verifier::verify_module;
use nex0_opencl::ffi::probe_opencl_headless;
use nex0_opencl::roofline::{
    decide_optimus, HardwareProfile, OptimusDecision, PrecisionProfile, WorkloadDesc,
};
use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// Tipo de resultado de una herramienta: lista de pares (clave, valor) o
/// mensaje de error en `String`.
pub type ToolResult = Result<Vec<(String, JsonValue)>, String>;

/// Servidor MCP STDIO JSON-RPC 2.0.
///
/// Rastrea los `requestId` de notificaciones `notifications/cancelled` para
/// poder descartar peticiones canceladas.
pub struct McpServer {
    cancelled_ids: HashSet<String>,
}

impl Default for McpServer {
    fn default() -> Self {
        Self::new()
    }
}

impl McpServer {
    /// Crea un servidor sin peticiones canceladas registradas.
    pub fn new() -> Self {
        Self {
            cancelled_ids: HashSet::new(),
        }
    }

    /// Procesa una linea de entrada JSON-RPC y devuelve la respuesta como
    /// `String` compacto, o `None` si es una notificacion sin respuesta.
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let line = line.trim();
        if line.is_empty() {
            return None;
        }

        let value = match parse_json(line) {
            Ok(v) => v,
            Err(_) => return Some(self.error_response(None, -32700, "Parse error")),
        };

        let request_id = value.get("id").and_then(|v| {
            match v {
                JsonValue::Str(s) => Some(JsonValue::Str(s.clone())),
                JsonValue::Int(n) => Some(JsonValue::Int(*n)),
                JsonValue::Null => Some(JsonValue::Null),
                _ => None,
            }
        });
        let method = value.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = value.get("params");

        // Notificaciones: no tienen id (o id nulo) y no esperan respuesta.
        let is_notification = request_id.is_none() || matches!(request_id, Some(JsonValue::Null));

        match method {
            "initialize" => {
                if is_notification {
                    return None;
                }
                Some(self.response(
                    request_id,
                    JsonValue::Obj(vec![
                        (
                            "protocolVersion".to_string(),
                            JsonValue::Str("2024-11-05".to_string()),
                        ),
                        (
                            "serverInfo".to_string(),
                            JsonValue::Obj(vec![
                                ("name".to_string(), JsonValue::Str("nex0-mcp".to_string())),
                                (
                                    "version".to_string(),
                                    JsonValue::Str("1.3.0".to_string()),
                                ),
                            ]),
                        ),
                        (
                            "capabilities".to_string(),
                            JsonValue::Obj(vec![("tools".to_string(), JsonValue::Obj(vec![]))]),
                        ),
                    ]),
                ))
            }
            "notifications/initialized" => None,
            "notifications/cancelled" => {
                if let Some(p) = params {
                    if let Some(request_id_val) = p.get("requestId") {
                        if let JsonValue::Str(s) = request_id_val {
                            self.cancelled_ids.insert(s.clone());
                        } else if let JsonValue::Int(n) = request_id_val {
                            self.cancelled_ids.insert(n.to_string());
                        }
                    }
                }
                None
            }
            "tools/list" => {
                if is_notification {
                    return None;
                }
                // Si el requestId esta cancelado, no ejecutar.
                if let Some(ref rid) = request_id {
                    match rid {
                        JsonValue::Str(s) if self.cancelled_ids.contains(s) => {
                            self.cancelled_ids.remove(s);
                            return Some(self.error_response(request_id, -32800, "Request cancelled"));
                        }
                        JsonValue::Int(n) if self.cancelled_ids.contains(&n.to_string()) => {
                            self.cancelled_ids.remove(&n.to_string());
                            return Some(self.error_response(request_id, -32800, "Request cancelled"));
                        }
                        _ => {}
                    }
                }
                let tools = JsonValue::Arr(vec![
                    self.tool_def("nex0_boot", "Arranque del servidor: perfil OpenCL, mapa IA y kernels .nex."),
                    self.tool_def("nex0_patch_verify_bench", "Parche transaccional de un simbolo y verificacion estatica."),
                    self.tool_def("nex0_emit_c23", "Emite C23 desde un modulo NEX-0 (parse + verificar + generar)."),
                    self.tool_def("nex0_emit_opencl_and_abi", "Emite kernel OpenCL, descriptor .nex.abi.json y decision Optimus."),
                    self.tool_def("nex0_refresh_ai_map", "Lee kernels/*.nex, genera #AXIR-MAP v1 y escribe .nemo/MAP.sil."),
                ]);
                Some(self.response(request_id, JsonValue::Obj(vec![("tools".to_string(), tools)])))
            }
            "tools/call" => {
                if is_notification {
                    return None;
                }
                // Si el requestId esta cancelado, no ejecutar.
                if let Some(ref rid) = request_id {
                    match rid {
                        JsonValue::Str(s) if self.cancelled_ids.contains(s) => {
                            self.cancelled_ids.remove(s);
                            return Some(self.error_response(request_id, -32800, "Request cancelled"));
                        }
                        JsonValue::Int(n) if self.cancelled_ids.contains(&n.to_string()) => {
                            self.cancelled_ids.remove(&n.to_string());
                            return Some(self.error_response(request_id, -32800, "Request cancelled"));
                        }
                        _ => {}
                    }
                }
                Some(self.handle_tools_call(params, request_id))
            }
            _ => {
                if is_notification {
                    return None;
                }
                Some(self.error_response(request_id, -32601, "Method not found"))
            }
        }
    }

    // ---- Herramientas definicion ----

    fn tool_def(&self, name: &str, description: &str) -> JsonValue {
        JsonValue::Obj(vec![
            ("name".to_string(), JsonValue::Str(name.to_string())),
            ("description".to_string(), JsonValue::Str(description.to_string())),
            ("inputSchema".to_string(), JsonValue::Obj(vec![])),
        ])
    }

    // ---- Respuestas JSON-RPC ----

    fn response(&self, id: Option<JsonValue>, result: JsonValue) -> String {
        let mut pairs: Vec<(String, JsonValue)> = Vec::new();
        pairs.push(("jsonrpc".to_string(), JsonValue::Str("2.0".to_string())));
        match id {
            Some(i) => pairs.push(("id".to_string(), i)),
            None => pairs.push(("id".to_string(), JsonValue::Null)),
        }
        pairs.push(("result".to_string(), result));
        to_compact_json(&JsonValue::Obj(pairs))
    }

    fn error_response(&self, id: Option<JsonValue>, code: i64, message: &str) -> String {
        let mut pairs: Vec<(String, JsonValue)> = Vec::new();
        pairs.push(("jsonrpc".to_string(), JsonValue::Str("2.0".to_string())));
        match id {
            Some(i) => pairs.push(("id".to_string(), i)),
            None => pairs.push(("id".to_string(), JsonValue::Null)),
        }
        pairs.push((
            "error".to_string(),
            JsonValue::Obj(vec![
                ("code".to_string(), JsonValue::Int(code)),
                ("message".to_string(), JsonValue::Str(message.to_string())),
            ]),
        ));
        to_compact_json(&JsonValue::Obj(pairs))
    }

    // ---- Despacho de tools/call ----

    fn handle_tools_call(
        &mut self,
        params: Option<&JsonValue>,
        request_id: Option<JsonValue>,
    ) -> String {
        let params = match params {
            Some(JsonValue::Obj(p)) => p,
            _ => return self.error_response(request_id, -32602, "Invalid params"),
        };

        let name = params
            .iter()
            .find(|(k, _)| k == "name")
            .and_then(|(_, v)| v.as_str())
            .unwrap_or("");
        let arguments = params.iter().find(|(k, _)| k == "arguments").map(|(_, v)| v);

        let start = Instant::now();
        let result = match name {
            "nex0_boot" => self.call_nex0_boot(arguments),
            "nex0_patch_verify_bench" => self.call_nex0_patch_verify_bench(arguments),
            "nex0_emit_c23" => self.call_nex0_emit_c23(arguments),
            "nex0_emit_opencl_and_abi" => self.call_nex0_emit_opencl_and_abi(arguments),
            "nex0_refresh_ai_map" => self.call_nex0_refresh_ai_map(arguments),
            _ => {
                return self.error_response(request_id, -32602, "Unknown tool");
            }
        };
        let elapsed_us = start.elapsed().as_micros();

        match result {
            Ok(tool_result) => {
                let mut pairs: Vec<(String, JsonValue)> = Vec::new();
                pairs.push(("elapsed_us".to_string(), JsonValue::Int(elapsed_us as i64)));
                for (k, v) in tool_result {
                    pairs.push((k, v));
                }
                self.response(request_id, JsonValue::Obj(pairs))
            }
            Err(message) => self.error_response(request_id, -32603, &message),
        }
    }

    // ---- 1) nex0_boot ----

    fn call_nex0_boot(&mut self, _arguments: Option<&JsonValue>) -> ToolResult {
        let _hw = HardwareProfile::tuf_f15_i5_gtx1650();
        let _probe = probe_opencl_headless();

        // Leer .nemo/MAP.sil si existe, o generar resumen de kernels/*.nex.
        let map_path = Path::new(".nemo/MAP.sil");
        let summary = if map_path.exists() {
            fs::read_to_string(map_path).unwrap_or_default()
        } else {
            self.generate_ai_map_summary()
        };

        Ok(vec![
            ("hardware".to_string(), JsonValue::Str("TUF F15 i5-10300H + GTX 1650".to_string())),
            ("opencl".to_string(), JsonValue::Str(format!("{:?}", _probe))),
            ("ai_map_summary".to_string(), JsonValue::Str(summary)),
        ])
    }

    fn generate_ai_map_summary(&self) -> String {
        let kernels_dir = Path::new("kernels");
        let mut sources: Vec<String> = Vec::new();
        if let Ok(entries) = fs::read_dir(kernels_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().map_or(false, |e| e == "nex") {
                    if let Ok(src) = fs::read_to_string(&path) {
                        if let Ok(m) = parse_module(&src, path.file_stem().unwrap_or_default().to_string_lossy().as_ref()) {
                            sources.push(format!("M {} uses:{} inv:{}", m.name, m.uses.join(","), m.invariants.len()));
                        }
                    }
                }
            }
        }
        if sources.is_empty() {
            "#AXIR-MAP v1\n".to_string()
        } else {
            format!("#AXIR-MAP v1\n{}", sources.join("\n"))
        }
    }

    // ---- 2) nex0_patch_verify_bench ----

    fn call_nex0_patch_verify_bench(&mut self, arguments: Option<&JsonValue>) -> ToolResult {
        let args = self.require_object(arguments, "nex0_patch_verify_bench")?;
        let path = self.arg_str(args, "path")?;
        let symbol = self.arg_str(args, "symbol")?;
        let new_fn_source = self.arg_str(args, "new_fn_source")?;

        match patch_symbol_transactional(Path::new(&path), &symbol, &new_fn_source) {
            Ok(new_hash) => Ok(vec![
                ("status".to_string(), JsonValue::Str("patched".to_string())),
                ("symbol".to_string(), JsonValue::Str(symbol)),
                ("new_hash".to_string(), JsonValue::Str(new_hash)),
            ]),
            Err(diagnostics) => {
                let diag_json: Vec<JsonValue> = diagnostics
                    .iter()
                    .map(|d| {
                        JsonValue::Obj(vec![
                            ("error_code".to_string(), JsonValue::Str(d.error_code.clone())),
                            ("message".to_string(), JsonValue::Str(d.message.clone())),
                            ("line".to_string(), JsonValue::Int(d.line as i64)),
                            ("col".to_string(), JsonValue::Int(d.col as i64)),
                        ])
                    })
                    .collect();
                Ok(vec![
                    ("status".to_string(), JsonValue::Str("rejected".to_string())),
                    ("diagnostics".to_string(), JsonValue::Arr(diag_json)),
                ])
            }
        }
    }

    // ---- 3) nex0_emit_c23 ----

    fn call_nex0_emit_c23(&mut self, arguments: Option<&JsonValue>) -> ToolResult {
        let args = self.require_object(arguments, "nex0_emit_c23")?;
        let source = self.arg_optional_str(args, "source").unwrap_or_default();
        let path = self.arg_optional_str(args, "path").unwrap_or_default();
        let nostd = self.arg_bool(args, "nostd").unwrap_or(false);

        let src = if !source.is_empty() {
            source
        } else if !path.is_empty() {
            fs::read_to_string(&path).map_err(|e| format!("No se pudo leer {path}: {e}"))?
        } else {
            return Err("Falta 'source' o 'path'".to_string());
        };

        let module_name = if !path.is_empty() {
            Path::new(&path)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        } else {
            "module".to_string()
        };

        let m = parse_module(&src, &module_name).map_err(|e| format!("Parse error: {e:?}"))?;
        verify_module(&m).map_err(|d| format!("Verify error: {:?}", d))?;
        let c23 = emit_c23_module(&m, nostd);

        Ok(vec![
            ("c23".to_string(), JsonValue::Str(c23)),
            ("module".to_string(), JsonValue::Str(module_name)),
            ("nostd".to_string(), JsonValue::Bool(nostd)),
        ])
    }

    // ---- 4) nex0_emit_opencl_and_abi ----

    fn call_nex0_emit_opencl_and_abi(&mut self, arguments: Option<&JsonValue>) -> ToolResult {
        let args = self.require_object(arguments, "nex0_emit_opencl_and_abi")?;
        let source = self.arg_optional_str(args, "source").unwrap_or_default();
        let path = self.arg_optional_str(args, "path").unwrap_or_default();
        let profile_str = self.arg_optional_str(args, "profile").unwrap_or_else(|| "balanced".to_string());
        let elements = self.arg_u64(args, "elements").unwrap_or(1_000_000);
        let dims = self.arg_usize(args, "dims").unwrap_or(1024);
        let is_resident = self.arg_bool(args, "is_resident").unwrap_or(false);
        let dgpu_sleeping = self.arg_bool(args, "dgpu_sleeping").unwrap_or(false);

        let src = if !source.is_empty() {
            source
        } else if !path.is_empty() {
            fs::read_to_string(&path).map_err(|e| format!("No se pudo leer {path}: {e}"))?
        } else {
            return Err("Falta 'source' o 'path'".to_string());
        };

        let module_name = if !path.is_empty() {
            Path::new(&path)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        } else {
            "module".to_string()
        };

        let m = parse_module(&src, &module_name).map_err(|e| format!("Parse error: {e:?}"))?;
        verify_module(&m).map_err(|d| format!("Verify error: {:?}", d))?;

        let profile = match profile_str.as_str() {
            "strict" => PrecisionProfile::Strict,
            "fast" => PrecisionProfile::Fast,
            _ => PrecisionProfile::Balanced,
        };

        // Emitir kernel OpenCL segun precision.
        let opencl_kernel = match profile {
            PrecisionProfile::Strict => emit_float4_soa_cosine(dims, 256, 4),
            PrecisionProfile::Balanced => emit_half4_soa_cosine(dims, 256, 4),
            PrecisionProfile::Fast => emit_char4_i8_soa_cosine(dims, 256, 4),
        };

        // Emitir descriptor ABI.
        let abi_json = emit_abi_json(&m);

        // Decision Optimus.
        let hw = HardwareProfile::tuf_f15_i5_gtx1650();
        let wl = WorkloadDesc {
            elements,
            dims,
            precision: profile,
            is_resident,
            dgpu_sleeping,
            flops_per_elem: 10.0,
        };
        let (decision, _traffic) = decide_optimus(&hw, &wl);
        let decision_str = match decision {
            OptimusDecision::CpuAvx2 => "CpuAvx2",
            OptimusDecision::IgpuShared => "IgpuShared",
            OptimusDecision::DgpuResident => "DgpuResident",
            OptimusDecision::DgpuWakeAndRun => "DgpuWakeAndRun",
        };

        Ok(vec![
            ("opencl_kernel".to_string(), JsonValue::Str(opencl_kernel)),
            ("abi_json".to_string(), JsonValue::Str(abi_json)),
            ("optimus_decision".to_string(), JsonValue::Str(decision_str.to_string())),
            ("profile".to_string(), JsonValue::Str(profile_str)),
            ("elements".to_string(), JsonValue::Int(elements as i64)),
        ])
    }

    // ---- 5) nex0_refresh_ai_map ----

    fn call_nex0_refresh_ai_map(&mut self, _arguments: Option<&JsonValue>) -> ToolResult {
        let kernels_dir = Path::new("kernels");
        let mut modules: Vec<nex0_core::ast::ModuleIr> = Vec::new();
        if let Ok(entries) = fs::read_dir(kernels_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().map_or(false, |e| e == "nex") {
                    if let Ok(src) = fs::read_to_string(&path) {
                        if let Ok(m) = parse_module(&src, path.file_stem().unwrap_or_default().to_string_lossy().as_ref()) {
                            modules.push(m);
                        }
                    }
                }
            }
        }

        let refs: Vec<&nex0_core::ast::ModuleIr> = modules.iter().collect();
        let map = emit_ai_map(&refs);

        let nemo_dir = Path::new(".nemo");
        let _ = fs::create_dir_all(nemo_dir);
        let map_path = nemo_dir.join("MAP.sil");
        fs::write(&map_path, &map).map_err(|e| format!("No se pudo escribir {map_path:?}: {e}"))?;

        Ok(vec![
            ("status".to_string(), JsonValue::Str("refreshed".to_string())),
            ("path".to_string(), JsonValue::Str(map_path.to_string_lossy().to_string())),
            ("modules".to_string(), JsonValue::Int(modules.len() as i64)),
            ("map".to_string(), JsonValue::Str(map)),
        ])
    }

    // ---- Helpers de argumentos ----

    fn require_object<'a>(&self, arguments: Option<&'a JsonValue>, tool: &str) -> Result<&'a [(String, JsonValue)], String> {
        match arguments {
            Some(JsonValue::Obj(p)) => Ok(p),
            _ => Err(format!("Falta 'arguments' objeto para {tool}")),
        }
    }

    fn arg_str<'a>(&self, args: &'a [(String, JsonValue)], key: &str) -> Result<String, String> {
        args.iter()
            .find(|(k, _)| k == key)
            .and_then(|(_, v)| v.as_str().map(|s| s.to_string()))
            .ok_or_else(|| format!("Falta argumento '{key}'"))
    }

    fn arg_optional_str<'a>(&self, args: &'a [(String, JsonValue)], key: &str) -> Option<String> {
        args.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_str().map(|s| s.to_string()))
    }

    fn arg_bool(&self, args: &[(String, JsonValue)], key: &str) -> Option<bool> {
        args.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_bool())
    }

    fn arg_u64(&self, args: &[(String, JsonValue)], key: &str) -> Option<u64> {
        args.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_u64())
    }

    fn arg_usize(&self, args: &[(String, JsonValue)], key: &str) -> Option<usize> {
        self.arg_u64(args, key).map(|n| n as usize)
    }
}

// ============================================================================
// Tests unitarios
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn server() -> McpServer {
        McpServer::new()
    }

    /// -32700 Parse error para JSON invalido.
    #[test]
    fn parse_error_32700() {
        let mut s = server();
        let resp = s.handle_line("{not json").unwrap();
        let v = parse_json(&resp).unwrap();
        assert_eq!(v.get("jsonrpc").and_then(|x| x.as_str()), Some("2.0"));
        let err = v.get("error").unwrap();
        assert_eq!(err.get("code").and_then(|x| x.as_i64()), Some(-32700));
        assert_eq!(err.get("message").and_then(|x| x.as_str()), Some("Parse error"));
    }

    /// initialize + tools/list devuelven los campos esperados y las 5 herramientas.
    #[test]
    fn initialize_and_tools_list() {
        let mut s = server();
        let init = s.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#).unwrap();
        let init_v = parse_json(&init).unwrap();
        let result = init_v.get("result").unwrap();
        assert_eq!(result.get("protocolVersion").and_then(|x| x.as_str()), Some("2024-11-05"));
        let info = result.get("serverInfo").unwrap();
        assert_eq!(info.get("name").and_then(|x| x.as_str()), Some("nex0-mcp"));
        assert_eq!(info.get("version").and_then(|x| x.as_str()), Some("1.3.0"));
        let caps = result.get("capabilities").unwrap();
        assert!(caps.get("tools").is_some());

        let list = s.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).unwrap();
        let list_v = parse_json(&list).unwrap();
        let tools = list_v.get("result").unwrap().get("tools").unwrap();
        match tools {
            JsonValue::Arr(items) => assert_eq!(items.len(), 5, "se esperaban 5 herramientas, se encontraron {}", items.len()),
            _ => panic!("tools no es un arreglo"),
        }
        let names: Vec<&str> = match tools {
            JsonValue::Arr(items) => items.iter().filter_map(|i| i.get("name").and_then(|n| n.as_str())).collect(),
            _ => vec![],
        };
        assert!(names.contains(&"nex0_boot"));
        assert!(names.contains(&"nex0_patch_verify_bench"));
        assert!(names.contains(&"nex0_emit_c23"));
        assert!(names.contains(&"nex0_emit_opencl_and_abi"));
        assert!(names.contains(&"nex0_refresh_ai_map"));
    }

    /// notifications/cancelled registra el requestId y devuelve None.
    #[test]
    fn cancellation_tracked() {
        let mut s = server();
        // Notificacion de cancelacion para id "abc".
        assert!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"abc"}}"#).is_none());
        // Ahora una peticion con id "abc" debe ser rechazada como cancelada.
        let resp = s.handle_line(r#"{"jsonrpc":"2.0","id":"abc","method":"tools/list"}"#).unwrap();
        let v = parse_json(&resp).unwrap();
        assert_eq!(v.get("error").unwrap().get("code").and_then(|x| x.as_i64()), Some(-32800));
    }

    /// nex0_boot y nex0_emit_c23 en tools/call con medicion de elapsed_us.
    #[test]
    fn call_nex0_boot_and_emit_c23() {
        let mut s = server();

        let boot = s.handle_line(r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"nex0_boot","arguments":{}}}"#).unwrap();
        let boot_v = parse_json(&boot).unwrap();
        assert!(boot_v.get("result").is_some(), "nex0_boot fallo: {boot}");
        assert!(boot_v.get("result").unwrap().get("elapsed_us").is_some());

        let c23_src = r#"(mod demo @nostd (export-fn square @pure ((x val f32)) f32 (ret (* x x))))"#;
        let emit = s.handle_line(&format!(
            r#"{{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{{"name":"nex0_emit_c23","arguments":{{"source":"{c23_src}","nostd":true}}}}}}"#
        )).unwrap();
        let emit_v = parse_json(&emit).unwrap();
        let result = emit_v.get("result").unwrap();
        assert!(result.get("c23").and_then(|x| x.as_str()).is_some(), "c23 no emitido: {emit}");
        assert_eq!(result.get("nostd").and_then(|x| x.as_bool()), Some(true));
        assert!(result.get("elapsed_us").is_some());
    }

    /// nex0_emit_opencl_and_abi con decision Optimus y elapsed_us.
    #[test]
    fn call_nex0_emit_opencl_and_abi() {
        let mut s = server();

        let src = r#"(mod demo @nostd (export-fn cosine @par ((a ref (buf f32)) (b ref (buf f32)) (out mut (buf f32)) (n val i64)) void (par-for i 0 n (store out i (* (load a i) (load b i))))))"#;
        let call = format!(
            r#"{{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{{"name":"nex0_emit_opencl_and_abi","arguments":{{"source":"{src}","profile":"balanced","elements":1000,"dims":32,"is_resident":false,"dgpu_sleeping":true}}}}}}"#,
            src = src
        );
        let resp = s.handle_line(&call).unwrap();
        let v = parse_json(&resp).unwrap();
        let result = v.get("result").unwrap();
        assert!(result.get("opencl_kernel").and_then(|x| x.as_str()).is_some());
        assert!(result.get("abi_json").and_then(|x| x.as_str()).is_some());
        assert!(result.get("optimus_decision").and_then(|x| x.as_str()).is_some());
        assert!(result.get("elapsed_us").is_some());
    }
}
