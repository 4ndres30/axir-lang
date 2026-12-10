//! `server.rs` — Servidor MCP STDIO JSON-RPC 2.0 para nex0-mcp v1.3.0.
//! Puro Rust, cero dependencias externas. Soporta 5 herramientas nativas.

use crate::json::{JsonValue, parse_json, to_compact_json};
use nex0_core::ai_map::{emit_ai_map, patch_symbol_transactional};
use nex0_core::ast::ModuleIr;
use nex0_core::parser::parse_module;
use nex0_core::verifier::verify_module;
use nex0_codegen::abi::emit_abi_json;
use nex0_codegen::c23::emit_c23_module;
use nex0_codegen::opencl::{
    emit_char4_i8_soa_cosine, emit_half4_soa_cosine, emit_float4_soa_cosine,
};
use nex0_opencl::ffi::{OpenClProbe, probe_opencl_headless};
use nex0_opencl::roofline::{
    decide_optimus, HardwareProfile, OptimusDecision, PrecisionProfile, WorkloadDesc,
};
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// Constantes del servidor MCP.
const PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "nex0-mcp";
const SERVER_VERSION: &str = "1.3.1";

/// Perfil de hardware objetivo (TUF F15 i5-10300H + GTX 1650).
const HW: HardwareProfile = HardwareProfile {
    name: "TUF F15 i5-10300H + GTX 1650 (Turing)",
    cpu_cores: 4,
    cpu_avx2_fma: true,
    cpu_ghz: 2.5,
    dgpu_present: true,
    dgpu_vram_bytes: 4 * 1024 * 1024 * 1024,
    dgpu_peak_flops: 3.0e12,
    dgpu_bw_bytes_per_s: 128.0e9,
    pcie_bw_bytes_per_s: 4.1e9,
    d3cold_wake_ms: 250,
    d3cold_wake_j: 5.0,
    igpu_shared_available: true,
};

/// Servidor MCP con estado de solicitudes canceladas.
pub struct McpServer {
    cancelled_ids: HashSet<String>,
}

impl McpServer {
    /// Crea un servidor vacío (sin solicitudes canceladas).
    pub fn new() -> Self {
        Self {
            cancelled_ids: HashSet::new(),
        }
    }

    /// Procesa una línea JSON-RPC 2.0 y devuelve `Some(respuesta)` o `None`
    /// para notificaciones sin respuesta.
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let value = match parse_json(line) {
            Ok(v) => v,
            Err(_) => return Some(json_rpc_error(None, -32700, "Parse error")),
        };

        let method = value.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = value.get("params");
        let id = value.get("id");

        match method {
            "initialize" => {
                Some(json_rpc_ok(id, json_rpc_initialize_result()))
            }
            "notifications/initialized" => None,
            "notifications/cancelled" => {
                let pairs = as_obj_pairs(params);
                for (k, v) in pairs {
                    if k == "requestId" {
                        match v {
                            JsonValue::Str(s) => {
                                self.cancelled_ids.insert(s.to_string());
                            }
                            JsonValue::Int(n) => {
                                self.cancelled_ids.insert(n.to_string());
                            }
                            _ => {}
                        }
                    }
                }
                None
            }
            "tools/list" => Some(json_rpc_ok(id, json_rpc_tools_list())),
            "tools/call" => {
                let start = Instant::now();
                match self.handle_tools_call(params) {
                    Err((code, msg)) => Some(json_rpc_error(id, code, &msg)),
                    Ok((payload, is_error)) => {
                        let elapsed_us = start.elapsed().as_micros() as i64;
                        let result = JsonValue::Obj(vec![
                            (
                                "content".to_string(),
                                JsonValue::Arr(vec![JsonValue::Obj(vec![
                                    ("type".to_string(), JsonValue::Str("text".to_string())),
                                    (
                                        "text".to_string(),
                                        JsonValue::Str(to_compact_json(&payload)),
                                    ),
                                ])]),
                            ),
                            ("isError".to_string(), JsonValue::Bool(is_error)),
                            (
                                "_meta".to_string(),
                                JsonValue::Obj(vec![(
                                    "elapsed_us".to_string(),
                                    JsonValue::Int(elapsed_us),
                                )]),
                            ),
                        ]);
                        Some(json_rpc_ok(id, result))
                    }
                }
            }
            _ => Some(json_rpc_error(id, -32601, "Method not found")),
        }
    }

    /// Ejecuta una herramienta `tools/call` y devuelve `(payload, is_error)`.
    /// Devuelve `Err((code, msg))` para errores de validación de argumentos
    /// (root JSON-RPC error, no envuelto en `result.content`).
    fn handle_tools_call(
        &self,
        params: Option<&JsonValue>,
    ) -> Result<(JsonValue, bool), (i64, String)> {
        let pairs = as_obj_pairs(params);
        let get = |key: &str| pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v);

        let name = match get("name").and_then(|v| v.as_str()) {
            Some(n) => n.to_string(),
            None => return Err((-32602, "Missing 'name'".to_string())),
        };

        let arguments = match get("arguments") {
            Some(JsonValue::Obj(a)) => a.clone(),
            _ => Vec::new(),
        };
        let aget = |key: &str| arguments.iter().find(|(k, _)| k == key).map(|(_, v)| v);

        let (payload, is_error) = match name.as_str() {
            "nex0_boot" => {
                let payload = self.call_nex0_boot();
                (payload, false)
            }
            "nex0_patch_verify_bench" => {
                let path = aget("path").and_then(|v| v.as_str()).ok_or_else(|| {
                    (-32602, "Missing required argument 'path'".to_string())
                })?;
                let symbol = aget("symbol").and_then(|v| v.as_str()).ok_or_else(|| {
                    (-32602, "Missing required argument 'symbol'".to_string())
                })?;
                let replacement = aget("replacement").and_then(|v| v.as_str()).ok_or_else(|| {
                    (-32602, "Missing required argument 'replacement'".to_string())
                })?;
                let payload = self.call_nex0_patch_verify_bench(path, symbol, replacement);
                let ok = payload.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                (payload, !ok)
            }
            "nex0_emit_c23" => {
                let source = aget("source").and_then(|v| v.as_str()).ok_or_else(|| {
                    (-32602, "Missing required argument 'source'".to_string())
                })?;
                let module_name = aget("module_name").and_then(|v| v.as_str()).unwrap_or("mod");
                let nostd = aget("nostd").and_then(|v| v.as_bool()).unwrap_or(false);
                let payload = self.call_nex0_emit_c23(source, module_name, nostd);
                let ok = payload.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                (payload, !ok)
            }
            "nex0_emit_opencl_and_abi" => {
                let source = aget("source").and_then(|v| v.as_str()).ok_or_else(|| {
                    (-32602, "Missing required argument 'source'".to_string())
                })?;
                let module_name = aget("module_name").and_then(|v| v.as_str()).unwrap_or("mod");
                let profile_str = aget("profile").and_then(|v| v.as_str()).unwrap_or("Strict");
                let profile_lower = profile_str.to_ascii_lowercase();
                match profile_lower.as_str() {
                    "strict" | "f32" | "balanced" | "f16" | "fast" | "i8" => {}
                    _ => {
                        return Err((
                            -32602,
                            format!("Invalid profile: {}", profile_str),
                        ))
                    }
                };
                let elements: u64 = match aget("elements") {
                    None => 1024,
                    Some(v) => match v.as_i64() {
                        Some(n) if n >= 0 => u64::try_from(n)
                            .map_err(|_| (-32602, "elements overflow".to_string()))?,
                        _ => return Err((-32602, "Invalid 'elements': expected non-negative integer".to_string())),
                    },
                };
                let dims: usize = match aget("dims") {
                    None => 256,
                    Some(v) => match v.as_i64() {
                        Some(n) if n >= 0 => usize::try_from(n)
                            .map_err(|_| (-32602, "dims overflow".to_string()))?,
                        _ => return Err((-32602, "Invalid 'dims': expected non-negative integer".to_string())),
                    },
                };
                let is_resident = aget("is_resident").and_then(|v| v.as_bool()).unwrap_or(false);
                let dgpu_sleeping = aget("dgpu_sleeping").and_then(|v| v.as_bool()).unwrap_or(false);
                let payload = self.call_nex0_emit_opencl_and_abi(
                    source, module_name, profile_str, elements, dims, is_resident, dgpu_sleeping,
                );
                let ok = payload.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                (payload, !ok)
            }
            "nex0_refresh_ai_map" => {
                let kernels_dir = aget("kernels_dir").and_then(|v| v.as_str()).unwrap_or("kernels");
                let out_path = aget("out_path").and_then(|v| v.as_str()).unwrap_or(".nemo/MAP.sil");
                let payload = self.call_nex0_refresh_ai_map(kernels_dir, out_path);
                let ok = payload.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                (payload, !ok)
            }
            _ => return Err((-32602, format!("Unknown tool: {}", name))),
        };

        Ok((payload, is_error))
    }

    // ----- tools/call handlers -----

    fn call_nex0_boot(&self) -> JsonValue {
        let probe = probe_opencl_headless();
        let probe_str = match probe {
            OpenClProbe::Available => "Available",
            OpenClProbe::Unavailable => "Unavailable",
        };

        let mut map_read = JsonValue::Null;
        let map_path = Path::new(".nemo/MAP.sil");
        if map_path.exists() {
            if let Ok(contents) = fs::read_to_string(map_path) {
                map_read = JsonValue::Str(contents);
            }
        }

        JsonValue::Obj(vec![
            ("version".to_string(), JsonValue::Str(SERVER_VERSION.to_string())),
            ("hardware".to_string(), JsonValue::Str(HW.name.to_string())),
            ("opencl_probe".to_string(), JsonValue::Str(probe_str.to_string())),
            ("map".to_string(), map_read),
        ])
    }

    fn call_nex0_patch_verify_bench(&self, path: &str, symbol: &str, replacement: &str) -> JsonValue {
        match patch_symbol_transactional(Path::new(path), symbol, replacement) {
            Ok(new_hash) => JsonValue::Obj(vec![
                ("ok".to_string(), JsonValue::Bool(true)),
                ("new_hash".to_string(), JsonValue::Str(new_hash)),
            ]),
            Err(diagnostics) => {
                let mut errs = Vec::new();
                for d in diagnostics {
                    errs.push(JsonValue::Obj(vec![
                        ("error_code".to_string(), JsonValue::Str(d.error_code)),
                        ("message".to_string(), JsonValue::Str(d.message)),
                        ("line".to_string(), JsonValue::Int(d.line as i64)),
                        ("col".to_string(), JsonValue::Int(d.col as i64)),
                    ]));
                }
                JsonValue::Obj(vec![
                    ("ok".to_string(), JsonValue::Bool(false)),
                    ("diagnostics".to_string(), JsonValue::Arr(errs)),
                ])
            }
        }
    }

    fn call_nex0_emit_c23(&self, source: &str, module_name: &str, nostd: bool) -> JsonValue {
        match parse_module(source, module_name) {
            Ok(m) => match verify_module(&m) {
                Ok(()) => {
                    let c = emit_c23_module(&m, nostd);
                    JsonValue::Obj(vec![
                        ("ok".to_string(), JsonValue::Bool(true)),
                        ("c23".to_string(), JsonValue::Str(c)),
                    ])
                }
                Err(diagnostics) => self.diagnostics_to_json(diagnostics),
            },
            Err(diagnostic) => self.diagnostic_to_json(diagnostic),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn call_nex0_emit_opencl_and_abi(
        &self,
        source: &str,
        module_name: &str,
        profile: &str,
        elements: u64,
        dims: usize,
        is_resident: bool,
        dgpu_sleeping: bool,
    ) -> JsonValue {
        match parse_module(source, module_name) {
            Ok(m) => match verify_module(&m) {
                Ok(()) => {
                    let dim = dims.max(16);
                    let total_scalars = elements.saturating_mul(dim as u64);
                    let (opencl, precision) = match profile.to_ascii_lowercase().as_str() {
                        "balanced" | "f16" => (
                            emit_half4_soa_cosine(dim, 128, 4),
                            PrecisionProfile::Balanced,
                        ),
                        "fast" | "i8" => (
                            emit_char4_i8_soa_cosine(dim, 128, 4),
                            PrecisionProfile::Fast,
                        ),
                        "strict" | "f32" => (
                            emit_float4_soa_cosine(dim, 128, 4),
                            PrecisionProfile::Strict,
                        ),
                        _ => (
                            emit_float4_soa_cosine(dim, 128, 4),
                            PrecisionProfile::Strict,
                        ),
                    };
                    let abi = emit_abi_json(&m);
                    let wl = WorkloadDesc {
                        elements: total_scalars,
                        dims: dim,
                        precision,
                        is_resident,
                        dgpu_sleeping,
                        flops_per_elem: 2.0,
                    };
                    let (decision, traffic) = decide_optimus(&HW, &wl);
                    let decision_str = match decision {
                        OptimusDecision::CpuAvx2 => "CpuAvx2",
                        OptimusDecision::IgpuShared => "IgpuShared",
                        OptimusDecision::DgpuResident => "DgpuResident",
                        OptimusDecision::DgpuWakeAndRun => "DgpuWakeAndRun",
                    };
                    JsonValue::Obj(vec![
                        ("ok".to_string(), JsonValue::Bool(true)),
                        ("opencl".to_string(), JsonValue::Str(opencl)),
                        ("abi".to_string(), JsonValue::Str(abi)),
                        ("optimus_decision".to_string(), JsonValue::Str(decision_str.to_string())),
                        ("traffic_bytes_vram".to_string(), JsonValue::Int(traffic.bytes_vram as i64)),
                        ("traffic_saved_pct".to_string(), JsonValue::Int(traffic.saved_pct_vs_f32 as i64)),
                    ])
                }
                Err(diagnostics) => self.diagnostics_to_json(diagnostics),
            },
            Err(diagnostic) => self.diagnostic_to_json(diagnostic),
        }
    }

    fn call_nex0_refresh_ai_map(&self, kernels_dir: &str, out_path: &str) -> JsonValue {
        let dir = match fs::read_dir(kernels_dir) {
            Ok(d) => d,
            Err(e) => return json_error_obj(-32603, &format!("No se pudo leer kernels_dir: {}", e)),
        };

        let mut modules: Vec<ModuleIr> = Vec::new();
        let mut entries: Vec<_> = dir.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "nex") {
                if let Ok(src) = fs::read_to_string(&path) {
                    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("mod");
                    if let Ok(m) = parse_module(&src, stem) {
                        modules.push(m);
                    }
                }
            }
        }

        let refs: Vec<&ModuleIr> = modules.iter().collect();
        let map = emit_ai_map(&refs);

        if let Some(parent) = Path::new(out_path).parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = fs::create_dir_all(parent) {
                    return json_error_obj(-32603, &format!("No se pudo crear directorio padre: {}", e));
                }
            }
        }
        let tmp_path = format!("{}.tmp", out_path);
        if let Err(e) = fs::write(&tmp_path, &map) {
            return json_error_obj(-32603, &format!("No se pudo escribir .tmp: {}", e));
        }
        if let Err(e) = fs::rename(&tmp_path, out_path) {
            let _ = fs::remove_file(&tmp_path);
            return json_error_obj(-32603, &format!("No se pudo renombrar: {}", e));
        }

        JsonValue::Obj(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("kernels_parsed".to_string(), JsonValue::Int(modules.len() as i64)),
            ("out_path".to_string(), JsonValue::Str(out_path.to_string())),
        ])
    }

    // ----- helpers JSON -----

    fn diagnostic_to_json(&self, d: nex0_core::ast::Diagnostic) -> JsonValue {
        JsonValue::Obj(vec![
            ("ok".to_string(), JsonValue::Bool(false)),
            ("error_code".to_string(), JsonValue::Str(d.error_code)),
            ("message".to_string(), JsonValue::Str(d.message)),
            ("line".to_string(), JsonValue::Int(d.line as i64)),
            ("col".to_string(), JsonValue::Int(d.col as i64)),
        ])
    }

    fn diagnostics_to_json(&self, diagnostics: Vec<nex0_core::ast::Diagnostic>) -> JsonValue {
        let mut arr = Vec::new();
        for d in diagnostics {
            arr.push(JsonValue::Obj(vec![
                ("error_code".to_string(), JsonValue::Str(d.error_code)),
                ("message".to_string(), JsonValue::Str(d.message)),
                ("line".to_string(), JsonValue::Int(d.line as i64)),
                ("col".to_string(), JsonValue::Int(d.col as i64)),
            ]));
        }
        JsonValue::Obj(vec![
            ("ok".to_string(), JsonValue::Bool(false)),
            ("diagnostics".to_string(), JsonValue::Arr(arr)),
        ])
    }
}

impl Default for McpServer {
    fn default() -> Self {
        Self::new()
    }
}

/// Devuelve `Vec<(String, JsonValue)>` si `v` es un objeto, vacío en otro caso.
fn as_obj_pairs(v: Option<&JsonValue>) -> Vec<(String, JsonValue)> {
    match v {
        Some(JsonValue::Obj(pairs)) => pairs.clone(),
        _ => Vec::new(),
    }
}

/// Construye el objeto de resultado de `initialize`.
fn json_rpc_initialize_result() -> JsonValue {
    JsonValue::Obj(vec![
        ("protocolVersion".to_string(), JsonValue::Str(PROTOCOL_VERSION.to_string())),
        (
            "serverInfo".to_string(),
            JsonValue::Obj(vec![
                ("name".to_string(), JsonValue::Str(SERVER_NAME.to_string())),
                ("version".to_string(), JsonValue::Str(SERVER_VERSION.to_string())),
            ]),
        ),
        (
            "capabilities".to_string(),
            JsonValue::Obj(vec![("tools".to_string(), JsonValue::Obj(vec![]))]),
        ),
    ])
}

/// Construye el array de herramientas para `tools/list`.
fn json_rpc_tools_list() -> JsonValue {
    let tools: Vec<(&str, &str, JsonValue)> = vec![
        (
            "nex0_boot",
            "Reporta version, hardware, sondeo OpenCL y lee .nemo/MAP.sil.",
            JsonValue::Obj(vec![
                ("type".to_string(), JsonValue::Str("object".to_string())),
                (
                    "properties".to_string(),
                    JsonValue::Obj(vec![]),
                ),
                ("required".to_string(), JsonValue::Arr(vec![])),
            ]),
        ),
        (
            "nex0_patch_verify_bench",
            "Parche transaccional de un simbolo y verifica estatica.",
            JsonValue::Obj(vec![
                ("type".to_string(), JsonValue::Str("object".to_string())),
                (
                    "properties".to_string(),
                    JsonValue::Obj(vec![
                        (
                            "path".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                        (
                            "symbol".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                        (
                            "replacement".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                    ]),
                ),
                (
                    "required".to_string(),
                    JsonValue::Arr(vec![
                        JsonValue::Str("path".to_string()),
                        JsonValue::Str("symbol".to_string()),
                        JsonValue::Str("replacement".to_string()),
                    ]),
                ),
            ]),
        ),
        (
            "nex0_emit_c23",
            "Parsea, verifica y emite codigo C23.",
            JsonValue::Obj(vec![
                ("type".to_string(), JsonValue::Str("object".to_string())),
                (
                    "properties".to_string(),
                    JsonValue::Obj(vec![
                        (
                            "source".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                        (
                            "module_name".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                        (
                            "nostd".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("boolean".to_string()),
                            )]),
                        ),
                    ]),
                ),
                (
                    "required".to_string(),
                    JsonValue::Arr(vec![JsonValue::Str("source".to_string())]),
                ),
            ]),
        ),
        (
            "nex0_emit_opencl_and_abi",
            "Emite kernel OpenCL cosine, descriptor ABI y decision Optimus.",
            JsonValue::Obj(vec![
                ("type".to_string(), JsonValue::Str("object".to_string())),
                (
                    "properties".to_string(),
                    JsonValue::Obj(vec![
                        (
                            "source".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                        (
                            "module_name".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                        (
                            "profile".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                        (
                            "elements".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("integer".to_string()),
                            )]),
                        ),
                        (
                            "dims".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("integer".to_string()),
                            )]),
                        ),
                        (
                            "is_resident".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("boolean".to_string()),
                            )]),
                        ),
                        (
                            "dgpu_sleeping".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("boolean".to_string()),
                            )]),
                        ),
                    ]),
                ),
                (
                    "required".to_string(),
                    JsonValue::Arr(vec![JsonValue::Str("source".to_string())]),
                ),
            ]),
        ),
        (
            "nex0_refresh_ai_map",
            "Parsea *.nex en kernels_dir, emite AI map y escribe atomico.",
            JsonValue::Obj(vec![
                ("type".to_string(), JsonValue::Str("object".to_string())),
                (
                    "properties".to_string(),
                    JsonValue::Obj(vec![
                        (
                            "kernels_dir".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                        (
                            "out_path".to_string(),
                            JsonValue::Obj(vec![(
                                "type".to_string(),
                                JsonValue::Str("string".to_string()),
                            )]),
                        ),
                    ]),
                ),
                ("required".to_string(), JsonValue::Arr(vec![])),
            ]),
        ),
    ];
    let mut arr = Vec::new();
    for (name, desc, input_schema) in tools {
        arr.push(JsonValue::Obj(vec![
            ("name".to_string(), JsonValue::Str(name.to_string())),
            ("description".to_string(), JsonValue::Str(desc.to_string())),
            ("inputSchema".to_string(), input_schema),
        ]));
    }
    JsonValue::Obj(vec![("tools".to_string(), JsonValue::Arr(arr))])
}

/// Envuelve un resultado JSON-RPC OK con `id`.
fn json_rpc_ok(id: Option<&JsonValue>, result: JsonValue) -> String {
    let id_val = id.cloned().unwrap_or(JsonValue::Null);
    let obj = JsonValue::Obj(vec![
        ("jsonrpc".to_string(), JsonValue::Str("2.0".to_string())),
        ("id".to_string(), id_val),
        ("result".to_string(), result),
    ]);
    to_compact_json(&obj)
}

/// Envuelve un error JSON-RPC con `id`.
fn json_rpc_error(id: Option<&JsonValue>, code: i64, message: &str) -> String {
    let id_val = id.cloned().unwrap_or(JsonValue::Null);
    let obj = JsonValue::Obj(vec![
        ("jsonrpc".to_string(), JsonValue::Str("2.0".to_string())),
        ("id".to_string(), id_val),
        (
            "error".to_string(),
            JsonValue::Obj(vec![
                ("code".to_string(), JsonValue::Int(code)),
                ("message".to_string(), JsonValue::Str(message.to_string())),
            ]),
        ),
    ]);
    to_compact_json(&obj)
}

/// Construye un objeto JSON de error para `tools/call`.
fn json_error_obj(code: i64, message: &str) -> JsonValue {
    JsonValue::Obj(vec![
        ("ok".to_string(), JsonValue::Bool(false)),
        ("code".to_string(), JsonValue::Int(code)),
        ("message".to_string(), JsonValue::Str(message.to_string())),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_error_32700() {
        let mut s = McpServer::new();
        let resp = s.handle_line("{no valido").unwrap();
        let parsed = parse_json(&resp).unwrap();
        let error = parsed.get("error").unwrap();
        assert_eq!(error.get("code").and_then(|v| v.as_i64()), Some(-32700));
    }

    #[test]
    fn initialize_and_tools_list() {
        let mut s = McpServer::new();
        let init = s
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#)
            .unwrap();
        let init_v = parse_json(&init).unwrap();
        assert_eq!(
            init_v.get("result").and_then(|r| r.get("protocolVersion")).and_then(|v| v.as_str()),
            Some("2024-11-05")
        );
        assert_eq!(
            init_v.get("result").and_then(|r| r.get("serverInfo")).and_then(|r| r.get("name")).and_then(|v| v.as_str()),
            Some("nex0-mcp")
        );

        let list = s.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).unwrap();
        let list_v = parse_json(&list).unwrap();
        let tools = list_v
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(|v| match v {
                JsonValue::Arr(a) => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        let names: Vec<String> = tools
            .iter()
            .filter_map(|t| t.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .collect();
        assert_eq!(names.len(), 5);
        assert!(names.contains(&"nex0_boot".to_string()));
        assert!(names.contains(&"nex0_patch_verify_bench".to_string()));
        assert!(names.contains(&"nex0_emit_c23".to_string()));
        assert!(names.contains(&"nex0_emit_opencl_and_abi".to_string()));
        assert!(names.contains(&"nex0_refresh_ai_map".to_string()));
    }

    #[test]
    fn cancellation_tracked() {
        let mut s = McpServer::new();
        assert!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"req-1"}}"#).is_none());
        assert!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"req-2"}}"#).is_none());
        // Integer requestId also accepted.
        assert!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":42}}"#).is_none());
        assert!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":999}}"#).is_none());
    }

    #[test]
    fn cancelled_integer_request_id_stored_as_string() {
        let mut s = McpServer::new();
        assert!(s
            .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":42}}"#)
            .is_none());
        assert!(s.cancelled_ids.contains("42"));
    }

    #[test]
    fn call_nex0_boot() {
        let mut s = McpServer::new();
        let resp = s
            .handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"nex0_boot","arguments":{}}}"#)
            .unwrap();
        let v = parse_json(&resp).unwrap();
        let result = v.get("result").unwrap();
        let content = result
            .get("content")
            .and_then(|c| match c { JsonValue::Arr(a) => Some(a.clone()), _ => None })
            .unwrap();
        let text = content[0].get("text").and_then(|t| t.as_str()).unwrap();
        let text_v = parse_json(text).unwrap();
        assert_eq!(text_v.get("version").and_then(|v| v.as_str()), Some("1.3.1"));
        assert_eq!(
            text_v.get("hardware").and_then(|v| v.as_str()),
            Some("TUF F15 i5-10300H + GTX 1650 (Turing)")
        );
        assert_eq!(result.get("isError").and_then(|v| v.as_bool()), Some(false));
        assert!(result.get("_meta").and_then(|m| m.get("elapsed_us").and_then(|v| v.as_i64())).is_some());
        assert!(result.get("elapsed_us").is_none());
    }

    #[test]
    fn call_nex0_emit_c23() {
        let mut s = McpServer::new();
        let src = "(mod m @nostd (export-fn foo @pure ((x val i64)) i64 (ret x)))";
        let resp = s
            .handle_line(&format!(
                r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"nex0_emit_c23","arguments":{{"source":"{}","module_name":"m","nostd":true}}}}}}"#,
                src
            ))
            .unwrap();
        let v = parse_json(&resp).unwrap();
        let result = v.get("result").unwrap();
        let content = result
            .get("content")
            .and_then(|c| match c { JsonValue::Arr(a) => Some(a.clone()), _ => None })
            .unwrap();
        let text = content[0].get("text").and_then(|t| t.as_str()).unwrap();
        let text_v = parse_json(text).unwrap();
        assert_eq!(text_v.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert!(
            text_v.get("c23").and_then(|v| v.as_str()).unwrap().contains("static inline")
        );
    }

    #[test]
    fn call_nex0_emit_opencl_and_abi() {
        let mut s = McpServer::new();
        let src = "(mod m @nostd (export-fn cosine @pure ((a ref (buf f32)) (b ref (buf f32)) (out_result mut (buf f32)) (n val i64)) void (ret)))";
        let resp = s
            .handle_line(&format!(
                r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"nex0_emit_opencl_and_abi","arguments":{{"source":"{}","module_name":"m","profile":"Strict","elements":1024,"dims":256,"is_resident":false,"dgpu_sleeping":false}}}}}}"#,
                src
            ))
            .unwrap();
        let v = parse_json(&resp).unwrap();
        let result = v.get("result").unwrap();
        let content = result
            .get("content")
            .and_then(|c| match c { JsonValue::Arr(a) => Some(a.clone()), _ => None })
            .unwrap();
        let text = content[0].get("text").and_then(|t| t.as_str()).unwrap();
        let text_v = parse_json(text).unwrap();
        assert_eq!(text_v.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert!(text_v.get("opencl").and_then(|v| v.as_str()).unwrap().contains("__kernel"));
        assert!(text_v.get("abi").and_then(|v| v.as_str()).unwrap().contains("\"abi\":\"nex0/1.3\""));
        assert_eq!(
            text_v.get("optimus_decision").and_then(|v| v.as_str()),
            Some("IgpuShared")
        );
        assert_eq!(result.get("isError").and_then(|v| v.as_bool()), Some(false));
    }

    #[test]
    fn tools_list_all_have_object_input_schema() {
        let mut s = McpServer::new();
        let list = s
            .handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
            .unwrap();
        let list_v = parse_json(&list).unwrap();
        let tools = list_v
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(|v| match v {
                JsonValue::Arr(a) => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(tools.len(), 5);
        for tool in &tools {
            let schema = tool.get("inputSchema").unwrap();
            assert_eq!(
                schema.get("type").and_then(|v| v.as_str()),
                Some("object"),
                "tool {:?} inputSchema.type must be 'object'",
                tool.get("name").and_then(|v| v.as_str())
            );
        }
    }

    #[test]
    fn tools_call_result_has_meta_elapsed_us() {
        let mut s = McpServer::new();
        let resp = s
            .handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"nex0_boot","arguments":{}}}"#)
            .unwrap();
        let v = parse_json(&resp).unwrap();
        let result = v.get("result").unwrap();
        // _meta.elapsed_us exists.
        assert!(
            result.get("_meta").and_then(|m| m.get("elapsed_us").and_then(|v| v.as_i64())).is_some(),
            "_meta.elapsed_us must be present"
        );
        // Top-level elapsed_us is removed.
        assert!(result.get("elapsed_us").is_none(), "top-level elapsed_us must be absent");
    }

    #[test]
    fn tools_call_negative_elements_and_unknown_tool_return_32602() {
        let mut s = McpServer::new();
        let src = "(mod m @nostd (export-fn foo @pure ((x val i64)) i64 (ret x)))";

        // Negative elements -> root JSON-RPC error code -32602.
        let resp = s
            .handle_line(&format!(
                r#"{{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{{"name":"nex0_emit_opencl_and_abi","arguments":{{"source":"{}","module_name":"m","profile":"strict","elements":-5,"dims":256}}}}}}"#,
                src
            ))
            .unwrap();
        let v = parse_json(&resp).unwrap();
        let error = v.get("error").unwrap();
        assert_eq!(error.get("code").and_then(|c| c.as_i64()), Some(-32602));

        // Unknown tool -> root JSON-RPC error code -32602.
        let resp = s
            .handle_line(r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"nex0_inexistente","arguments":{}}}"#)
            .unwrap();
        let v = parse_json(&resp).unwrap();
        let error = v.get("error").unwrap();
        assert_eq!(error.get("code").and_then(|c| c.as_i64()), Some(-32602));
    }

    #[test]
    fn call_nex0_emit_opencl_and_abi_balanced_traffic() {
        let mut s = McpServer::new();
        let src = "(mod m @nostd (export-fn cosine @pure ((a ref (buf f32)) (b ref (buf f32)) (out_result mut (buf f32)) (n val i64)) void (ret)))";
        let resp = s
            .handle_line(&format!(
                r#"{{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{{"name":"nex0_emit_opencl_and_abi","arguments":{{"source":"{}","module_name":"m","profile":"balanced","elements":30000,"dims":768,"is_resident":true,"dgpu_sleeping":false}}}}}}"#,
                src
            ))
            .unwrap();
        let v = parse_json(&resp).unwrap();
        let result = v.get("result").unwrap();
        let content = result
            .get("content")
            .and_then(|c| match c { JsonValue::Arr(a) => Some(a.clone()), _ => None })
            .unwrap();
        let text = content[0].get("text").and_then(|t| t.as_str()).unwrap();
        let text_v = parse_json(text).unwrap();
        assert_eq!(text_v.get("ok").and_then(|v| v.as_bool()), Some(true));
        // 30_000 * 768 = 23_040_000 scalars; f16 => 2 bytes/elem => 46_080_000 bytes_vram; saved_pct 50.
        assert_eq!(
            text_v.get("traffic_bytes_vram").and_then(|v| v.as_i64()),
            Some(46_080_000)
        );
        assert_eq!(
            text_v.get("traffic_saved_pct").and_then(|v| v.as_i64()),
            Some(50)
        );
    }
}
