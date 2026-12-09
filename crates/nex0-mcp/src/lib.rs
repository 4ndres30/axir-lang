//! # nex0-mcp
//!
//! Minimal Communication Protocol (MCP) primitives para NextZero.
//! Puro Rust, cero dependencias externas, cero Python.
//!
//! Este crate sienta la base de la capa MCP: un parser/serializador JSON
//! estricto y compacto vive en [`json`].

/// Parseo y serializacion JSON.
pub mod json;

/// Servidor MCP STDIO JSON-RPC 2.0 con 5 herramientas nativas de IA.
pub mod server;
