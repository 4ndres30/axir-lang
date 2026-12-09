//! # nex0-mcp
//!
//! Minimal Communication Protocol (MCP) primitives para NextZero.
//! Puro Rust, cero dependencias externas, cero Python.
//!
//! Este crate sienta la base de la capa MCP: un parser/serializador JSON
//! estricto y compacto vive en [`json`].

/// Parseo y serializacion JSON.
pub mod json;
