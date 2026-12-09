//! `main.rs` — Punto de entrada STDIO del servidor MCP nex0-mcp.
//! Lee líneas de stdin, las pasa a `McpServer::handle_line` e imprime respuestas.

use std::io::{self, BufRead, Write};

use nex0_mcp::server::McpServer;

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut server = McpServer::new();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    while let Some(Ok(line)) = lines.next() {
        if let Some(response) = server.handle_line(&line) {
            out.write_all(response.as_bytes())?;
            out.write_all(b"\n")?;
            out.flush()?;
        }
    }

    Ok(())
}
