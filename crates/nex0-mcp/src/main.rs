//! `main.rs` — Punto de entrada STDIO del servidor MCP nex0-mcp.
//! Lee lineas de stdin, las procesa con `McpServer::handle_line` y escribe
//! cada respuesta en stdout. Cero dependencias externas.

use std::io::{self, BufRead, Write};

use nex0_mcp::server::McpServer;

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let mut stdin_locked = stdin.lock();
    let stdout = io::stdout();
    let mut stdout_locked = stdout.lock();

    let mut server = McpServer::new();

    let mut linea = String::new();
    loop {
        linea.clear();
        let leidos = stdin_locked.read_line(&mut linea)?;
        if leidos == 0 {
            break; // EOF
        }

        if let Some(respuesta) = server.handle_line(&linea) {
            writeln!(stdout_locked, "{respuesta}")?;
            stdout_locked.flush()?;
        }
    }

    Ok(())
}
