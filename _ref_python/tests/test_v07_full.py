#!/usr/bin/env python3
"""
AXIR v0.7 Full Automated Verification Suite
Tests:
  1. P0 Anti-Crash Hardening: sends `(field s energy)` (the exact bug found by Antigravity)
     + malformed empty lists `()` + syntax errors, confirming MCP server NEVER crashes
     and returns clean JSON diagnostics with `fix_hint`.
  2. Non-exhaustive `match` detection (`E_NON_EXHAUSTIVE_MATCH`).
  3. True `-ffreestanding` bare-metal compilation of `examples/terapeutas_pilot.axir`.
  4. Multi-target bridge emission: `.so`/`.dll` + `*_bridge.py` + `*_bridge.ts` (koffi) + `*_ffi.rs` (Tauri v2).
  5. Live native execution from Python:
     - `calcular_bhe_sii(100000, 1525)` -> bruto=100000, retencion=15250, liquido=84750
     - `contar_palabras_utf8("Arcano mayor en posición central de Chiloé")` -> 7 words
     - `monto_cobrado_estado(crear_pago_aprobado(84750))` -> 84750
"""

import ctypes
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rpc(proc, method: str, params: dict = None, req_id: int = None):
    msg = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        msg["id"] = req_id
    if params is not None:
        msg["params"] = params
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    return None if req_id is None else json.loads(proc.stdout.readline())


def main():
    proc = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "axir_mcp_server.py")],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        init = rpc(proc, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "axir-v07-test", "version": "0.7.0"}}, req_id=1)
        rpc(proc, "notifications/initialized")

        # 1. P0 Anti-Crash Test: exact bug reported by Antigravity `(field s energy)`!
        crash_code = "(mod crash_test @nostd (struct S (energy f32)) (fn f @pure ((s ref (buf S))) f32 (ret (field s energy))))"
        r_crash = rpc(proc, "tools/call", {"name": "axir_check", "arguments": {"code": crash_code}}, req_id=2)
        d_crash = json.loads(r_crash["result"]["content"][0]["text"])
        assert d_crash["status"] == "error" and d_crash["diagnostics"][0]["error_code"] == "E_ARITY_MISMATCH"

        # Also test malformed empty list `()` — server MUST survive!
        r_empty = rpc(proc, "tools/call", {"name": "axir_check", "arguments": {"code": "()"}}, req_id=3)
        d_empty = json.loads(r_empty["result"]["content"][0]["text"])
        assert d_empty["status"] == "error"

        # 2. Non-exhaustive match test
        bad_match = """
        (mod m @nostd
          (union U (A i64) (B i32))
          (fn f @pure ((u val U)) i64
            (match u (A x (ret x)))))
        """
        r_match = rpc(proc, "tools/call", {"name": "axir_check", "arguments": {"code": bad_match}}, req_id=4)
        d_match = json.loads(r_match["result"]["content"][0]["text"])
        assert any(d["error_code"] == "E_NON_EXHAUSTIVE_MATCH" for d in d_match["diagnostics"])

        # 3. Verify & compile `examples/terapeutas_pilot.axir`
        with open(os.path.join(ROOT, "examples", "terapeutas_pilot.axir"), "r", encoding="utf-8") as f:
            pilot_src = f.read()

        fs = json.loads(rpc(proc, "tools/call", {"name": "axir_check_freestanding", "arguments": {"code": pilot_src}}, req_id=5)["result"]["content"][0]["text"])
        assert fs["status"] == "ok"

        out_dir = os.path.join(ROOT, "build_test_v07")
        bld = json.loads(rpc(proc, "tools/call", {
            "name": "axir_build_library",
            "arguments": {"code": pilot_src, "output_dir": out_dir, "lib_name": "terapeutas_pilot", "profile": "adaptive"},
        }, req_id=6)["result"]["content"][0]["text"])
        assert bld["status"] == "ok"
        assert os.path.exists(bld["typescript_bridge_path"])
        assert os.path.exists(bld["rust_ffi_path"])

        # 4. Live execution from Python!
        sys.path.insert(0, out_dir)
        import terapeutas_pilot_bridge as br  # type: ignore
        lib = br.load_library(bld["library_path"])

        liq = lib.calcular_bhe_sii(100000, 1525)
        assert liq.bruto == 100000 and liq.retencion == 15250 and liq.liquido == 84750

        texto = "Arcano mayor en posición central de Chiloé".encode("utf-8")
        buf = (ctypes.c_uint8 * len(texto)).from_buffer_copy(texto)
        wcount = lib.contar_palabras_utf8(buf, len(texto))
        assert wcount == 7, f"Expected 7 words, got {wcount}"

        est = lib.crear_pago_aprobado(84750)
        cobrado = lib.monto_cobrado_estado(est)
        assert cobrado == 84750

        print(json.dumps({
            "server": init["result"]["serverInfo"],
            "p0_anti_crash_field_arity": d_crash["diagnostics"][0]["error_code"],
            "p0_anti_crash_server_survived": True,
            "non_exhaustive_match_caught": True,
            "freestanding_object_bytes": fs["object_bytes"],
            "bridges_generated": {
                "python": os.path.basename(bld["python_bridge_path"]),
                "typescript": os.path.basename(bld["typescript_bridge_path"]),
                "rust": os.path.basename(bld["rust_ffi_path"]),
            },
            "live_pilot_results": {
                "bhe_100k_15_25pct": {"bruto": liq.bruto, "retencion": liq.retencion, "liquido": liq.liquido},
                "utf8_word_count": int(wcount),
                "union_match_cobrado": int(cobrado),
            },
            "all_passed": True,
        }, indent=2))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
