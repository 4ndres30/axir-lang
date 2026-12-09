#!/usr/bin/env python3
"""
NEX-0 v1.2.1 End-to-End & Adversarial Verification Suite
========================================================
Tests:
  1. MCP JSON-RPC v1.2.1 (14 tools incl. nex0_benchmark_arena + malformed JSON-RPC resilience)
  2. Discrete GPU priority ranking (_gpu_rank: NVIDIA GTX 1650 14 CU > Intel UHD 23 EU)
  3. P0 Anti-Crash Hardening across all 14 tools (wrong types, None, missing paths, empty code, --5, @soa/store guards)
  4. Exact byte-for-byte atomic rollback of nex0_patch (CRLF + UTF-8 preserved) on syntax, arity, type, non-exhaustive match, and missing return
  5. All 5 production kernels compiled + verified freestanding + executed LIVE via ctypes:
     - tributario_sii_clp.nex (SII Ley 21.133 Natural/Jurídica, match->struct, @soa batch, RUT Mod11)
     - clinica_metricas_live.nex (Voz Live <15ms deltas, >=25pp jump, Newton sqrt, Pearson r)
     - dsp_vad_pre.nex (@pure RMS^2 + ZCR, EstadoVad hysteresis state machine)
     - utf8_guardias_clinicas.nex ((buf u8) BOM, CRLF, ⚠ detection, <= 25 words Tarot)
     - biblioteca_vector_rrf.nex (@par filtered cosine + RRF k=60)
  6. nex0_bridges.py v1.2.1 verification:
     - Idempotent registerKoffiStruct / registerKoffiUnion (__nex0KoffiTypes) + @packed (koffi.pack)
     - Automatic `const`, `_Inout_`, and `_Out_` pointer direction qualifiers
     - Rust Tauri v2 FFI + WASM TypeScript loader bridge (u8View, i32View, i64View, f32View, f64View)
"""

import ctypes
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for _d in (ROOT_DIR, SCRIPT_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import nex0_core as nex0
import nex0_bridges
import nex0_opencl_rt as ocl_rt


def rpc(proc, method: str, params=None, req_id: int = None):
    msg = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        msg["id"] = req_id
    if params is not None:
        msg["params"] = params
    proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    if req_id is None:
        return None
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"MCP server exited prematurely. stderr={proc.stderr.read()}")
    return json.loads(line)


def call_tool(proc, req_id: int, name, arguments):
    resp = rpc(proc, "tools/call", {"name": name, "arguments": arguments}, req_id=req_id)
    res = resp["result"]
    text = res["content"][0]["text"]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = text
    return data, res.get("isError", False)


def load_py_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_adversarial_mcp_and_patch_tests(proc, tmp_dir: str) -> int:
    req_id = 100

    # A. Malformed JSON-RPC frames must NEVER crash the STDIO server
    proc.stdin.write("not-json-at-all\n")
    proc.stdin.flush()

    proc.stdin.write("[1, 2, 3]\n")
    proc.stdin.flush()
    err_arr = json.loads(proc.stdout.readline())
    assert err_arr["error"]["code"] == -32700
    err_arr2 = json.loads(proc.stdout.readline())
    assert err_arr2["error"]["code"] == -32600

    proc.stdin.write('{"jsonrpc":"2.0","id":101,"method":"tools/call","params":"not-a-dict"}\n')
    proc.stdin.flush()
    err_params = json.loads(proc.stdout.readline())
    assert err_params["id"] == 101 and err_params["error"]["code"] == -32602

    unk_method = rpc(proc, "nonexistent/method", {}, req_id=102)
    assert unk_method["error"]["code"] == -32601

    ping_ok = rpc(proc, "ping", {}, req_id=103)
    assert ping_ok["result"] == {}
    req_id = 110

    # B. Malformed tool arguments across tools (must return structured JSON with error_code + fix_hint)
    malformed_cases = [
        ("unknown_tool_xyz", {}, "E_UNKNOWN_TOOL"),
        ("nex0_check", "not-an-object", "E_INVALID_ARGS"),
        ("nex0_check", {}, "E_NO_INPUT"),
        ("nex0_check", {"code": "   \n  "}, "E_EMPTY_CODE"),
        ("nex0_check", {"code": 12345}, "E_INVALID_ARGS"),
        ("nex0_check", {"workspace_dir": os.path.join(tmp_dir, "__missing_ws_dir__")}, "E_DIR_NOT_FOUND"),
        ("nex0_check", {"code": "(mod bad_lex (export-fn f @pure () i64 (ret --5)))"}, "E_UNDEFINED_VAR"),
        ("nex0_check", {"code": "(mod bad_store (export-fn f @pure () void (var x i64 0) (store x 0 1)))"}, "E_TYPE_MISMATCH"),
        ("nex0_check", {"code": "(mod bad_soa (struct-soa S (a f32)) (export-fn f @pure ((b ref (buf S))) f32 (ret (load b 0))))"}, "E_SOA_MISUSE"),
        ("nex0_project_map", {"workspace_dir": "", "write_sig_files": False}, "E_INVALID_ARGS"),
        ("nex0_project_map", {"workspace_dir": tmp_dir, "write_sig_files": "not-bool"}, "E_INVALID_ARGS"),
        ("nex0_slice", {"workspace_dir": tmp_dir, "symbol": ""}, "E_INVALID_ARGS"),
        ("nex0_patch", {"workspace_dir": tmp_dir, "symbol": "f", "replacement_code": "   "}, "E_EMPTY_CODE"),
        ("nex0_build_compute", {"output_dir": "", "code": "(mod m)"}, "E_INVALID_ARGS"),
        ("nex0_build_compute", {"output_dir": tmp_dir, "profile": "invalid-prof", "code": "(mod m)"}, "E_INVALID_ARGS"),
        ("nex0_build_compute", {"output_dir": tmp_dir, "lib_name": "../escape", "code": "(mod m)"}, "E_INVALID_ARGS"),
        ("nex0_build_app", {"output_dir": tmp_dir, "file_path": os.path.join(tmp_dir, "no_app.nex")}, "E_FILE_NOT_FOUND"),
        ("nex0_build_app", {"output_dir": tmp_dir, "target": "ios", "code": '(app "T" (ui (col)))'}, "E_INVALID_ARGS"),
        ("nex0_profile", {"script_path": os.path.join(tmp_dir, "no_script.py")}, "E_FILE_NOT_FOUND"),
        ("nex0_benchmark_arena", {"n_docs": -10, "dim": 64}, "E_INVALID_ARGS"),
        ("nex0_benchmark_arena", {"n_docs": True, "dim": 64}, "E_INVALID_ARGS"),
    ]
    for tname, targs, expected_code in malformed_cases:
        req_id += 1
        data, is_err = call_tool(proc, req_id, tname, targs)
        assert is_err, f"Expected isError=True for {tname}({targs}), got {data}"
        assert isinstance(data, dict), f"Expected JSON dict error for {tname}, got {data}"
        assert data.get("error_code") == expected_code, f"Expected {expected_code} for {tname}, got {data}"
        assert isinstance(data.get("fix_hint"), str) and len(data["fix_hint"]) > 5, f"Missing fix_hint in {data}"

    # C. Exact byte-for-byte rollback test (preserving CRLF + UTF-8 accents/symbols)
    with tempfile.TemporaryDirectory(prefix="nex0_rb_bytes_", dir=tmp_dir, ignore_cleanup_errors=True) as rb_ws:
        crlf_mod_bytes = (
            "; Módulo Chiloé con CRLF intencional y símbolo clínico\r\n"
            "(mod mod_rollback @nostd\r\n"
            "  (union Decision (Si i64) (No i64))\r\n"
            "  (export-fn evaluar_dec @pure ((d val Decision)) i64\r\n"
            "    (match d\r\n"
            "      (Si v (ret v))\r\n"
            "      (No _v (ret 0)))))\r\n"
        ).encode("utf-8")
        mod_file = os.path.join(rb_ws, "mod_rollback.nex")
        with open(mod_file, "wb") as bf:
            bf.write(crlf_mod_bytes)
        orig_sha = hashlib.sha256(crlf_mod_bytes).hexdigest()

        rollback_attempts = [
            ("evaluar_dec", "(export-fn evaluar_dec @pure ((d val Decision)) i64 (unclosed", "E_SYNTAX"),
            ("evaluar_dec", "(export-fn evaluar_dec @pure ((d val Decision)) i64 (let x i64) (ret 0))", "E_ARITY_MISMATCH"),
            ("evaluar_dec", "(export-fn evaluar_dec @pure ((d val Decision)) i64 (ret true))", "E_RETURN_TYPE_MISMATCH"),
            ("evaluar_dec", "(export-fn evaluar_dec @pure ((d val Decision)) i64 (match d (Si v (ret v))))", "E_NON_EXHAUSTIVE_MATCH"),
            ("evaluar_dec", "(export-fn evaluar_dec @pure ((d val Decision)) i64 (var tmp i64 0) (match d (Si v (ret v)) (No v (set tmp v))))", "E_MISSING_RETURN"),
            ("evaluar_dec", "(let no_es_fn i64 1)", "E_INVALID_PATCH_FORM"),
        ]
        for sym, bad_code, exp_err in rollback_attempts:
            req_id += 1
            rb_res, is_err = call_tool(proc, req_id, "nex0_patch", {
                "workspace_dir": rb_ws,
                "symbol": sym,
                "replacement_code": bad_code,
            })
            assert is_err and rb_res["status"] == "rolled_back", f"Expected rollback, got {rb_res}"
            assert rb_res["error_code"] == exp_err, f"Expected {exp_err}, got {rb_res}"
            after_bytes = open(mod_file, "rb").read()
            assert after_bytes == crlf_mod_bytes, "Byte-for-byte rollback violated!"
            assert hashlib.sha256(after_bytes).hexdigest() == orig_sha

        # Valid patch after 6 rollbacks must succeed cleanly and write .nex.sig
        req_id += 1
        good_code = "(export-fn evaluar_dec @pure ((d val Decision)) i64 (match d (Si v (ret (* v 2))) (No _v (ret 0))))"
        ok_patch, is_err = call_tool(proc, req_id, "nex0_patch", {
            "workspace_dir": rb_ws,
            "symbol": "evaluar_dec",
            "replacement_code": good_code,
            "write_sig": True,
        })
        assert not is_err and ok_patch["status"] == "ok"
        assert os.path.isfile(mod_file + ".sig")

    # D. Verify @packed struct emits koffi.pack via registerKoffiStruct(..., true)
    pv_pk = nex0.ProjectVerifier()
    pv_pk.load_source("(mod pk @nostd (struct CabeceraBin @packed (tag u8) (ts i64)) (export-fn id_cab @pure ((c val CabeceraBin)) CabeceraBin (ret c)))")
    assert pv_pk.verify_all() == []
    ts_pk = nex0_bridges.emit_ts_koffi_bridge(pv_pk)
    assert "registerKoffiStruct('CabeceraBin', { tag: 'uint8', ts: 'int64' }, true)" in ts_pk

    return req_id


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Unit test: _gpu_rank discrete priority (GTX 1650 14 CU must beat Intel UHD 23 EU)
    intel_uhd = {"name": "Intel(R) UHD Graphics", "vendor": "Intel(R) Corporation", "compute_units": 23, "vram_mb": 6488.0}
    gtx_1650 = {"name": "NVIDIA GeForce GTX 1650", "vendor": "NVIDIA Corporation", "compute_units": 14, "vram_mb": 4095.7}
    assert max([intel_uhd, gtx_1650], key=ocl_rt._gpu_rank)["name"] == "NVIDIA GeForce GTX 1650"

    repo_tmp = os.path.join(os.path.dirname(os.path.dirname(SCRIPT_DIR)), ".cache", "tmp")
    tmp_dir = os.environ.get("NEX0_TMPDIR", repo_tmp if os.path.isdir(os.path.dirname(repo_tmp)) else os.getcwd())
    os.makedirs(tmp_dir, exist_ok=True)
    child_env = {**os.environ, "NEX0_TMPDIR": tmp_dir, "TEMP": tmp_dir, "TMP": tmp_dir, "NO_COLOR": "1"}

    proc = subprocess.Popen(
        [sys.executable, "-I", "-B", "-X", "utf8", os.path.join(ROOT_DIR, "nex0_mcp_server.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=child_env,
    )
    try:
        init = rpc(
            proc,
            "initialize",
            {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "nex0-v12-test", "version": "1.2.1"}},
            req_id=1,
        )
        assert init["result"]["serverInfo"]["version"] == "1.2.1"
        rpc(proc, "notifications/initialized")

        tools = [t["name"] for t in rpc(proc, "tools/list", {}, req_id=2)["result"]["tools"]]
        assert len(tools) == 14 and "nex0_benchmark_arena" in tools, f"Expected 14 tools, got {tools}"

        # Test arena benchmark tool (runs on GPU or gracefully reports cpu_only_host)
        arena_res, is_err = call_tool(proc, 3, "nex0_benchmark_arena", {"n_docs": 1000, "dim": 64})
        assert not is_err and arena_res["status"] in ("ok", "cpu_only_host")

        kernel_files = (
            "tributario_sii_clp.nex",
            "clinica_metricas_live.nex",
            "dsp_vad_pre.nex",
            "utf8_guardias_clinicas.nex",
            "biblioteca_vector_rrf.nex",
        )

        with tempfile.TemporaryDirectory(prefix="nex0_v12_ws_", dir=os.environ.get("NEX0_TMPDIR", tmp_dir), ignore_cleanup_errors=True) as ws:
            kdir = os.path.join(ROOT_DIR, "kernels")
            for kfile in kernel_files:
                shutil.copy(os.path.join(kdir, kfile), os.path.join(ws, kfile))
            out_dir = os.path.join(ws, "dist")

            # 1. Multi-module check + map + freestanding across all 5 production kernels
            chk, is_err = call_tool(proc, 4, "nex0_check", {"workspace_dir": ws})
            assert not is_err and len(chk["modules"]) == 5, f"Check failed: {chk}"

            pmap, is_err = call_tool(proc, 5, "nex0_project_map", {"workspace_dir": ws, "write_sig_files": True})
            assert not is_err and pmap["context_reduction_pct"] > 50.0

            fs, is_err = call_tool(proc, 6, "nex0_check_freestanding", {"workspace_dir": ws})
            assert not is_err and fs["status"] == "ok", f"Freestanding failed: {fs}"

            # 2. Atomic rollback test on EstadoVad union (missing match arm -> rolled_back + byte-for-byte check)
            vad_path = os.path.join(ws, "dsp_vad_pre.nex")
            vad_bytes_before = open(vad_path, "rb").read()
            bad_vad = "(union EstadoVad (Silencio i32) (PreRoll i32) (VozActiva i32) (ColaSilencio i32) (PausaClinica i32))"
            rb, is_err = call_tool(proc, 7, "nex0_patch", {"workspace_dir": ws, "symbol": "EstadoVad", "replacement_code": bad_vad})
            assert is_err and rb["status"] == "rolled_back"
            assert any(d["error_code"] == "E_NON_EXHAUSTIVE_MATCH" for d in rb["diagnostics"])
            assert open(vad_path, "rb").read() == vad_bytes_before

            # 3. Compile unified workspace (all 5 kernels) -> .so/.dll + .cl + .py + .ts + .rs
            comp, is_err = call_tool(proc, 8, "nex0_build_compute", {
                "workspace_dir": ws,
                "output_dir": out_dir,
                "lib_name": "ta_suite_v12",
                "profile": "adaptive",
                "bridges": ["python", "ts", "rust"],
            })
            assert not is_err and comp["status"] == "ok", f"Build compute failed: {comp}"

            # Verify v1.2 TypeScript koffi bridge features (_Inout_, _Out_, const, Vitest idempotency)
            ts_txt = open(comp["ts_bridge_path"], encoding="utf-8").read()
            assert "registerKoffiStruct(" in ts_txt and "registerKoffiUnion(" in ts_txt
            assert "__nex0KoffiTypes" in ts_txt
            assert "_Out_ float* out_scores" in ts_txt
            assert "_Inout_ int64* lote_bruto" in ts_txt
            assert "const uint8* texto" in ts_txt

            # Verify Rust FFI bridge
            rs_txt = open(comp["rust_ffi_path"], encoding="utf-8").read()
            assert "pub union EstadoVadData" in rs_txt and "out_scores: *mut f32" in rs_txt

            # Verify WASM emission + TS loader
            wasm, is_err = call_tool(proc, 9, "nex0_emit_wasm", {
                "workspace_dir": ws,
                "output_dir": out_dir,
                "module_name": "ta_suite_v12",
            })
            # C source + TS bridge are always emitted; wasm_compiled may be False
            # when no emcc/clang WASM toolchain is available (isError: True then).
            assert os.path.exists(wasm["c_wasm_source_path"]) and os.path.exists(wasm["wasm_ts_bridge_path"])
            if not wasm.get("wasm_compiled"):
                assert is_err is True, f"Expected isError=True when wasm_compiled=False, got {wasm}"
            else:
                assert not is_err and os.path.exists(wasm["wasm_path"])
            wasm_ts_txt = open(wasm["wasm_ts_bridge_path"], encoding="utf-8").read()
            assert "i32View:" in wasm_ts_txt and "i64View:" in wasm_ts_txt
            assert "instantiateNex0WasmSync" in wasm_ts_txt

            # 4. LIVE C-ABI execution of all 5 production kernels via ctypes!
            bridge = load_py_module("ta_suite_bridge", comp["python_bridge_path"])
            lib = bridge.load_library(comp["library_path"])

            # 4a. tributario_sii_clp: SII Ley 21.133 + Natural/Jurídica + match->struct + RUT Mod11 + @soa batch
            bhe = lib.calcular_bhe_sii(45000, 1525)
            assert (bhe.bruto, bhe.retencion, bhe.liquido) == (45000, 6863, 38137)

            res_jur = lib.liquidar_bhe_sii(84750, 1525, True)
            assert (res_jur.bruto, res_jur.retencion, res_jur.liquido, res_jur.es_valido) == (100000, 15250, 84750, True)

            cobro = lib.crear_cobro_mp_aprobado(100000)
            bhe_mp = lib.liquidar_estado_mp(cobro, 1525)
            assert (bhe_mp.bruto, bhe_mp.retencion, bhe_mp.liquido) == (100000, 15250, 84750)

            assert lib.calcular_rut_dv_mod11(11111111) == 1
            assert lib.calcular_rut_dv_mod11(12345678) == 5
            assert lib.validar_rut_mod11(17884897, 6) is True
            assert lib.calcular_rut_dv_mod11(0) == -1

            nb = 1024
            brutos = (ctypes.c_int64 * nb)(*([45000] * nb))
            rets = (ctypes.c_int64 * nb)()
            liqs = (ctypes.c_int64 * nb)()
            tot_liq = lib.liquidar_lote_bhe_soa(brutos, rets, liqs, nb, 1525)
            assert tot_liq == 38137 * nb and rets[0] == 6863 and liqs[-1] == 38137

            # 4b. clinica_metricas_live: Voz Live deltas + >=25pp jump + Newton sqrt + Pearson r
            assert abs(lib.raiz_cuadrada_f64(2.0) - (2.0 ** 0.5)) < 1e-12
            med_live = lib.evaluar_medicion_live(25.0, 50.0, 0, True)
            assert med_live.es_valida is True and abs(med_live.delta + 25.0) < 1e-9 and med_live.salto_brusco_25pp is True
            sx = (ctypes.c_double * 4)(10.0, 20.0, 30.0, 40.0)
            sy = (ctypes.c_double * 4)(40.0, 30.0, 20.0, 10.0)
            assert abs(lib.correlacion_pearson_series(sx, sy, 4) + 1.0) < 1e-12

            # 4c. dsp_vad_pre: @pure 480 samples + EstadoVad hysteresis transitions
            frame = (ctypes.c_float * 480)(*([0.5 if i % 2 == 0 else -0.5 for i in range(480)]))
            met = lib.evaluar_trama_vad(frame, 480, ctypes.c_float(0.01))
            assert abs(met.rms_sq - 0.25) < 1e-4 and met.es_silencio_puro == 0 and met.zcr > 0.99

            st = lib.crear_estado_vad_silencio()
            assert st.tag == 0  # Silencio
            st = lib.transicionar_vad(st, ctypes.c_float(0.80), 2, 3)
            assert st.tag == 1  # PreRoll
            st = lib.transicionar_vad(st, ctypes.c_float(0.85), 2, 3)
            assert st.tag == 2  # VozActiva
            st = lib.transicionar_vad(st, ctypes.c_float(0.10), 2, 2)
            assert st.tag == 3  # ColaSilencio
            st = lib.transicionar_vad(st, ctypes.c_float(0.10), 2, 2)
            assert st.tag == 0  # Back to Silencio

            # 4d. utf8_guardias_clinicas: BOM + CRLF + ⚠ + word count
            doc_bad = b"\xef\xbb\xbfLinea uno\r\nAlerta \xe2\x9a\xa0 revisa esto"
            buf_bad = (ctypes.c_uint8 * len(doc_bad)).from_buffer_copy(doc_bad)
            rep_bad = lib.auditar_bytes_utf8(buf_bad, len(doc_bad))
            assert rep_bad.tiene_bom == 1 and rep_bad.lineas_crlf == 1 and rep_bad.alertas_simbolo_warn == 1
            assert lib.es_ficha_exportable(rep_bad) is False

            doc_ok = "Corazón sereno en Chiloé, entrega limpia y clara.".encode("utf-8")
            buf_ok = (ctypes.c_uint8 * len(doc_ok)).from_buffer_copy(doc_ok)
            rep_ok = lib.auditar_bytes_utf8(buf_ok, len(doc_ok))
            assert rep_ok.palabras == 8 and rep_ok.tiene_bom == 0 and rep_ok.alertas_simbolo_warn == 0
            assert rep_ok.excede_tarot_25 == 0 and lib.es_ficha_exportable(rep_ok) is True

            # 4e. biblioteca_vector_rrf: filtered cosine + RRF k=60
            corpus = (ctypes.c_float * 12)(
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.5, 0.5, 0.0, 0.0,
            )
            query = (ctypes.c_float * 4)(0.9, 0.8, 0.0, 0.0)
            areas = (ctypes.c_int32 * 3)(1, 1, 2)
            niveles = (ctypes.c_int32 * 3)(0, 1, 0)
            out_sc = (ctypes.c_float * 3)()
            rc = lib.buscar_coseno_filtrado(corpus, query, areas, niveles, out_sc, 3, 4, 1, 0)
            assert rc == 3 and abs(out_sc[0] - 0.9) < 1e-5 and out_sc[1] < -1.5 and out_sc[2] < -1.5

            rrf = lib.fusionar_rrf_k60(1, 1)
            assert abs(rrf - (2.0 / 61.0)) < 1e-5
            if os.name == "nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)

            # 5. Adversarial STDIO & byte-for-byte rollback suite
            last_req = run_adversarial_mcp_and_patch_tests(proc, tmp_dir)

            summary = {
                "server": init["result"]["serverInfo"],
                "tools_count": len(tools),
                "gpu_rank_discrete_first": "PASS (GTX 1650 > Intel UHD)",
                "context_reduction_pct": pmap["context_reduction_pct"],
                "freestanding_c23_object_bytes": fs["object_bytes"],
                "exhaustive_match_and_byte_exact_rollback": "PASS (6 rollback vectors + CRLF/UTF-8 SHA-256 verified)",
                "adversarial_stdio_hardening_requests": last_req,
                "koffi_v12_qualifiers_packed_and_vitest_idempotency": "PASS (_Out_, _Inout_, const, koffi.pack, __nex0KoffiTypes)",
                "kernels_verified_live": [
                    "tributario_sii_clp (SII Natural/Jurídica + match->struct + Mod11 + @soa)",
                    "clinica_metricas_live (Voz Live deltas + >=25pp + sqrt @nostd + Pearson)",
                    "dsp_vad_pre (@pure 480-sample RMS/ZCR + EstadoVad hysteresis)",
                    "utf8_guardias_clinicas (BOM + CRLF + ⚠ + <=25w)",
                    "biblioteca_vector_rrf (filtered cosine + RRF k=60)",
                ],
                "unified_lib_bytes": comp["library_bytes"],
                "opencl_kernels": len(comp["opencl_kernels"]),
                "arena_bench_status": arena_res["status"],
            }
            print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    run_p0_unit_tests(tmp_dir)


def run_p0_unit_tests(tmp_dir: str) -> None:
    """Pruebas unitarias básicas para los fixes P0 del Bloque 1 (v1.3.0)."""
    # P0-1: @pure no debe invocar @par
    pv = nex0.ProjectVerifier()
    pv.load_source("(mod m (fn g @par ((x val i64)) i64 (ret x)) (fn f @pure ((x val i64)) i64 (ret (call g x))))")
    errs = pv.verify_all()
    assert any(e.code == "E_PURE_CALLS_PAR" for e in errs), f"P0-1 falló: {errs}"

    # P0-2: set sobre var externo dentro de par-for
    pv = nex0.ProjectVerifier()
    pv.load_source("(mod m (fn f @par ((x val i64)) i64 (var acc i64 0) (par-for i 0 10 (set acc 1)) (ret x)))")
    errs = pv.verify_all()
    assert any(e.code == "E_SET_EXTERNAL_IN_PAR_FOR" for e in errs), f"P0-2 falló: {errs}"

    # P0-3: ret/store en preamble de reduce-sum/reduce-max
    pv = nex0.ProjectVerifier()
    pv.load_source("(mod m (fn f @pure ((acc val f64)) f64 (reduce-sum acc i 0 10 (ret 1.0) (* i 2.0))))")
    errs = pv.verify_all()
    assert any(e.code == "E_REDUCE_PREAMBLE_STMT" for e in errs), f"P0-3 falló: {errs}"

    # P0-4: no-aliasing mut + ref/mut del mismo buffer en call
    pv = nex0.ProjectVerifier()
    pv.load_source("(mod m (fn g @pure ((a mut (buf f32)) (b ref (buf f32))) void (store a 0 (f32 1.0))) (fn f @pure ((x mut (buf f32))) void (call g x x)))")
    errs = pv.verify_all()
    assert any(e.code == "E_BUFFER_ALIASING" for e in errs), f"P0-4 falló: {errs}"

    # P0-5: patch_symbol_in_workspace es transaccional: symbol mismatch y kind mismatch
    import tempfile
    with tempfile.TemporaryDirectory(dir=tmp_dir) as d:
        with open(os.path.join(d, "t.nex"), "w", encoding="utf-8") as f:
            f.write("(mod t @nostd (fn foo @pure ((x val i64)) i64 (ret x)))")
        res = nex0.patch_symbol_in_workspace(d, "foo", "(export-fn bar @pure ((x val i64)) i64 (ret x))")
        assert res["status"] == "rolled_back" and res["error_code"] == "E_SYMBOL_MISMATCH", f"P0-5a falló: {res}"
        res2 = nex0.patch_symbol_in_workspace(d, "foo", "(struct foo @packed (a u8))")
        assert res2["status"] == "rolled_back" and res2["error_code"] == "E_INVALID_PATCH_FORM", f"P0-5b falló: {res2}"

    print(json.dumps({"p0_unit_tests": "PASS"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
