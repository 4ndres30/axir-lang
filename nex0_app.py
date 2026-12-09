#!/usr/bin/env python3
"""
NEX-0 v1.2 — Universal App Compiler (Web/Mobile PWA < 4 KB + Standalone Native C11 Binary)
==========================================================================================
Compiles declarative (app "Title" (state ...) (action ...) (ui ...)) .nex files into:
  - Standalone zero-framework HTML/PWA with CSS custom properties (--nex0-*)
  - Standalone C11 native executable (.exe on Windows / ELF on Linux, zero Python runtime)
  - Hardened bounded subprocess execution (timeout + process-tree teardown + leak-free tempdirs)
"""

from __future__ import annotations

import html
import json
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import nex0_core as core

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))


@dataclass
class AppVar:
    name: str
    ty: str  # i64 | f64 | str | bool
    init: Any


@dataclass
class AppAction:
    name: str
    stmts: List[core.SList]


@dataclass
class AppIR:
    title: str
    state: Dict[str, AppVar] = field(default_factory=dict)
    actions: Dict[str, AppAction] = field(default_factory=dict)
    ui_root: Optional[core.SList] = None

    def to_sig(self) -> str:
        st = " ".join(f"({v.name} {v.ty})" for v in self.state.values())
        ac = " ".join(self.actions.keys())
        return f'(app {json.dumps(self.title)} (state {st}) (actions {ac}))\n'


def verify_app(src: str) -> Tuple[Optional[AppIR], List[Dict[str, Any]]]:
    errs: List[Dict[str, Any]] = []
    try:
        ast = core.parse_sexpr(src)
    except SyntaxError as e:
        return None, [{"error_code": "E_SYNTAX", "message": str(e)}]

    if (
        not isinstance(ast, core.SList)
        or len(ast.items) < 3
        or not isinstance(ast.items[0], core.Atom)
        or ast.items[0].val != "app"
    ):
        return None, [{"error_code": "E_INVALID_APP", "message": 'Expected (app "Title" (state ...) (action ...) (ui ...))'}]

    title = str(ast.items[1].val)
    app = AppIR(title=title)

    for sec in ast.items[2:]:
        if not isinstance(sec, core.SList) or not sec.items or not isinstance(sec.items[0], core.Atom):
            errs.append({"error_code": "E_INVALID_APP_SECTION", "line": getattr(sec, "line", 1), "message": f"Malformed section: {sec}"})
            continue
        head = str(sec.items[0].val)
        if head == "state":
            for vnode in sec.items[1:]:
                if not isinstance(vnode, core.SList) or len(vnode.items) != 4 or str(vnode.items[0].val) != "var":
                    errs.append({"error_code": "E_ARITY_MISMATCH", "line": getattr(vnode, "line", 1), "message": "Use (var <name> <i64|f64|str|bool> <init>)"})
                    continue
                vname, vty, vinit = str(vnode.items[1].val), str(vnode.items[2].val), vnode.items[3].val
                if vty not in ("i64", "f64", "str", "bool"):
                    errs.append({"error_code": "E_INVALID_TYPE", "line": vnode.line, "message": f"Unsupported state var type '{vty}'"})
                    continue
                app.state[vname] = AppVar(vname, vty, vinit)
        elif head == "action":
            if len(sec.items) < 3 or not isinstance(sec.items[1], core.Atom):
                errs.append({"error_code": "E_ARITY_MISMATCH", "line": sec.line, "message": "Use (action <name> (set <var> <expr>)...)"})
                continue
            aname = str(sec.items[1].val)
            stmts = [s for s in sec.items[2:] if isinstance(s, core.SList)]
            app.actions[aname] = AppAction(aname, stmts)
        elif head == "ui":
            if len(sec.items) != 2 or not isinstance(sec.items[1], core.SList):
                errs.append({"error_code": "E_ARITY_MISMATCH", "line": sec.line, "message": "Use (ui (<root_widget> ...))"})
                continue
            app.ui_root = sec.items[1]
        else:
            errs.append({"error_code": "E_UNKNOWN_APP_SECTION", "line": sec.line, "message": f"Unknown app section '{head}'"})

    if app.ui_root is None:
        errs.append({"error_code": "E_MISSING_UI", "message": "App requires a (ui ...) block."})

    return (None, errs) if errs else (app, [])


def _expr_to_js(node: Any, state: Dict[str, AppVar]) -> str:
    if isinstance(node, core.Atom):
        if node.kind == "STRING":
            return json.dumps(node.val)
        if node.kind in ("INT", "FLOAT"):
            return str(node.val)
        s = str(node.val)
        if s in ("true", "false"):
            return s
        return f"S.{core.c_ident(s)}" if s in state else core.c_ident(s)
    if not isinstance(node, core.SList) or not node.items:
        return "0"
    op = str(node.items[0].val)
    if op == "not" and len(node.items) >= 2:
        return f"(!({_expr_to_js(node.items[1], state)}))"
    if op == "and" and len(node.items) >= 3:
        return f"({_expr_to_js(node.items[1], state)} && {_expr_to_js(node.items[2], state)})"
    if op == "or" and len(node.items) >= 3:
        return f"({_expr_to_js(node.items[1], state)} || {_expr_to_js(node.items[2], state)})"
    if op in ("+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=") and len(node.items) >= 3:
        a = _expr_to_js(node.items[1], state)
        b = _expr_to_js(node.items[2], state)
        if op == "/" and all(
            isinstance(x, core.Atom)
            and (x.kind == "INT" or (x.kind == "SYM" and state.get(str(x.val), AppVar("", "f64", 0)).ty == "i64"))
            for x in (node.items[1], node.items[2])
        ):
            return f"Math.trunc(({a}) / ({b}))"
        return f"({a} {op} {b})"
    if op == "if" and len(node.items) >= 4:
        return f"({_expr_to_js(node.items[1], state)} ? {_expr_to_js(node.items[2], state)} : {_expr_to_js(node.items[3], state)})"
    return "0"


def _ui_to_html(node: core.SList) -> str:
    if not isinstance(node, core.SList) or not node.items:
        return ""
    tag = str(node.items[0].val)
    if tag == "col":
        inner = "".join(_ui_to_html(c) for c in node.items[1:] if isinstance(c, core.SList))
        return f'<div class="col">{inner}</div>'
    if tag == "row":
        inner = "".join(_ui_to_html(c) for c in node.items[1:] if isinstance(c, core.SList))
        return f'<div class="row">{inner}</div>'
    if tag == "card":
        inner = "".join(_ui_to_html(c) for c in node.items[1:] if isinstance(c, core.SList))
        return f'<section class="card">{inner}</section>'
    if tag == "title" and len(node.items) >= 2:
        return f'<h1>{html.escape(str(node.items[1].val))}</h1>'
    if tag == "text" and len(node.items) >= 2:
        return f'<p class="muted">{html.escape(str(node.items[1].val))}</p>'
    if tag == "metric" and len(node.items) >= 3:
        lbl = html.escape(str(node.items[1].val))
        var = core.c_ident(str(node.items[2].val))
        return f'<div class="metric"><span>{lbl}</span><strong data-bind="{var}"></strong></div>'
    if tag == "input" and len(node.items) >= 3:
        lbl = html.escape(str(node.items[1].val))
        var = core.c_ident(str(node.items[2].val))
        return f'<label class="fld"><span>{lbl}</span><input data-in="{var}"/></label>'
    if tag == "btn" and len(node.items) >= 3:
        lbl = html.escape(str(node.items[1].val))
        act = core.c_ident(str(node.items[2].val))
        return f'<button type="button" onclick="A.{act}()">{lbl}</button>'
    return ""


def emit_web_app(app: AppIR, out_dir: str, stem: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    init_js = {}
    types_js = {}
    for k, v in app.state.items():
        ck = core.c_ident(k)
        init_js[ck] = (v.init in (True, "true")) if v.ty == "bool" else v.init
        types_js[ck] = v.ty

    act_lines = []
    for aname, act in app.actions.items():
        body = []
        for st in act.stmts:
            if st.items and str(st.items[0].val) == "set" and len(st.items) == 3:
                vk = core.c_ident(str(st.items[1].val))
                expr = _expr_to_js(st.items[2], app.state)
                body.append(f"S.{vk}={expr};")
        act_lines.append(f"{core.c_ident(aname)}(){{{''.join(body)}R();}}")

    body_html = _ui_to_html(app.ui_root) if app.ui_root else ""
    doc = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(app.title)}</title><style>:root{{--nex0-bg:#f4f7fb;--nex0-card:#fff;--nex0-fg:#142033;--nex0-muted:#55657d;--nex0-acc:#0066ff;--nex0-brd:#dce4ef}}*{{box-sizing:border-box;font-family:system-ui,-apple-system,sans-serif}}body{{margin:0;padding:16px;background:var(--nex0-bg);color:var(--nex0-fg)}}.col{{max-width:680px;margin:0 auto;display:flex;flex-direction:column;gap:12px}}.row{{display:flex;flex-wrap:wrap;gap:8px}}.card{{background:var(--nex0-card);border:1px solid var(--nex0-brd);border-radius:12px;padding:14px;display:flex;flex-direction:column;gap:10px}}h1{{margin:0;font-size:1.25rem}}.muted{{margin:0;color:var(--nex0-muted);font-size:.92rem}}.metric{{display:flex;justify-content:space-between;align-items:center;padding:8px 10px;background:var(--nex0-bg);border-radius:8px}}.metric strong{{font-size:1.1rem}}.fld{{display:flex;flex-direction:column;gap:4px;font-size:.88rem}}input{{padding:8px 10px;border:1px solid var(--nex0-brd);border-radius:8px;font-size:.95rem}}button{{flex:1;min-width:110px;padding:10px 12px;border:0;border-radius:8px;background:var(--nex0-acc);color:#fff;font-weight:600;cursor:pointer}}button:active{{opacity:.85}}</style></head><body>{body_html}<script>const S={json.dumps(init_js)},T={json.dumps(types_js)};function R(){{document.querySelectorAll('[data-bind]').forEach(e=>e.textContent=S[e.dataset.bind]);document.querySelectorAll('[data-in]').forEach(e=>{{if(document.activeElement!==e)e.value=S[e.dataset.in]}})}}document.querySelectorAll('[data-in]').forEach(e=>e.addEventListener('input',()=>{{const k=e.dataset.in;S[k]=T[k]==='i64'?parseInt(e.value||'0',10)||0:T[k]==='f64'?parseFloat(e.value||'0')||0:e.value;R()}}));const A={{{','.join(act_lines)}}};R();</script></body></html>"""
    out_path = os.path.join(out_dir, f"{stem}.html")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(doc)
    return out_path


def _expr_to_c(node: Any, state: Dict[str, AppVar]) -> str:
    if isinstance(node, core.Atom):
        if node.kind == "INT":
            return f"((long long){node.val}LL)"
        if node.kind == "FLOAT":
            return repr(node.val)
        if node.kind == "STRING":
            return json.dumps(node.val)
        s = str(node.val)
        if s == "true":
            return "1"
        if s == "false":
            return "0"
        return f"s->{core.c_ident(s)}" if s in state else core.c_ident(s)
    if not isinstance(node, core.SList) or not node.items:
        return "0"
    op = str(node.items[0].val)
    if op == "not" and len(node.items) >= 2:
        return f"(!({_expr_to_c(node.items[1], state)}))"
    if op == "and" and len(node.items) >= 3:
        return f"({_expr_to_c(node.items[1], state)} && {_expr_to_c(node.items[2], state)})"
    if op == "or" and len(node.items) >= 3:
        return f"({_expr_to_c(node.items[1], state)} || {_expr_to_c(node.items[2], state)})"
    if op in ("+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=") and len(node.items) >= 3:
        return f"({_expr_to_c(node.items[1], state)} {op} {_expr_to_c(node.items[2], state)})"
    if op == "if" and len(node.items) >= 4:
        return f"({_expr_to_c(node.items[1], state)} ? {_expr_to_c(node.items[2], state)} : {_expr_to_c(node.items[3], state)})"
    return "0"


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if platform.system() == "Windows":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=3)
    except Exception:
        pass


def _run_compiler_bounded(cmd: List[str], env: Dict[str, str], timeout_sec: float = 30.0) -> Tuple[int, str, str]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if platform.system() == "Windows" else 0
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=creationflags,
    )
    try:
        out, err = proc.communicate(timeout=timeout_sec)
        return proc.returncode, out or "", err or ""
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        return -1, "", f"Compiler timed out after {timeout_sec}s"
    except Exception as exc:
        _kill_process_tree(proc)
        return -1, "", str(exc)
    finally:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


def emit_native_app(app: AppIR, out_dir: str, stem: str, timeout_sec: float = 30.0) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    is_win = platform.system() == "Windows"
    bin_path = os.path.join(out_dir, f"{stem}.exe" if is_win else stem)
    c_lines: List[str] = [
        "/* Generated by NEX-0 v1.2 Universal Native App Compiler (Zero Python Runtime) */",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "",
        "typedef struct {",
    ]
    for k, v in app.state.items():
        ck = core.c_ident(k)
        if v.ty == "i64":
            c_lines.append(f"  long long {ck};")
        elif v.ty == "f64":
            c_lines.append(f"  double {ck};")
        elif v.ty == "bool":
            c_lines.append(f"  int {ck};")
        else:
            c_lines.append(f"  char {ck}[256];")
    c_lines.append("} AppState;")
    c_lines.append("")

    for aname, act in app.actions.items():
        c_lines.append(f"static void act_{core.c_ident(aname)}(AppState* s) {{")
        for st in act.stmts:
            if st.items and str(st.items[0].val) == "set" and len(st.items) == 3:
                vk = str(st.items[1].val)
                if vk in app.state and app.state[vk].ty == "str":
                    c_lines.append(f'  snprintf(s->{core.c_ident(vk)}, 256, "%s", {_expr_to_c(st.items[2], app.state)});')
                else:
                    c_lines.append(f"  s->{core.c_ident(vk)} = {_expr_to_c(st.items[2], app.state)};")
        c_lines.append("}")

    c_lines.extend([
        "",
        "static void render_state(const AppState* s) {",
        f'  printf("\\n=== %s ===\\n", {json.dumps(app.title)});',
    ])
    for k, v in app.state.items():
        ck = core.c_ident(k)
        if v.ty == "i64":
            c_lines.append(f'  printf("  {k}: %lld\\n", s->{ck});')
        elif v.ty == "f64":
            c_lines.append(f'  printf("  {k}: %.4f\\n", s->{ck});')
        elif v.ty == "bool":
            c_lines.append(f'  printf("  {k}: %s\\n", s->{ck} ? "true" : "false");')
        else:
            c_lines.append(f'  printf("  {k}: %s\\n", s->{ck});')
    c_lines.append("}")
    c_lines.append("")
    c_lines.append("int main(int argc, char** argv) {")
    c_lines.append("  AppState s; memset(&s, 0, sizeof(s));")
    for k, v in app.state.items():
        ck = core.c_ident(k)
        if v.ty == "str":
            c_lines.append(f'  snprintf(s.{ck}, 256, "%s", {json.dumps(str(v.init))});')
        elif v.ty == "bool":
            c_lines.append(f"  s.{ck} = {1 if v.init in (True, 'true') else 0};")
        else:
            c_lines.append(f"  s.{ck} = {v.init};")

    c_lines.append('  if (argc > 1 && strcmp(argv[1], "--dump") == 0) { render_state(&s); return 0; }')
    c_lines.append("  char cmd[128];")
    c_lines.append("  for (;;) {")
    c_lines.append("    render_state(&s);")
    act_names = list(app.actions.keys())
    c_lines.append(f'    printf("Acciones [{", ".join(act_names)}] | q=salir > ");')
    c_lines.append("    fflush(stdout);")
    c_lines.append("    if (!fgets(cmd, sizeof(cmd), stdin)) break;")
    c_lines.append('    cmd[strcspn(cmd, "\\r\\n")] = 0;')
    c_lines.append('    if (strcmp(cmd, "q") == 0) break;')
    for aname in act_names:
        c_lines.append(f'    else if (strcmp(cmd, {json.dumps(aname)}) == 0) act_{core.c_ident(aname)}(&s);')
    c_lines.append("  }")
    c_lines.append("  return 0;")
    c_lines.append("}")

    c_src = "\n".join(c_lines) + "\n"
    c_path = os.path.join(out_dir, f"{stem}_native.c")
    with open(c_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(c_src)

    if not shutil.which("gcc"):
        return {"compiled": False, "c_source_path": c_path, "reason": "gcc not found"}

    repo_tmp = os.path.join(_REPO_ROOT, ".cache", "tmp")
    tmp_base = os.environ.get("NEX0_TMPDIR") or os.environ.get("TEMP") or repo_tmp
    os.makedirs(tmp_base, exist_ok=True)

    td_obj = tempfile.TemporaryDirectory(prefix=".nex0_app_", dir=tmp_base, ignore_cleanup_errors=True)
    td = td_obj.name
    try:
        env = {**os.environ, "TEMP": td, "TMP": td, "TMPDIR": td}
        rc, _, stderr_txt = _run_compiler_bounded(
            ["gcc", "-O2", "-s", c_path, "-o", bin_path],
            env=env,
            timeout_sec=timeout_sec,
        )
    finally:
        td_obj.cleanup()
        if os.path.isdir(td):
            shutil.rmtree(td, ignore_errors=True)

    if rc != 0:
        return {"compiled": False, "c_source_path": c_path, "stderr": stderr_txt}
    return {
        "compiled": True,
        "binary_path": bin_path,
        "binary_bytes": os.path.getsize(bin_path),
        "c_source_path": c_path,
    }
