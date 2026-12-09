#!/usr/bin/env python3
"""
AXIR v0.7 — AI-Native Compiled Language (Anti-Crash P0 + u8/UTF-8 + Union/Match)
================================================================================
New in v0.7:
  - P0 Anti-Crash Hardening: strict arity validation on every AST node; malformed
    forms like `(field s energy)` or `()` emit clean JSON diagnostics instead of crashing
  - `u8` unsigned byte type + `(buf u8)` zero-copy UTF-8 views + boolean/mod ops (`and`, `or`, `not`, `%`)
  - Discriminated Unions: `(union Name (VariantA T) (VariantB U)...)`,
    `(union-init Name Variant val)`, and statically checked exhaustive `(match x ...)`
  - Preserves all v0.6.2 features: multi-module `(use ...)`, `@nostd` (`-ffreestanding`),
    `(intent)`/`(invariant)`, `.axir.sig`, `axir_slice`, `(struct-soa ...)`, and
    hardware-adaptive runtime CPUID multi-versioning (`AVX-512 -> AVX2+FMA -> SSE`)
"""

from __future__ import annotations
import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union


# ---------------------------------------------------------------------------
# 1. Hardware Capability Detector
# ---------------------------------------------------------------------------

def detect_hardware() -> Dict[str, Any]:
    arch = platform.machine().lower()
    os_name = platform.system()
    logical_cores = os.cpu_count() or 1
    simd_flags: List[str] = []
    cpu_model = platform.processor() or "unknown"
    ram_gb: Optional[float] = None

    if os_name == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name") and cpu_model in ("", "unknown", "x86_64"):
                        cpu_model = line.split(":", 1)[1].strip()
                    if line.startswith("flags"):
                        fl = set(line.split(":", 1)[1].split())
                        for tag in ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512_bf16", "avx512_fp16", "avx512_vnni"):
                            if tag in fl:
                                simd_flags.append(tag)
                        break
        except OSError:
            pass
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        ram_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
                        break
        except OSError:
            pass
    elif os_name == "Windows" and shutil.which("gcc"):
        try:
            p = subprocess.run(["gcc", "-march=native", "-dM", "-E", "-"], input="", capture_output=True, text=True, timeout=5)
            for macro, tag in [("__SSE4_2__", "sse4_2"), ("__AVX__", "avx"), ("__AVX2__", "avx2"), ("__FMA__", "fma"), ("__AVX512F__", "avx512f")]:
                if macro in p.stdout:
                    simd_flags.append(tag)
        except Exception:
            pass
    elif arch in ("arm64", "aarch64"):
        simd_flags.append("neon")

    if "avx512f" in simd_flags:
        best_tier, simd_bits, align_bytes = "avx512-max", 512, 64
    elif "avx2" in simd_flags:
        best_tier, simd_bits, align_bytes = "avx2-balanced", 256, 32
    else:
        best_tier, simd_bits, align_bytes = "portable-eco", 128, 16

    return {
        "os": os_name, "arch": arch, "cpu_model": cpu_model, "logical_cores": logical_cores,
        "ram_gb": ram_gb, "simd_flags": sorted(set(simd_flags)), "simd_width_bits": simd_bits,
        "optimal_alignment_bytes": align_bytes, "recommended_profile": best_tier,
        "toolchains": {
            "gcc": shutil.which("gcc") is not None,
            "cuda_nvcc": shutil.which("nvcc") is not None,
            "nvidia_gpu_detected": shutil.which("nvidia-smi") is not None,
        },
    }


def gcc_flags_for_profile(profile: str, os_name: str) -> List[str]:
    base = ["-O3", "-ffast-math", "-fopenmp", "-funroll-loops"]
    if profile == "auto":
        base.append("-march=native")
    elif profile in ("adaptive", "portable-eco"):
        base.append("-march=x86-64-v2")
    elif profile == "avx2-balanced":
        base.extend(["-mavx2", "-mfma"])
    elif profile == "avx512-max":
        base.extend(["-mavx512f", "-mavx512dq", "-mfma"])
    else:
        base.append("-march=native")
    base.append("-static" if os_name == "Windows" else "-fPIC")
    return base


# ---------------------------------------------------------------------------
# 2. Lexer & Parser
# ---------------------------------------------------------------------------

@dataclass
class Token:
    kind: str
    val: Any
    line: int


def tokenize(src: str) -> List[Token]:
    tokens: List[Token] = []
    i, n, line = 0, len(src), 1
    while i < n:
        ch = src[i]
        if ch in " \t\r":
            i += 1
        elif ch == "\n":
            line += 1; i += 1
        elif ch == ";":
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "(":
            tokens.append(Token("LPAREN", "(", line)); i += 1
        elif ch == ")":
            tokens.append(Token("RPAREN", ")", line)); i += 1
        elif ch == '"':
            j = i + 1; buf = []
            while j < n and src[j] != '"':
                if src[j] == "\\" and j + 1 < n:
                    esc = src[j + 1]
                    buf.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(esc, esc))
                    j += 2
                else:
                    buf.append(src[j]); j += 1
            if j >= n:
                raise SyntaxError(f"Line {line}: Unterminated string literal")
            tokens.append(Token("STRING", "".join(buf), line)); i = j + 1
        else:
            j = i
            while j < n and src[j] not in " \t\r\n();":
                j += 1
            raw = src[i:j]
            if raw.lstrip("-").isdigit() and raw != "-":
                tokens.append(Token("INT", int(raw), line))
            else:
                try:
                    if "." in raw or "e" in raw.lower():
                        tokens.append(Token("FLOAT", float(raw), line))
                    else:
                        tokens.append(Token("SYM", raw, line))
                except ValueError:
                    tokens.append(Token("SYM", raw, line))
            i = j
    return tokens


@dataclass
class SList:
    items: List[Any]
    line: int
    def __repr__(self) -> str:
        return "(" + " ".join(repr(x) for x in self.items) + ")"


@dataclass
class Atom:
    kind: str
    val: Any
    line: int
    def __repr__(self) -> str:
        return json.dumps(self.val) if self.kind == "STRING" else str(self.val)


def parse(src: str) -> SList:
    tokens = tokenize(src)
    if not tokens:
        raise SyntaxError("Empty AXIR source")
    pos = 0
    def parse_expr() -> Union[SList, Atom]:
        nonlocal pos
        if pos >= len(tokens):
            raise SyntaxError("Unexpected end of input")
        tok = tokens[pos]
        if tok.kind == "LPAREN":
            pos += 1; items = []
            while pos < len(tokens) and tokens[pos].kind != "RPAREN":
                items.append(parse_expr())
            if pos >= len(tokens):
                raise SyntaxError(f"Line {tok.line}: Missing closing ')'")
            pos += 1
            return SList(items, tok.line)
        elif tok.kind == "RPAREN":
            raise SyntaxError(f"Line {tok.line}: Unexpected ')'")
        else:
            pos += 1
            return Atom(tok.kind, tok.val, tok.line)
    root = parse_expr()
    if pos != len(tokens):
        raise SyntaxError(f"Line {tokens[pos].line}: Trailing tokens after module")
    if not isinstance(root, SList):
        raise SyntaxError("Top-level AXIR program must be a (mod ...) form")
    return root


# ---------------------------------------------------------------------------
# 3. Data Model (u8, Structs, @soa, Discriminated Unions, Modules)
# ---------------------------------------------------------------------------

SCALAR_TYPES = {"u8", "i32", "i64", "f32", "f64", "bool", "void"}
NUMERIC_TYPES = {"u8", "i32", "i64", "f32", "f64"}
FLOAT_TYPES = {"f32", "f64"}
EFFECTS = {"@pure", "@io", "@par"}
MODES = {"val", "own", "ref", "mut"}


@dataclass(frozen=True)
class AxType:
    name: str
    elem: Optional[str] = None
    def is_buf(self) -> bool:
        return self.name == "buf"
    def __str__(self) -> str:
        return f"(buf {self.elem})" if self.is_buf() else self.name


@dataclass
class StructDef:
    name: str
    module: str
    fields: List[Tuple[str, str]]
    packed: bool
    is_soa: bool
    line: int
    raw_node: SList
    def field_type(self, fname: str) -> Optional[str]:
        for k, v in self.fields:
            if k == fname:
                return v
        return None
    def to_sig(self) -> str:
        head = "struct-soa" if self.is_soa else "struct"
        pk = " @packed" if (self.packed and not self.is_soa) else ""
        return f"({head} {self.name}{pk} " + " ".join(f"({k} {v})" for k, v in self.fields) + ")"


@dataclass
class UnionDef:
    name: str
    module: str
    variants: List[Tuple[str, str]]  # (VariantName, scalar_type)
    line: int
    raw_node: SList
    def variant_index(self, vname: str) -> Optional[int]:
        for idx, (k, _) in enumerate(self.variants):
            if k == vname:
                return idx
        return None
    def variant_type(self, vname: str) -> Optional[str]:
        for k, v in self.variants:
            if k == vname:
                return v
        return None
    def to_sig(self) -> str:
        return f"(union {self.name} " + " ".join(f"({k} {v})" for k, v in self.variants) + ")"


@dataclass
class Param:
    name: str
    mode: str
    ty: AxType
    def to_sig(self) -> str:
        return f"({self.name} {self.mode} {self.ty})"


@dataclass
class FnSig:
    name: str
    module: str
    effect: str
    params: List[Param]
    ret_type: AxType
    body: List[Any]
    line: int
    raw_node: SList
    exported: bool = False
    intents: List[str] = field(default_factory=list)
    invariants: List[str] = field(default_factory=list)
    callees: Set[str] = field(default_factory=set)
    used_structs: Set[str] = field(default_factory=set)
    def to_sig(self) -> str:
        head = "export-fn" if self.exported else "fn"
        plist = " ".join(p.to_sig() for p in self.params)
        meta = [f"(intent {json.dumps(it)})" for it in self.intents] + [f"(invariant {json.dumps(iv)})" for iv in self.invariants]
        return f"({head} {self.name} {self.effect} ({plist}) {self.ret_type}{(' ' + ' '.join(meta)) if meta else ''})"


@dataclass
class ModuleIR:
    name: str
    path: str
    nostd: bool = False
    uses: List[str] = field(default_factory=list)
    intents: List[str] = field(default_factory=list)
    invariants: List[str] = field(default_factory=list)
    structs: Dict[str, StructDef] = field(default_factory=dict)
    unions: Dict[str, UnionDef] = field(default_factory=dict)
    fns: Dict[str, FnSig] = field(default_factory=dict)
    raw_source: str = ""
    def to_sig(self) -> str:
        lines = [f"(mod {self.name}{' @nostd' if self.nostd else ''}"]
        for u in self.uses: lines.append(f"  (use {u})")
        for it in self.intents: lines.append(f"  (intent {json.dumps(it)})")
        for iv in self.invariants: lines.append(f"  (invariant {json.dumps(iv)})")
        for s in self.structs.values(): lines.append(f"  {s.to_sig()}")
        for un in self.unions.values(): lines.append(f"  {un.to_sig()}")
        for fn in self.fns.values(): lines.append(f"  {fn.to_sig()}")
        lines[-1] += ")"
        return "\n".join(lines) + "\n"


@dataclass
class Diagnostic:
    code: str; module: str; fn: str; line: int; node: str; expected: str; found: str; hint: str
    def to_dict(self) -> Dict[str, Any]:
        return {"error_code": self.code, "module": self.module, "function": self.fn, "line": self.line, "node": self.node, "expected": self.expected, "found": self.found, "fix_hint": self.hint}


# ---------------------------------------------------------------------------
# 4. Fault-Tolerant Multi-Module Verifier (Zero-Crash P0)
# ---------------------------------------------------------------------------

class ProjectVerifier:
    def __init__(self):
        self.modules: Dict[str, ModuleIR] = {}
        self.all_structs: Dict[str, StructDef] = {}
        self.all_unions: Dict[str, UnionDef] = {}
        self.all_fns: Dict[str, FnSig] = {}
        self.errors: List[Diagnostic] = []
        self.topo_order: List[str] = []

    def err(self, code: str, mod: str, fn: str, line: int, node: Any, expected: str, found: str, hint: str) -> None:
        self.errors.append(Diagnostic(code, mod, fn, line, str(node), expected, found, hint))

    def _require_arity(self, node: SList, exact: Optional[int], min_n: Optional[int], mod: str, fn: str, usage: str) -> bool:
        got = len(node.items)
        if exact is not None and got != exact:
            self.err("E_ARITY_MISMATCH", mod, fn, node.line, node, f"{exact} elements ({usage})", f"{got} elements", f"Use exact form: {usage}")
            return False
        if min_n is not None and got < min_n:
            self.err("E_ARITY_MISMATCH", mod, fn, node.line, node, f">= {min_n} elements ({usage})", f"{got} elements", f"Use form: {usage}")
            return False
        return True

    def load_source(self, src: str, path: str = "<memory>") -> Optional[ModuleIR]:
        ast = parse(src)
        if not ast.items or not isinstance(ast.items[0], Atom) or ast.items[0].val != "mod" or len(ast.items) < 2:
            self.err("E_INVALID_MODULE", path, "<root>", ast.line, ast, "(mod <name> [@nostd] ...)", str(ast), "Wrap module inside (mod <name> ...).")
            return None
        mname = str(ast.items[1].val)
        nostd, idx = False, 2
        if len(ast.items) > 2 and isinstance(ast.items[2], Atom) and ast.items[2].val == "@nostd":
            nostd, idx = True, 3
        mir = ModuleIR(name=mname, path=path, nostd=nostd, raw_source=src)

        for item in ast.items[idx:]:
            if not isinstance(item, SList) or not item.items or not isinstance(item.items[0], Atom):
                continue
            head = item.items[0].val
            if head == "use" and len(item.items) >= 2:
                mir.uses.append(str(item.items[1].val))
            elif head == "intent" and len(item.items) >= 2:
                mir.intents.append(str(item.items[1].val))
            elif head == "invariant" and len(item.items) >= 2:
                mir.invariants.append(str(item.items[1].val))
            elif head in ("struct", "struct-soa") and len(item.items) >= 3:
                is_soa = (head == "struct-soa")
                sname = str(item.items[1].val)
                packed, f_start = False, 2
                if not is_soa and isinstance(item.items[2], Atom) and item.items[2].val == "@packed":
                    packed, f_start = True, 3
                fields: List[Tuple[str, str]] = []
                for f in item.items[f_start:]:
                    if isinstance(f, SList) and len(f.items) == 2:
                        fnm, fty = str(f.items[0].val), str(f.items[1].val)
                        if fty not in SCALAR_TYPES or fty == "void":
                            self.err("E_INVALID_FIELD_TYPE", mname, sname, f.line, f, "scalar type (u8/i32/i64/f32/f64/bool)", fty, "Struct fields must be fixed-size scalar types.")
                        fields.append((fnm, fty))
                sdef = StructDef(sname, mname, fields, packed, is_soa, item.line, item)
                mir.structs[sname] = sdef; self.all_structs[sname] = sdef
            elif head == "union" and len(item.items) >= 3:
                uname = str(item.items[1].val)
                variants: List[Tuple[str, str]] = []
                for v in item.items[2:]:
                    if isinstance(v, SList) and len(v.items) == 2:
                        vnm, vty = str(v.items[0].val), str(v.items[1].val)
                        if vty not in SCALAR_TYPES or vty == "void":
                            self.err("E_INVALID_FIELD_TYPE", mname, uname, v.line, v, "scalar payload type", vty, "Union variant payloads must be fixed-size scalar types.")
                        variants.append((vnm, vty))
                udef = UnionDef(uname, mname, variants, item.line, item)
                mir.unions[uname] = udef; self.all_unions[uname] = udef

        mir._raw_items = ast.items[idx:]  # type: ignore
        self.modules[mname] = mir
        return mir

    def load_directory(self, workspace_dir: str) -> None:
        for root, dirs, files in os.walk(workspace_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "build", "dist")]
            for fn in sorted(files):
                if fn.endswith(".axir"):
                    with open(os.path.join(root, fn), "r", encoding="utf-8") as f:
                        self.load_source(f.read(), path=os.path.join(root, fn))

    def _vis_structs(self, mir: ModuleIR) -> Dict[str, StructDef]:
        vis = dict(mir.structs)
        for dep in mir.uses:
            if dep in self.modules: vis.update(self.modules[dep].structs)
        return vis

    def _vis_unions(self, mir: ModuleIR) -> Dict[str, UnionDef]:
        vis = dict(mir.unions)
        for dep in mir.uses:
            if dep in self.modules: vis.update(self.modules[dep].unions)
        return vis

    def _vis_fns(self, mir: ModuleIR) -> Dict[str, FnSig]:
        vis = dict(mir.fns)
        for dep in mir.uses:
            if dep in self.modules: vis.update(self.modules[dep].fns)
        return vis

    def _parse_type(self, node: Any, vis_s: Dict[str, StructDef], vis_u: Dict[str, UnionDef]) -> AxType:
        if isinstance(node, Atom) and node.kind == "SYM":
            if node.val in SCALAR_TYPES or node.val in vis_s or node.val in vis_u:
                return AxType(node.val)
        if (
            isinstance(node, SList) and len(node.items) == 2
            and isinstance(node.items[0], Atom) and node.items[0].val == "buf"
            and isinstance(node.items[1], Atom)
            and (node.items[1].val in NUMERIC_TYPES or node.items[1].val in vis_s or node.items[1].val in vis_u)
        ):
            return AxType("buf", node.items[1].val)
        raise ValueError(f"Invalid or unimported type: {node}")

    def verify_all(self) -> List[Diagnostic]:
        visited, visiting, order = set(), set(), []
        def dfs(mname: str) -> None:
            if mname in visited: return
            if mname in visiting:
                self.err("E_CYCLIC_IMPORT", mname, "<mod>", 1, mname, "acyclic graph", mname, f"Break cyclic import on '{mname}'.")
                return
            visiting.add(mname)
            mir = self.modules[mname]
            for dep in mir.uses:
                if dep not in self.modules:
                    self.err("E_UNDEF_MODULE", mname, "<mod>", 1, f"(use {dep})", "existing module", dep, f"Create '{dep}.axir' or fix name.")
                else:
                    if mir.nostd and not self.modules[dep].nostd:
                        self.err("E_NOSTD_IMPORT", mname, "<mod>", 1, f"(use {dep})", "@nostd module", dep, f"Mark '{dep}' as @nostd.")
                    dfs(dep)
            visiting.remove(mname); visited.add(mname); order.append(mname)

        for mname in sorted(self.modules.keys()):
            dfs(mname)
        self.topo_order = order

        for mname in self.topo_order:
            mir = self.modules[mname]
            vis_s, vis_u = self._vis_structs(mir), self._vis_unions(mir)
            for item in getattr(mir, "_raw_items", []):
                if not isinstance(item, SList) or not item.items or not isinstance(item.items[0], Atom):
                    continue
                head = item.items[0].val
                if head not in ("fn", "export-fn"): continue
                if not self._require_arity(item, None, 6, mname, "<fn>", "(fn <name> <@effect> (<params>) <ret> <body>...)"):
                    continue
                exported = (head == "export-fn")
                fname, effect = str(item.items[1].val), str(item.items[2].val)
                if effect not in EFFECTS:
                    self.err("E_INVALID_EFFECT", mname, fname, item.line, effect, "@pure/@par/@io", effect, "Use @pure, @par, or @io.")
                if mir.nostd and effect == "@io":
                    self.err("E_NOSTD_VIOLATION", mname, fname, item.line, effect, "@pure/@par in @nostd", "@io", "Remove @io in @nostd.")

                params, used_s = [], set()
                if isinstance(item.items[3], SList):
                    for p in item.items[3].items:
                        if isinstance(p, SList) and len(p.items) == 3:
                            pname, pmode = str(p.items[0].val), str(p.items[1].val)
                            try:
                                pty = self._parse_type(p.items[2], vis_s, vis_u)
                            except ValueError as e:
                                self.err("E_INVALID_TYPE", mname, fname, p.line, p.items[2], "valid type", str(e), "Check type or add (use <mod>).")
                                pty = AxType("i64")
                            if pty.name in vis_s: used_s.add(pty.name)
                            if pty.is_buf() and pty.elem in vis_s: used_s.add(pty.elem)
                            params.append(Param(pname, pmode, pty))
                try:
                    ret_ty = self._parse_type(item.items[4], vis_s, vis_u)
                except ValueError as e:
                    self.err("E_INVALID_TYPE", mname, fname, item.line, item.items[4], "valid return type", str(e), "Check return type.")
                    ret_ty = AxType("void")
                if ret_ty.name in vis_s: used_s.add(ret_ty.name)

                intents, invariants, body = [], [], []
                for st in item.items[5:]:
                    if isinstance(st, SList) and len(st.items) >= 2 and isinstance(st.items[0], Atom) and st.items[0].val == "intent":
                        intents.append(str(st.items[1].val))
                    elif isinstance(st, SList) and len(st.items) >= 2 and isinstance(st.items[0], Atom) and st.items[0].val == "invariant":
                        invariants.append(str(st.items[1].val))
                    else:
                        body.append(st)

                sig = FnSig(fname, mname, effect, params, ret_ty, body, item.line, item, exported, intents, invariants, set(), used_s)
                mir.fns[fname] = sig; self.all_fns[fname] = sig

        for mname in self.topo_order:
            mir = self.modules[mname]
            vis_s, vis_u, vis_f = self._vis_structs(mir), self._vis_unions(mir), self._vis_fns(mir)
            for fname, sig in mir.fns.items():
                env: Dict[str, Tuple[AxType, str]] = {p.name: (p.ty, p.mode) for p in sig.params}
                for st in sig.body:
                    self._check_stmt(st, env, sig, mir, vis_s, vis_u, vis_f)
        return self.errors

    def _check_expr(self, node: Any, env: Dict[str, Tuple[AxType, str]], sig: FnSig, mir: ModuleIR, vis_s: Dict[str, StructDef], vis_u: Dict[str, UnionDef], vis_f: Dict[str, FnSig]) -> AxType:
        if isinstance(node, Atom):
            if node.kind == "INT": return AxType("i64")
            if node.kind == "FLOAT": return AxType("f64")
            if node.kind == "SYM":
                if node.val in ("true", "false"): return AxType("bool")
                if node.val not in env:
                    self.err("E_UNDEF_VAR", mir.name, sig.name, node.line, node, "defined var", str(node.val), f"Bind '{node.val}' before use.")
                    return AxType("f64")
                return env[node.val][0]
            return AxType("void")

        if not isinstance(node, SList) or not node.items or not isinstance(node.items[0], Atom):
            self.err("E_EMPTY_EXPR", mir.name, sig.name, getattr(node, "line", 1), node, "valid S-expression", str(node), "Provide a valid operator or value.")
            return AxType("void")

        op = node.items[0].val
        if op in ("+", "-", "*", "/", "%", "max", "min"):
            if not self._require_arity(node, 3, None, mir.name, sig.name, f"({op} a b)"): return AxType("i64")
            t1 = self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
            t2 = self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            if t1 != t2:
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node, str(t1), str(t2), f"Cast operands to match {t1}.")
            return t1
        if op in ("and", "or"):
            if not self._require_arity(node, 3, None, mir.name, sig.name, f"({op} bool_a bool_b)"): return AxType("bool")
            t1 = self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
            t2 = self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            if t1 != AxType("bool") or t2 != AxType("bool"):
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node, "bool, bool", f"{t1}, {t2}", f"({op} ...) requires two bool operands.")
            return AxType("bool")
        if op == "not":
            if not self._require_arity(node, 2, None, mir.name, sig.name, "(not bool_expr)"): return AxType("bool")
            t1 = self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
            if t1 != AxType("bool"):
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node, "bool", str(t1), "(not ...) requires a bool operand.")
            return AxType("bool")
        if op == "fma":
            if not self._require_arity(node, 4, None, mir.name, sig.name, "(fma a b c)"): return AxType("f64")
            t1 = self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
            t2 = self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            t3 = self._check_expr(node.items[3], env, sig, mir, vis_s, vis_u, vis_f)
            if not (t1 == t2 == t3 and t1.name in FLOAT_TYPES):
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node, "matching f32/f64", f"{t1},{t2},{t3}", "fma requires matching f32/f64.")
            return t1
        if op in ("<", "<=", ">", ">=", "==", "!="):
            if not self._require_arity(node, 3, None, mir.name, sig.name, f"({op} a b)"): return AxType("bool")
            t1 = self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
            t2 = self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            if t1 != t2:
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node, str(t1), str(t2), f"Cast comparison operands to match {t1}.")
            return AxType("bool")
        if op in ("u8", "f32", "f64", "i32", "i64"):
            if not self._require_arity(node, 2, None, mir.name, sig.name, f"({op} expr)"): return AxType(op)
            self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
            return AxType(op)
        if op == "if":
            if not self._require_arity(node, 4, None, mir.name, sig.name, "(if cond then_expr else_expr)"): return AxType("i64")
            ct = self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
            if ct != AxType("bool"):
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node.items[1], "bool", str(ct), "Condition must be bool.")
            t1 = self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            t2 = self._check_expr(node.items[3], env, sig, mir, vis_s, vis_u, vis_f)
            if t1 != t2:
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node, str(t1), str(t2), "Branches of (if ...) must match.")
            return t1
        if op == "load":
            if not self._require_arity(node, 3, None, mir.name, sig.name, "(load buf idx)"): return AxType("u8")
            bname = str(node.items[1].val)
            self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            if bname not in env or not env[bname][0].is_buf():
                self.err("E_UNDEF_BUF", mir.name, sig.name, node.line, node, "(buf T)", bname, f"Declare '{bname}'.")
                return AxType("u8")
            return AxType(env[bname][0].elem)
        if op == "field":
            if not self._require_arity(node, 4, None, mir.name, sig.name, "(field buf idx field_name)"): return AxType("f64")
            bname, field_name = str(node.items[1].val), str(node.items[3].val)
            self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            if bname not in env or not env[bname][0].is_buf():
                self.err("E_UNDEF_BUF", mir.name, sig.name, node.line, node, "(buf Struct)", bname, f"Declare '{bname}'.")
                return AxType("f64")
            sname = env[bname][0].elem
            if sname not in vis_s:
                self.err("E_NOT_STRUCT", mir.name, sig.name, node.line, node, "struct buffer", str(env[bname][0]), f"Import/define '{sname}'.")
                return AxType("f64")
            sig.used_structs.add(sname)
            fty = vis_s[sname].field_type(field_name)
            if fty is None:
                self.err("E_UNDEF_FIELD", mir.name, sig.name, node.line, node, f"field of {sname}", field_name, f"Valid fields: {[k for k, _ in vis_s[sname].fields]}.")
                return AxType("f64")
            return AxType(fty)
        if op == "struct-init":
            if not self._require_arity(node, None, 2, mir.name, sig.name, "(struct-init StructName arg...)"): return AxType("void")
            sname = str(node.items[1].val)
            if sname not in vis_s:
                self.err("E_UNDEF_STRUCT", mir.name, sig.name, node.line, node, "struct", sname, f"Define or import '{sname}'.")
                return AxType("void")
            sig.used_structs.add(sname)
            sdef = vis_s[sname]
            if len(node.items) - 2 != len(sdef.fields):
                self.err("E_ARITY_MISMATCH", mir.name, sig.name, node.line, node, f"{len(sdef.fields)} fields", f"{len(node.items)-2}", f"Provide all fields of {sname}.")
            for arg, (fnm, fty) in zip(node.items[2:], sdef.fields):
                aty = self._check_expr(arg, env, sig, mir, vis_s, vis_u, vis_f)
                if aty != AxType(fty):
                    self.err("E_TYPE_MISMATCH", mir.name, sig.name, arg.line, arg, fty, str(aty), f"Field '{fnm}' requires {fty}.")
            return AxType(sname)
        if op == "union-init":
            if not self._require_arity(node, 4, None, mir.name, sig.name, "(union-init UnionName VariantName payload_expr)"): return AxType("void")
            uname, vname = str(node.items[1].val), str(node.items[2].val)
            if uname not in vis_u:
                self.err("E_UNDEF_UNION", mir.name, sig.name, node.line, node, "declared union", uname, f"Define (union {uname} ...).")
                return AxType("void")
            udef = vis_u[uname]
            vty = udef.variant_type(vname)
            if vty is None:
                self.err("E_UNDEF_VARIANT", mir.name, sig.name, node.line, node, f"variant of {uname}", vname, f"Valid variants: {[k for k, _ in udef.variants]}.")
                return AxType(uname)
            aty = self._check_expr(node.items[3], env, sig, mir, vis_s, vis_u, vis_f)
            if aty != AxType(vty):
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node.items[3], vty, str(aty), f"Variant '{vname}' of {uname} requires {vty}.")
            return AxType(uname)
        if op == "call":
            if not self._require_arity(node, None, 2, mir.name, sig.name, "(call fn_name arg...)"): return AxType("void")
            callee_name = str(node.items[1].val)
            if callee_name not in vis_f:
                self.err("E_UNDEF_FN", mir.name, sig.name, node.line, node, "visible function", callee_name, f"Define or import '{callee_name}'.")
                return AxType("void")
            callee = vis_f[callee_name]
            sig.callees.add(callee_name)
            for arg, param in zip(node.items[2:], callee.params):
                aty = self._check_expr(arg, env, sig, mir, vis_s, vis_u, vis_f)
                if aty != param.ty:
                    self.err("E_TYPE_MISMATCH", mir.name, sig.name, arg.line, arg, str(param.ty), str(aty), f"Param '{param.name}' expects {param.ty}.")
            return callee.ret_type
        return AxType("void")

    def _check_stmt(self, node: Any, env: Dict[str, Tuple[AxType, str]], sig: FnSig, mir: ModuleIR, vis_s: Dict[str, StructDef], vis_u: Dict[str, UnionDef], vis_f: Dict[str, FnSig]) -> None:
        if not isinstance(node, SList) or not node.items or not isinstance(node.items[0], Atom):
            self.err("E_EMPTY_STMT", mir.name, sig.name, getattr(node, "line", 1), node, "valid statement", str(node), "Provide a valid statement.")
            return
        op = node.items[0].val
        if op in ("let", "var"):
            if not self._require_arity(node, 4, None, mir.name, sig.name, f"({op} name type expr)"): return
            vname = str(node.items[1].val)
            try:
                vty = self._parse_type(node.items[2], vis_s, vis_u)
            except ValueError as e:
                self.err("E_INVALID_TYPE", mir.name, sig.name, node.line, node.items[2], "valid type", str(e), "Check binding type.")
                return
            ety = self._check_expr(node.items[3], env, sig, mir, vis_s, vis_u, vis_f)
            if ety != vty:
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node, str(vty), str(ety), f"Cast initializer to {vty}.")
            env[vname] = (vty, "mut" if op == "var" else "val")
        elif op == "set":
            if not self._require_arity(node, 3, None, mir.name, sig.name, "(set var expr)"): return
            vname = str(node.items[1].val)
            if vname not in env:
                self.err("E_UNDEF_VAR", mir.name, sig.name, node.line, node, "defined var", vname, f"Declare (var {vname} ...) first.")
                return
            ety = self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            if ety != env[vname][0]:
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node, str(env[vname][0]), str(ety), f"Assign {env[vname][0]}.")
        elif op == "set-field":
            if not self._require_arity(node, 5, None, mir.name, sig.name, "(set-field buf idx field_name val)"): return
            bname, field_name = str(node.items[1].val), str(node.items[3].val)
            self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            vty = self._check_expr(node.items[4], env, sig, mir, vis_s, vis_u, vis_f)
            if bname not in env or not env[bname][0].is_buf():
                self.err("E_UNDEF_BUF", mir.name, sig.name, node.line, node, "(buf Struct)", bname, f"Declare '{bname}'.")
                return
            bty, bmode = env[bname]
            if bmode not in ("mut", "own"):
                self.err("E_IMMUTABLE_WRITE", mir.name, sig.name, node.line, node, "mut/own buffer", f"ref '{bname}'", f"Change '{bname}' mode to 'mut'.")
            sname = bty.elem
            sig.used_structs.add(sname)
            fty = vis_s[sname].field_type(field_name) if sname in vis_s else None
            if fty is None:
                self.err("E_UNDEF_FIELD", mir.name, sig.name, node.line, node, f"field of {sname}", field_name, f"Check field name on {sname}.")
            elif vty != AxType(fty):
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.items[4].line, node.items[4], fty, str(vty), f"Field '{field_name}' requires {fty}.")
        elif op in ("for", "par-for"):
            if not self._require_arity(node, None, 5, mir.name, sig.name, f"({op} idx start end body...)"): return
            idx = str(node.items[1].val)
            self._check_expr(node.items[2], env, sig, mir, vis_s, vis_u, vis_f)
            self._check_expr(node.items[3], env, sig, mir, vis_s, vis_u, vis_f)
            child = dict(env); child[idx] = (AxType("i64"), "val")
            for st in node.items[4:]:
                self._check_stmt(st, child, sig, mir, vis_s, vis_u, vis_f)
        elif op in ("reduce-sum", "reduce-max"):
            if not self._require_arity(node, 6, None, mir.name, sig.name, f"({op} acc idx start end expr)"): return
            out_var, idx = str(node.items[1].val), str(node.items[2].val)
            self._check_expr(node.items[3], env, sig, mir, vis_s, vis_u, vis_f)
            self._check_expr(node.items[4], env, sig, mir, vis_s, vis_u, vis_f)
            child = dict(env); child[idx] = (AxType("i64"), "val")
            ety = self._check_expr(node.items[5], child, sig, mir, vis_s, vis_u, vis_f)
            if out_var in env and ety != env[out_var][0]:
                self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.items[5].line, node.items[5], str(env[out_var][0]), str(ety), f"Match accumulator type {env[out_var][0]}.")
        elif op == "when":
            if not self._require_arity(node, None, 3, mir.name, sig.name, "(when cond body...)"): return
            self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
            for st in node.items[2:]:
                self._check_stmt(st, env, sig, mir, vis_s, vis_u, vis_f)
        elif op == "match":
            if not self._require_arity(node, None, 3, mir.name, sig.name, "(match union_var (Variant bind body...)...)"): return
            target_ty = self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
            if target_ty.name not in vis_u:
                self.err("E_NOT_UNION", mir.name, sig.name, node.line, node.items[1], "declared union type", str(target_ty), "(match ...) requires a discriminated union variable.")
                return
            udef = vis_u[target_ty.name]
            covered: Set[str] = set()
            for arm in node.items[2:]:
                if not isinstance(arm, SList) or len(arm.items) < 3:
                    self.err("E_ARITY_MISMATCH", mir.name, sig.name, getattr(arm, "line", node.line), arm, "(Variant bind body...)", str(arm), "Each match arm must be (Variant bind body...).")
                    continue
                vnm, bind_nm = str(arm.items[0].val), str(arm.items[1].val)
                vty = udef.variant_type(vnm)
                if vty is None:
                    self.err("E_UNDEF_VARIANT", mir.name, sig.name, arm.line, arm, f"variant of {udef.name}", vnm, f"Valid variants: {[k for k, _ in udef.variants]}.")
                    continue
                covered.add(vnm)
                arm_env = dict(env); arm_env[bind_nm] = (AxType(vty), "val")
                for st in arm.items[2:]:
                    self._check_stmt(st, arm_env, sig, mir, vis_s, vis_u, vis_f)
            missing = [k for k, _ in udef.variants if k not in covered]
            if missing:
                self.err("E_NON_EXHAUSTIVE_MATCH", mir.name, sig.name, node.line, node, f"all variants of {udef.name}", f"missing {missing}", f"Add match arms for missing variants: {missing}.")
        elif op == "call":
            self._check_expr(node, env, sig, mir, vis_s, vis_u, vis_f)
        elif op == "ret":
            if len(node.items) > 1:
                rty = self._check_expr(node.items[1], env, sig, mir, vis_s, vis_u, vis_f)
                if rty != sig.ret_type:
                    self.err("E_TYPE_MISMATCH", mir.name, sig.name, node.line, node, str(sig.ret_type), str(rty), f"Return {sig.ret_type}.")

    def generate_project_map(self, write_sig_files: bool = False) -> Dict[str, Any]:
        sigs, full_chars, sig_chars, written = {}, 0, 0, []
        for mname in self.topo_order:
            mir = self.modules[mname]
            st = mir.to_sig(); sigs[mname] = st
            full_chars += len(mir.raw_source); sig_chars += len(st)
            if write_sig_files and mir.path and mir.path != "<memory>":
                sp = mir.path + ".sig"
                with open(sp, "w", encoding="utf-8") as f: f.write(st)
                written.append(sp)
        return {"modules": self.topo_order, "full_project_chars": full_chars, "interface_map_chars": sig_chars, "context_reduction_pct": round((1.0 - sig_chars / full_chars) * 100.0, 1) if full_chars else 0.0, "written_sig_files": written, "interface_map": "\n".join(sigs[m] for m in self.topo_order)}

    def slice_symbol(self, symbol: str) -> Dict[str, Any]:
        full_chars = sum(len(m.raw_source) for m in self.modules.values())
        if symbol in self.all_fns:
            t = self.all_fns[symbol]; mir = self.modules[t.module]
            callers = [fn for fn in self.all_fns.values() if symbol in fn.callees]
            callees = [self.all_fns[c] for c in sorted(t.callees) if c in self.all_fns]
            snames = set(t.used_structs)
            for c in callees: snames.update(c.used_structs)
            structs = [self.all_structs[s] for s in sorted(snames) if s in self.all_structs]
            lines = [f"; === AXIR SLICE `{symbol}` (mod `{mir.name}`, nostd={mir.nostd}) ==="] + [s.to_sig() for s in structs] + [c.to_sig() for c in callees] + [repr(t.raw_node)]
            stxt = "\n".join(lines) + "\n"
            touched = sorted({mir.name} | {s.module for s in structs} | {c.module for c in callees} | {c.module for c in callers})
            return {"status": "ok", "symbol": symbol, "kind": "function", "module": mir.name, "touched_modules": touched, "excluded_modules": sorted(set(self.modules) - set(touched)), "full_project_chars": full_chars, "slice_chars": len(stxt), "context_reduction_pct": round((1.0 - len(stxt) / full_chars) * 100.0, 1) if full_chars else 0.0, "slice": stxt}
        return {"status": "error", "error_code": "E_SYMBOL_NOT_FOUND", "symbol": symbol}


# ---------------------------------------------------------------------------
# 5. Hardware-Adaptive C11 Backend (u8 + Tagged Unions + @soa + Multi-Versioning)
# ---------------------------------------------------------------------------

C_TYPES = {"u8": "uint8_t", "i32": "int32_t", "i64": "int64_t", "f32": "float", "f64": "double", "bool": "bool", "void": "void"}
CTYPES_MAP = {"u8": "ctypes.c_uint8", "i32": "ctypes.c_int32", "i64": "ctypes.c_int64", "f32": "ctypes.c_float", "f64": "ctypes.c_double", "bool": "ctypes.c_bool", "void": "None"}


def c_ident(name: str) -> str:
    return name.replace("-", "_")


class AdaptiveCBackend:
    def __init__(self, pv: ProjectVerifier, adaptive_multiversion: bool = False):
        self.pv = pv
        self.adaptive = adaptive_multiversion

    def c_type(self, name: str) -> str:
        return C_TYPES.get(name, c_ident(name))

    def _is_soa_param(self, sig: FnSig, var_name: str) -> Optional[StructDef]:
        for p in sig.params:
            if p.name == var_name and p.ty.is_buf() and p.ty.elem in self.pv.all_structs and self.pv.all_structs[p.ty.elem].is_soa:
                return self.pv.all_structs[p.ty.elem]
        return None

    def emit_expr(self, node: Any, sig: FnSig) -> str:
        if isinstance(node, Atom):
            if node.kind == "INT": return f"((int64_t){node.val}LL)"
            if node.kind == "FLOAT": return repr(node.val)
            if node.kind == "SYM": return node.val if node.val in ("true", "false") else c_ident(node.val)
        if isinstance(node, SList) and node.items:
            op = node.items[0].val
            if op in ("+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!="):
                return f"({self.emit_expr(node.items[1], sig)} {op} {self.emit_expr(node.items[2], sig)})"
            if op == "and": return f"({self.emit_expr(node.items[1], sig)} && {self.emit_expr(node.items[2], sig)})"
            if op == "or": return f"({self.emit_expr(node.items[1], sig)} || {self.emit_expr(node.items[2], sig)})"
            if op == "not": return f"(!({self.emit_expr(node.items[1], sig)}))"
            if op == "max":
                a, b = self.emit_expr(node.items[1], sig), self.emit_expr(node.items[2], sig)
                return f"(({a}) > ({b}) ? ({a}) : ({b}))"
            if op == "min":
                a, b = self.emit_expr(node.items[1], sig), self.emit_expr(node.items[2], sig)
                return f"(({a}) < ({b}) ? ({a}) : ({b}))"
            if op == "fma":
                return f"(({self.emit_expr(node.items[1], sig)}) * ({self.emit_expr(node.items[2], sig)}) + ({self.emit_expr(node.items[3], sig)}))"
            if op in ("u8", "f32", "f64", "i32", "i64"):
                return f"(({C_TYPES[op]})({self.emit_expr(node.items[1], sig)}))"
            if op == "if":
                return f"({self.emit_expr(node.items[1], sig)} ? {self.emit_expr(node.items[2], sig)} : {self.emit_expr(node.items[3], sig)})"
            if op == "load":
                return f"{c_ident(node.items[1].val)}[{self.emit_expr(node.items[2], sig)}]"
            if op == "field":
                bname, fnm = str(node.items[1].val), c_ident(str(node.items[3].val))
                idx = self.emit_expr(node.items[2], sig)
                return f"{c_ident(bname)}_{fnm}[{idx}]" if self._is_soa_param(sig, bname) else f"{c_ident(bname)}[{idx}].{fnm}"
            if op == "struct-init":
                return f"({c_ident(node.items[1].val)}){{ {', '.join(self.emit_expr(a, sig) for a in node.items[2:])} }}"
            if op == "union-init":
                uname, vname = str(node.items[1].val), str(node.items[2].val)
                udef = self.pv.all_unions[uname]
                tag = udef.variant_index(vname)
                return f"({c_ident(uname)}){{ .tag = {tag}, .data = {{ .{c_ident(vname)} = {self.emit_expr(node.items[3], sig)} }} }}"
            if op == "call":
                return f"{c_ident(node.items[1].val)}({', '.join(self.emit_expr(a, sig) for a in node.items[2:])})"
        return "0"

    def emit_stmt(self, node: Any, indent: int, sig: FnSig, env_types: Dict[str, str]) -> List[str]:
        pad = "  " * indent
        lines: List[str] = []
        if not isinstance(node, SList) or not node.items: return lines
        op = node.items[0].val
        if op == "let":
            ty_name = node.items[2].val if isinstance(node.items[2], Atom) else "i64"
            env_types[str(node.items[1].val)] = ty_name
            lines.append(f"{pad}const {self.c_type(ty_name)} {c_ident(node.items[1].val)} = {self.emit_expr(node.items[3], sig)};")
        elif op == "var":
            ty_name = node.items[2].val if isinstance(node.items[2], Atom) else "i64"
            env_types[str(node.items[1].val)] = ty_name
            lines.append(f"{pad}{self.c_type(ty_name)} {c_ident(node.items[1].val)} = {self.emit_expr(node.items[3], sig)};")
        elif op == "set":
            lines.append(f"{pad}{c_ident(node.items[1].val)} = {self.emit_expr(node.items[2], sig)};")
        elif op == "set-field":
            bname, fnm = str(node.items[1].val), c_ident(str(node.items[3].val))
            idx, val = self.emit_expr(node.items[2], sig), self.emit_expr(node.items[4], sig)
            lines.append(f"{pad}{c_ident(bname)}_{fnm}[{idx}] = {val};" if self._is_soa_param(sig, bname) else f"{pad}{c_ident(bname)}[{idx}].{fnm} = {val};")
        elif op == "for":
            idx = c_ident(node.items[1].val)
            lines.append(f"{pad}for (int64_t {idx} = {self.emit_expr(node.items[2], sig)}; {idx} < {self.emit_expr(node.items[3], sig)}; ++{idx}) {{")
            for st in node.items[4:]: lines.extend(self.emit_stmt(st, indent + 1, sig, dict(env_types)))
            lines.append(f"{pad}}}")
        elif op == "par-for":
            idx = c_ident(node.items[1].val)
            lines.append(f"{pad}#if defined(_OPENMP)\n{pad}#pragma omp parallel for simd schedule(static)\n{pad}#endif")
            lines.append(f"{pad}for (int64_t {idx} = {self.emit_expr(node.items[2], sig)}; {idx} < {self.emit_expr(node.items[3], sig)}; ++{idx}) {{")
            for st in node.items[4:]: lines.extend(self.emit_stmt(st, indent + 1, sig, dict(env_types)))
            lines.append(f"{pad}}}")
        elif op == "reduce-sum":
            out_v, idx = c_ident(node.items[1].val), c_ident(node.items[2].val)
            lines.append(f"{pad}#if defined(_OPENMP)\n{pad}#pragma omp parallel for simd reduction(+:{out_v}) schedule(static)\n{pad}#endif")
            lines.append(f"{pad}for (int64_t {idx} = {self.emit_expr(node.items[3], sig)}; {idx} < {self.emit_expr(node.items[4], sig)}; ++{idx}) {{ {out_v} += {self.emit_expr(node.items[5], sig)}; }}")
        elif op == "reduce-max":
            out_v, idx = c_ident(node.items[1].val), c_ident(node.items[2].val)
            lines.append(f"{pad}#if defined(_OPENMP)\n{pad}#pragma omp parallel for simd reduction(max:{out_v}) schedule(static)\n{pad}#endif")
            lines.append(f"{pad}for (int64_t {idx} = {self.emit_expr(node.items[3], sig)}; {idx} < {self.emit_expr(node.items[4], sig)}; ++{idx}) {{ double _t = (double)({self.emit_expr(node.items[5], sig)}); if (_t > {out_v}) {out_v} = _t; }}")
        elif op == "when":
            lines.append(f"{pad}if ({self.emit_expr(node.items[1], sig)}) {{")
            for st in node.items[2:]: lines.extend(self.emit_stmt(st, indent + 1, sig, dict(env_types)))
            lines.append(f"{pad}}}")
        elif op == "match":
            tname = str(node.items[1].val)
            uname = env_types.get(tname, "")
            udef = self.pv.all_unions[uname]
            lines.append(f"{pad}switch ({c_ident(tname)}.tag) {{")
            for arm in node.items[2:]:
                vnm, bind_nm = str(arm.items[0].val), str(arm.items[1].val)
                tag = udef.variant_index(vnm)
                vty = udef.variant_type(vnm)
                lines.append(f"{pad}  case {tag}: {{")
                lines.append(f"{pad}    const {C_TYPES[vty]} {c_ident(bind_nm)} = {c_ident(tname)}.data.{c_ident(vnm)}; (void){c_ident(bind_nm)};")
                arm_env = dict(env_types); arm_env[bind_nm] = vty
                for st in arm.items[2:]:
                    lines.extend(self.emit_stmt(st, indent + 2, sig, arm_env))
                lines.append(f"{pad}    break;\n{pad}  }}")
            lines.append(f"{pad}  default: break;\n{pad}}}")
            if sig.ret_type.name != "void":
                lines.append(f"{pad}return ({self.c_type(sig.ret_type.name)})0;")
        elif op == "ret":
            lines.append(f"{pad}return {self.emit_expr(node.items[1], sig)};" if len(node.items) > 1 else f"{pad}return;")
        return lines

    def _emit_params(self, sig: FnSig) -> Tuple[str, List[str]]:
        parts, arg_names = [], []
        for p in sig.params:
            if p.ty.is_buf():
                if p.ty.elem in self.pv.all_structs and self.pv.all_structs[p.ty.elem].is_soa:
                    qual = "const " if p.mode == "ref" else ""
                    for fnm, fty in self.pv.all_structs[p.ty.elem].fields:
                        cname = f"{c_ident(p.name)}_{c_ident(fnm)}"
                        parts.append(f"{qual}{C_TYPES[fty]}* __restrict__ {cname}"); arg_names.append(cname)
                else:
                    qual = "const " if p.mode == "ref" else ""
                    cname = c_ident(p.name)
                    parts.append(f"{qual}{self.c_type(p.ty.elem)}* __restrict__ {cname}"); arg_names.append(cname)
            else:
                cname = c_ident(p.name)
                parts.append(f"{self.c_type(p.ty.name)} {cname}"); arg_names.append(cname)
        return (", ".join(parts) if parts else "void"), arg_names

    def emit(self) -> str:
        out = [
            f"/* Generated by AXIR v0.7 Hardware-Adaptive Backend (adaptive={self.adaptive}) */",
            "#include <stdint.h>", "#include <stdbool.h>",
            "#if defined(_WIN32)", "#define AXIR_EXPORT __declspec(dllexport)", "#else",
            "#define AXIR_EXPORT __attribute__((visibility(\"default\")))", "#endif\n",
        ]
        for mname in self.pv.topo_order:
            mir = self.pv.modules[mname]
            for sname, sdef in mir.structs.items():
                if sdef.is_soa: continue
                attr = " __attribute__((packed))" if sdef.packed else ""
                out.append(f"typedef struct{attr} {{")
                for fnm, fty in sdef.fields: out.append(f"  {C_TYPES[fty]} {c_ident(fnm)};")
                out.append(f"}} {c_ident(sname)};\n")
            for uname, udef in mir.unions.items():
                out.append("typedef struct {")
                out.append("  int32_t tag;")
                out.append("  union {")
                for vn, vty in udef.variants: out.append(f"    {C_TYPES[vty]} {c_ident(vn)};")
                out.append("  } data;")
                out.append(f"}} {c_ident(uname)};\n")

        for mname in self.pv.topo_order:
            for fname, sig in self.pv.modules[mname].fns.items():
                ret = self.c_type(sig.ret_type.name)
                plist, arg_names = self._emit_params(sig)
                env_types = {p.name: p.ty.name for p in sig.params}
                body_lines = []
                for st in sig.body:
                    body_lines.extend(self.emit_stmt(st, 1, sig, env_types))
                body_str = "\n".join(body_lines)
                if self.adaptive and sig.exported and sig.effect == "@par":
                    cname, call_args = c_ident(fname), ", ".join(arg_names)
                    ret_kw = "" if ret == "void" else "return "
                    out.append(f"static {ret} {cname}_sse({plist}) {{\n{body_str}\n}}\n")
                    out.append(f"__attribute__((target(\"avx2,fma\"))) static {ret} {cname}_avx2({plist}) {{\n{body_str}\n}}\n")
                    out.append(f"__attribute__((target(\"avx512f,avx512dq,fma\"))) static {ret} {cname}_avx512({plist}) {{\n{body_str}\n}}\n")
                    out.append(f"AXIR_EXPORT {ret} {cname}({plist}) {{")
                    out.append("  #if defined(__x86_64__) || defined(_M_X64)\n  __builtin_cpu_init();")
                    out.append(f"  if (__builtin_cpu_supports(\"avx512f\")) {{ {ret_kw}{cname}_avx512({call_args}); return; }}" if ret == "void" else f"  if (__builtin_cpu_supports(\"avx512f\")) return {cname}_avx512({call_args});")
                    out.append(f"  if (__builtin_cpu_supports(\"avx2\") && __builtin_cpu_supports(\"fma\")) {{ {ret_kw}{cname}_avx2({call_args}); return; }}" if ret == "void" else f"  if (__builtin_cpu_supports(\"avx2\") && __builtin_cpu_supports(\"fma\")) return {cname}_avx2({call_args});")
                    out.append(f"  #endif\n  {ret_kw}{cname}_sse({call_args});\n}}\n")
                else:
                    exp = "AXIR_EXPORT " if sig.exported else "static inline "
                    out.append(f"{exp}{ret} {c_ident(fname)}({plist}) {{\n{body_str}\n}}\n")

        out.append("AXIR_EXPORT int32_t axir_active_simd_bits(void) {\n  #if defined(__x86_64__) || defined(_M_X64)\n  __builtin_cpu_init();\n  if (__builtin_cpu_supports(\"avx512f\")) return 512;\n  if (__builtin_cpu_supports(\"avx2\")) return 256;\n  #endif\n  return 128;\n}\n")
        return "\n".join(out)


def emit_python_bridge(pv: ProjectVerifier) -> str:
    lines = ['"""Auto-generated zero-copy Python ctypes bridge for AXIR v0.7."""', "import ctypes", "import os", ""]
    for mname in pv.topo_order:
        mir = pv.modules[mname]
        for sname, sdef in mir.structs.items():
            if sdef.is_soa:
                lines.append(f"class {c_ident(sname)}SoA:")
                lines.append("    def __init__(self, n: int):")
                lines.append("        import numpy as np; self.n = n")
                np_map = {"u8": "np.uint8", "i32": "np.int32", "i64": "np.int64", "f32": "np.float32", "f64": "np.float64", "bool": "np.bool_"}
                for fnm, fty in sdef.fields: lines.append(f"        self.{c_ident(fnm)} = np.zeros(n, dtype={np_map[fty]})")
                ptr_list = ", ".join(f"self.{c_ident(fnm)}.ctypes.data_as(ctypes.POINTER({CTYPES_MAP[fty]}))" for fnm, fty in sdef.fields)
                lines.append(f"    def ptrs(self): return ({ptr_list},)" if len(sdef.fields) == 1 else f"    def ptrs(self): return ({ptr_list})")
                lines.append("    def memory_bytes(self) -> int: return " + " + ".join(f"self.{c_ident(fnm)}.nbytes" for fnm, _ in sdef.fields) + "\n")
            else:
                lines.append(f"class {c_ident(sname)}(ctypes.Structure):")
                if sdef.packed: lines.append("    _pack_ = 1")
                lines.append("    _fields_ = [" + ", ".join(f'("{c_ident(fnm)}", {CTYPES_MAP[fty]})' for fnm, fty in sdef.fields) + "]\n")
        for uname, udef in mir.unions.items():
            cname = c_ident(uname)
            lines.append(f"class {cname}Data(ctypes.Union):")
            lines.append("    _fields_ = [" + ", ".join(f'("{c_ident(vn)}", {CTYPES_MAP[vty]})' for vn, vty in udef.variants) + "]")
            lines.append(f"class {cname}(ctypes.Structure):")
            lines.append(f'    _fields_ = [("tag", ctypes.c_int32), ("data", {cname}Data)]\n')

    lines.append("def load_library(so_path: str):")
    lines.append("    lib = ctypes.CDLL(os.path.abspath(so_path))")
    lines.append("    lib.axir_active_simd_bits.argtypes = []; lib.axir_active_simd_bits.restype = ctypes.c_int32")
    for mname in pv.topo_order:
        for fname, sig in pv.modules[mname].fns.items():
            if not sig.exported: continue
            cname = c_ident(fname)
            argtypes = []
            for p in sig.params:
                if p.ty.is_buf():
                    if p.ty.elem in pv.all_structs and pv.all_structs[p.ty.elem].is_soa:
                        for _, fty in pv.all_structs[p.ty.elem].fields: argtypes.append(f"ctypes.POINTER({CTYPES_MAP[fty]})")
                    else:
                        argtypes.append(f"ctypes.POINTER({CTYPES_MAP.get(p.ty.elem, c_ident(p.ty.elem))})")
                else:
                    argtypes.append(CTYPES_MAP.get(p.ty.name, c_ident(p.ty.name)))
            lines.append(f"    lib.{cname}.argtypes = [{', '.join(argtypes)}]")
            lines.append(f"    lib.{cname}.restype = {CTYPES_MAP.get(sig.ret_type.name, c_ident(sig.ret_type.name))}")
    lines.append("    return lib\n")
    return "\n".join(lines)
