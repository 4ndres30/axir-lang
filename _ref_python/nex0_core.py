#!/usr/bin/env python3
"""
NEX-0 v1.2 — Unified AI-Native Compiled Language Core
=====================================================
Merges NEX-0 v1.0 + AXIR v0.7 into a single zero-dependency compiler:
  - Types: u8, i32, i64, f32, f64, bool, void, (buf T), (struct), (struct-soa), (union)
  - Exhaustive static (match ...) on discriminated unions + (union-init ...)
  - Operators: + - * / % max min fma == != < <= > >= and or not
  - P0 Anti-Crash Hardening: strict _require_arity() on every AST form
  - Anti-Context-Loss: .nex.sig project maps, surgical slicer (incl. unions),
    and atomic symbol patcher with cross-module verification + auto-rollback
  - Adaptive C11 Backend: @nostd (-ffreestanding), 32B SIMD alignment on @soa,
    runtime CPUID multi-versioning (AVX-512 -> AVX2+FMA -> SSE), and WASM mode
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union

I64_MIN: int = -9223372036854775808
I64_MAX: int = 9223372036854775807


def _resolve_nex0_tmpdir() -> str:
    """Resolves a safe temporary directory prioritizing NEX0_TMPDIR and repo .cache/tmp over C:."""
    env_tmp = os.environ.get("NEX0_TMPDIR", "").strip()
    if env_tmp:
        os.makedirs(env_tmp, exist_ok=True)
        return os.path.abspath(env_tmp)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    repo_cache_tmp = os.path.join(repo_root, ".cache", "tmp")
    if os.path.isdir(os.path.join(repo_root, ".cache")) or os.path.isfile(os.path.join(repo_root, "package.json")):
        os.makedirs(repo_cache_tmp, exist_ok=True)
        return repo_cache_tmp
    fallback = os.environ.get("TEMP") or os.environ.get("TMP") or tempfile.gettempdir()
    os.makedirs(fallback, exist_ok=True)
    return os.path.abspath(fallback)

SCALAR_TYPES: Set[str] = {"u8", "i32", "i64", "f32", "f64", "bool", "void"}
NUMERIC_TYPES: Set[str] = {"u8", "i32", "i64", "f32", "f64"}
INT_TYPES: Set[str] = {"u8", "i32", "i64"}
FLOAT_TYPES: Set[str] = {"f32", "f64"}

C_TYPES: Dict[str, str] = {
    "u8": "uint8_t",
    "i32": "int32_t",
    "i64": "int64_t",
    "f32": "float",
    "f64": "double",
    "bool": "bool",
    "void": "void",
}


# ------------------------------------------------------------------------------
# Hardware Detection & Compiler Profiles
# ------------------------------------------------------------------------------

def detect_hardware() -> Dict[str, Any]:
    os_name = platform.system()
    arch = platform.machine().lower()
    cores = os.cpu_count() or 1
    cpu_model = platform.processor() or "unknown"
    ram_gb: Optional[float] = None
    simd: Set[str] = set()

    if os_name == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("model name") and cpu_model in ("", "unknown", arch):
                        cpu_model = line.split(":", 1)[1].strip()
                    elif line.startswith("flags"):
                        fl = set(line.split(":", 1)[1].strip().split())
                        for tag in (
                            "sse4_2", "avx", "avx2", "fma",
                            "avx512f", "avx512dq", "avx512_bf16",
                            "avx512_fp16", "avx512_vnni",
                        ):
                            if tag in fl:
                                simd.add(tag)
        except OSError:
            pass
        try:
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        ram_gb = round(kb / (1024 * 1024), 2)
                        break
        except OSError:
            pass
    elif os_name == "Windows":
        if shutil.which("gcc"):
            try:
                tmp_d = _resolve_nex0_tmpdir()
                gcc_env = {**os.environ, "TEMP": tmp_d, "TMP": tmp_d, "TMPDIR": tmp_d, "NEX0_TMPDIR": tmp_d}
                p = subprocess.run(
                    ["gcc", "-march=native", "-dM", "-E", "-"],
                    input="",
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5,
                    env=gcc_env,
                )
                out = p.stdout
                for macro, tag in (
                    ("__SSE4_2__", "sse4_2"),
                    ("__AVX__", "avx"),
                    ("__AVX2__", "avx2"),
                    ("__FMA__", "fma"),
                    ("__AVX512F__", "avx512f"),
                ):
                    if macro in out:
                        simd.add(tag)
            except Exception:
                pass

    if arch in ("arm64", "aarch64"):
        simd.add("neon")

    if "avx512f" in simd:
        best_tier, simd_bits, align_bytes = "avx512-max", 512, 64
    elif "avx2" in simd:
        best_tier, simd_bits, align_bytes = "avx2-balanced", 256, 32
    else:
        best_tier, simd_bits, align_bytes = "portable-eco", 128, 16

    return {
        "os": os_name,
        "arch": arch,
        "cpu_model": cpu_model,
        "logical_cores": cores,
        "ram_gb": ram_gb,
        "simd_flags": sorted(simd),
        "simd_width_bits": simd_bits,
        "optimal_alignment_bytes": align_bytes,
        "recommended_profile": best_tier,
        "toolchains": {
            "gcc": bool(shutil.which("gcc")),
            "clang": bool(shutil.which("clang")),
            "emcc_wasm": bool(shutil.which("emcc")),
            "cuda_nvcc": bool(shutil.which("nvcc")),
            "nvidia_gpu_detected": bool(shutil.which("nvidia-smi")),
        },
    }


def gcc_flags_for_profile(profile: str, os_name: str) -> List[str]:
    base = ["-O3", "-ffast-math", "-funroll-loops"]
    if os_name == "Windows":
        base.extend(["-static", "-static-libgcc"])
    else:
        base.append("-fPIC")
    # OpenMP enabled when host gcc supports it
    base.append("-fopenmp")

    if profile == "adaptive":
        pass  # runtime target attributes handle AVX-512/AVX2/SSE
    elif profile == "portable-eco":
        if platform.machine().lower() in ("x86_64", "amd64"):
            base.append("-march=x86-64-v2")
    elif profile == "avx2-balanced":
        base.extend(["-mavx2", "-mfma"])
    elif profile == "avx512-max":
        base.extend(["-mavx512f", "-mavx512dq"])
    else:  # auto
        base.append("-march=native")
    return base


# ------------------------------------------------------------------------------
# Lexer & Parser with Exact Source Spans (enables surgical atomic patching)
# ------------------------------------------------------------------------------

@dataclass(slots=True)
class Token:
    kind: str  # LPAREN, RPAREN, STRING, INT, FLOAT, SYM
    val: Any
    line: int
    pos: int
    end_pos: int


def tokenize(src: str) -> List[Token]:
    if not isinstance(src, str):
        raise SyntaxError("NEX-0 source must be a UTF-8 string")
    tokens: List[Token] = []
    i = 0
    n = len(src)
    line = 1
    while i < n:
        ch = src[i]
        if ch in " \t\r":
            i += 1
        elif ch == "\n":
            line += 1
            i += 1
        elif ch == ";":
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "(":
            tokens.append(Token("LPAREN", "(", line, i, i + 1))
            i += 1
        elif ch == ")":
            tokens.append(Token("RPAREN", ")", line, i, i + 1))
            i += 1
        elif ch == '"':
            start = i
            start_line = line
            i += 1
            buf: List[str] = []
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    nxt = src[i + 1]
                    esc = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(nxt, nxt)
                    buf.append(esc)
                    i += 2
                else:
                    if src[i] == "\n":
                        line += 1
                    buf.append(src[i])
                    i += 1
            if i >= n:
                raise SyntaxError(f"Line {start_line}: Unterminated string literal")
            i += 1
            tokens.append(Token("STRING", "".join(buf), start_line, start, i))
        else:
            start = i
            while i < n and src[i] not in " \t\r\n();\"":
                i += 1
            raw = src[start:i]
            is_int_tok = raw.isdigit() or (raw.startswith("-") and len(raw) > 1 and raw[1:].isdigit())
            if is_int_tok:
                ival = int(raw)
                if not (I64_MIN <= ival <= I64_MAX):
                    raise SyntaxError(f"Line {line}: Integer literal '{raw}' overflows signed 64-bit i64")
                tokens.append(Token("INT", ival, line, start, i))
            else:
                is_float = False
                if raw and (raw[0].isdigit() or raw[0] in ".-+") and ("." in raw or "e" in raw.lower()):
                    try:
                        fval = float(raw)
                        if math.isfinite(fval):
                            tokens.append(Token("FLOAT", fval, line, start, i))
                            is_float = True
                    except ValueError:
                        pass
                if not is_float:
                    tokens.append(Token("SYM", raw, line, start, i))
    return tokens


@dataclass(slots=True)
class SList:
    items: List[Any]
    line: int
    start_pos: int = 0
    end_pos: int = 0

    def __repr__(self) -> str:
        return "(" + " ".join(repr(x) for x in self.items) + ")"


@dataclass(slots=True)
class Atom:
    kind: str
    val: Any
    line: int
    start_pos: int = 0
    end_pos: int = 0

    def __repr__(self) -> str:
        if self.kind == "STRING":
            return json.dumps(self.val)
        return str(self.val)


def parse_sexpr(src: str) -> Union[SList, Atom]:
    tokens = tokenize(src)
    if not tokens:
        raise SyntaxError("Empty NEX-0 source")
    pos = 0

    def parse_expr() -> Union[SList, Atom]:
        nonlocal pos
        if pos >= len(tokens):
            raise SyntaxError("Unexpected end of input")
        tok = tokens[pos]
        if tok.kind == "LPAREN":
            pos += 1
            items: List[Any] = []
            while pos < len(tokens) and tokens[pos].kind != "RPAREN":
                items.append(parse_expr())
            if pos >= len(tokens):
                raise SyntaxError(f"Line {tok.line}: Missing closing ')'")
            close_tok = tokens[pos]
            pos += 1
            return SList(items, tok.line, tok.pos, close_tok.end_pos)
        if tok.kind == "RPAREN":
            raise SyntaxError(f"Line {tok.line}: Unexpected ')'")
        pos += 1
        return Atom(tok.kind, tok.val, tok.line, tok.pos, tok.end_pos)

    try:
        root = parse_expr()
    except RecursionError as exc:
        raise SyntaxError("Maximum S-expression nesting depth exceeded") from exc
    if pos != len(tokens):
        raise SyntaxError(f"Line {tokens[pos].line}: Trailing tokens after top-level form")
    return root


def parse(src: str) -> SList:
    root = parse_sexpr(src)
    if not isinstance(root, SList):
        raise SyntaxError("Top-level NEX-0 program must be a (mod ...) form")
    return root


# ------------------------------------------------------------------------------
# IR Data Structures
# ------------------------------------------------------------------------------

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
        fs = " ".join(f"({k} {v})" for k, v in self.fields)
        return f"({head} {self.name}{pk} {fs})"


@dataclass
class UnionDef:
    name: str
    module: str
    variants: List[Tuple[str, str]]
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
        vs = " ".join(f"({k} {v})" for k, v in self.variants)
        return f"(union {self.name} {vs})"


@dataclass
class Param:
    name: str
    mode: str  # val | ref | mut
    ty: AxType

    def to_sig(self) -> str:
        return f"({self.name} {self.mode} {self.ty})"


@dataclass
class FnSig:
    name: str
    module: str
    effect: str  # @pure | @par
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
    used_unions: Set[str] = field(default_factory=set)

    def to_sig(self) -> str:
        kw = "export-fn" if self.exported else "fn"
        plist = " ".join(p.to_sig() for p in self.params)
        metas = [f"(intent {json.dumps(it)})" for it in self.intents]
        metas += [f"(invariant {json.dumps(iv)})" for iv in self.invariants]
        if metas:
            return f"({kw} {self.name} {self.effect} ({plist}) {self.ret_type} {' '.join(metas)})"
        return f"({kw} {self.name} {self.effect} ({plist}) {self.ret_type})"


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
    _raw_items: List[Any] = field(default_factory=list)

    def to_sig(self) -> str:
        nostd_s = " @nostd" if self.nostd else ""
        lines = [f"(mod {self.name}{nostd_s}"]
        for u in self.uses:
            lines.append(f"  (use {u})")
        for it in self.intents:
            lines.append(f"  (intent {json.dumps(it)})")
        for iv in self.invariants:
            lines.append(f"  (invariant {json.dumps(iv)})")
        for s in self.structs.values():
            lines.append(f"  {s.to_sig()}")
        for un in self.unions.values():
            lines.append(f"  {un.to_sig()}")
        for fn in self.fns.values():
            lines.append(f"  {fn.to_sig()}")
        lines[-1] = lines[-1] + ")"
        return "\n".join(lines) + "\n"


@dataclass
class Diagnostic:
    code: str
    module: str
    function: str
    line: int
    node: str
    expected: str
    found: str
    hint: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": self.code,
            "module": self.module,
            "function": self.function,
            "line": self.line,
            "node": self.node,
            "expected": self.expected,
            "found": self.found,
            "fix_hint": self.hint,
        }


# ------------------------------------------------------------------------------
# Helper: Safe C Identifier
# ------------------------------------------------------------------------------

def c_ident(name: str) -> str:
    return name.replace("-", "_")


# ------------------------------------------------------------------------------
# Project Verifier (P0 Anti-Crash + u8 + Union/Match + Multi-Module + Slicer)
# ------------------------------------------------------------------------------

class ProjectVerifier:
    def __init__(self) -> None:
        self.modules: Dict[str, ModuleIR] = {}
        self.all_structs: Dict[str, StructDef] = {}
        self.all_unions: Dict[str, UnionDef] = {}
        self.all_fns: Dict[str, FnSig] = {}
        self.errors: List[Diagnostic] = []
        self.topo_order: List[str] = []

    def err(
        self,
        code: str,
        mod: str,
        fn: str,
        line: int,
        node: Any,
        expected: str,
        found: str,
        hint: str,
    ) -> None:
        self.errors.append(
            Diagnostic(code, mod, fn, line, str(node), expected, found, hint)
        )

    def _require_arity(
        self,
        node: SList,
        exact: Optional[int] = None,
        min_n: Optional[int] = None,
        mod: str = "",
        fn: str = "",
        usage: str = "",
    ) -> bool:
        got = len(node.items)
        if exact is not None and got != exact:
            self.err(
                "E_ARITY_MISMATCH",
                mod,
                fn,
                node.line,
                node,
                f"{exact} elements ({usage})",
                f"{got} elements",
                f"Use exact form: {usage}",
            )
            return False
        if min_n is not None and got < min_n:
            self.err(
                "E_ARITY_MISMATCH",
                mod,
                fn,
                node.line,
                node,
                f">= {min_n} elements ({usage})",
                f"{got} elements",
                f"Use form: {usage}",
            )
            return False
        return True

    def _is_sym(self, node: Any) -> bool:
        return isinstance(node, Atom) and node.kind == "SYM"

    def _parse_type(self, node: Any, mod: str, fn: str) -> Optional[AxType]:
        if isinstance(node, Atom) and node.kind == "SYM":
            tname = str(node.val)
            if tname in SCALAR_TYPES or tname in self.all_structs or tname in self.all_unions:
                return AxType(tname)
            self.err(
                "E_UNKNOWN_TYPE",
                mod,
                fn,
                node.line,
                node,
                "known scalar, struct, or union type",
                tname,
                f"Declare '{tname}' or use one of u8/i32/i64/f32/f64/bool/void.",
            )
            return None
        if isinstance(node, SList):
            if not self._require_arity(node, exact=2, mod=mod, fn=fn, usage="(buf <Type>)"):
                return None
            if not self._is_sym(node.items[0]) or node.items[0].val != "buf" or not self._is_sym(node.items[1]):
                self.err(
                    "E_INVALID_TYPE",
                    mod,
                    fn,
                    node.line,
                    node,
                    "(buf <ElemType>)",
                    str(node),
                    "Buffer types must have form (buf u8), (buf f32), (buf StructName), etc.",
                )
                return None
            elem = str(node.items[1].val)
            if elem in SCALAR_TYPES - {"void"} or elem in self.all_structs or elem in self.all_unions:
                return AxType("buf", elem)
            self.err(
                "E_UNKNOWN_TYPE",
                mod,
                fn,
                node.line,
                node,
                "valid buffer element type",
                elem,
                f"Declare struct/union '{elem}' or use a non-void scalar type.",
            )
            return None
        self.err("E_INVALID_TYPE", mod, fn, getattr(node, "line", 1), node, "type expression", str(node), "Provide a valid NEX-0 type.")
        return None

    def load_source(self, src: str, path: str = "<memory>") -> Optional[ModuleIR]:
        ast = parse(src)
        if not ast.items or not self._is_sym(ast.items[0]) or ast.items[0].val != "mod" or len(ast.items) < 2:
            self.err(
                "E_INVALID_MODULE",
                "<root>",
                "<module>",
                ast.line,
                ast,
                "(mod <name> [@nostd] ...)",
                str(ast),
                "Wrap module inside (mod <name> ...).",
            )
            return None
        if not self._is_sym(ast.items[1]):
            self.err(
                "E_INVALID_MODULE",
                "<root>",
                "<module>",
                ast.line,
                ast.items[1],
                "module identifier",
                str(ast.items[1]),
                "Provide a valid module symbol after 'mod'.",
            )
            return None

        mname = str(ast.items[1].val)
        if mname in self.modules:
            self.err(
                "E_DUPLICATE_SYMBOL",
                mname,
                "<module>",
                ast.line,
                ast.items[1],
                "unique module name in workspace",
                mname,
                f"Rename duplicate module '{mname}'.",
            )
            return None
        nostd = False
        idx = 2
        if idx < len(ast.items) and self._is_sym(ast.items[idx]) and ast.items[idx].val == "@nostd":
            nostd = True
            idx += 1

        mir = ModuleIR(name=mname, path=path, nostd=nostd, raw_source=src)
        raw_items: List[Any] = []

        for item in ast.items[idx:]:
            if not isinstance(item, SList) or not item.items:
                self.err(
                    "E_EMPTY_FORM",
                    mname,
                    "<module>",
                    getattr(item, "line", ast.line),
                    item,
                    "non-empty top-level form",
                    str(item),
                    "Remove empty () or malformed top-level token.",
                )
                continue
            if not self._is_sym(item.items[0]):
                self.err(
                    "E_INVALID_TOPLEVEL",
                    mname,
                    "<module>",
                    item.line,
                    item,
                    "use | intent | invariant | struct | struct-soa | union | fn | export-fn",
                    str(item.items[0]),
                    "Use a valid NEX-0 top-level declaration.",
                )
                continue
            head = str(item.items[0].val)
            if head == "use":
                if self._require_arity(item, exact=2, mod=mname, fn="<module>", usage="(use <module>)"):
                    if self._is_sym(item.items[1]):
                        mir.uses.append(str(item.items[1].val))
                    else:
                        self.err("E_INVALID_USE", mname, "<module>", item.line, item.items[1], "module symbol", str(item.items[1]), "Use (use <module_name>).")
            elif head == "intent":
                if self._require_arity(item, exact=2, mod=mname, fn="<module>", usage='(intent "...")'):
                    arg = item.items[1]
                    if isinstance(arg, Atom) and arg.kind == "STRING":
                        mir.intents.append(arg.val)
                    else:
                        self.err(
                            "E_INVALID_INTENT",
                            mname,
                            "<module>",
                            item.line,
                            arg,
                            "string literal",
                            str(arg),
                            'Use (intent "...") with a string argument.',
                        )
            elif head == "invariant":
                if self._require_arity(item, exact=2, mod=mname, fn="<module>", usage='(invariant "...")'):
                    arg = item.items[1]
                    if isinstance(arg, Atom) and arg.kind == "STRING":
                        mir.invariants.append(arg.val)
                    else:
                        self.err(
                            "E_INVALID_INVARIANT",
                            mname,
                            "<module>",
                            item.line,
                            arg,
                            "string literal",
                            str(arg),
                            'Use (invariant "...") with a string argument.',
                        )
            elif head in ("struct", "struct-soa"):
                is_soa = head == "struct-soa"
                if not self._require_arity(item, min_n=3, mod=mname, fn="<module>", usage=f"({head} <Name> (<field> <type>)...)"):
                    continue
                if not self._is_sym(item.items[1]):
                    self.err("E_INVALID_STRUCT", mname, "<module>", item.line, item.items[1], "struct name", str(item.items[1]), "Use a valid identifier.")
                    continue
                sname = str(item.items[1].val)
                if sname in self.all_structs or sname in self.all_unions or sname in SCALAR_TYPES:
                    self.err("E_DUPLICATE_SYMBOL", mname, "<module>", item.line, item.items[1], "unique type name", sname, f"Rename duplicate type '{sname}'.")
                    continue
                packed = False
                f_start = 2
                if not is_soa and f_start < len(item.items) and self._is_sym(item.items[f_start]) and item.items[f_start].val == "@packed":
                    packed = True
                    f_start += 1
                fields: List[Tuple[str, str]] = []
                seen_f: Set[str] = set()
                for fl in item.items[f_start:]:
                    if not isinstance(fl, SList) or not self._require_arity(fl, exact=2, mod=mname, fn=sname, usage="(<field> <scalar_type>)"):
                        continue
                    if not self._is_sym(fl.items[0]) or not self._is_sym(fl.items[1]):
                        self.err("E_INVALID_FIELD", mname, sname, fl.line, fl, "(<name> <type>)", str(fl), "Field must be (name scalar_type).")
                        continue
                    fnm, fty = str(fl.items[0].val), str(fl.items[1].val)
                    if fty not in SCALAR_TYPES - {"void"}:
                        self.err(
                            "E_INVALID_FIELD_TYPE",
                            mname,
                            sname,
                            fl.line,
                            fl,
                            "scalar type (u8/i32/i64/f32/f64/bool)",
                            fty,
                            "Struct fields must be fixed-size non-void scalar types.",
                        )
                        continue
                    if fnm in seen_f:
                        self.err("E_DUPLICATE_FIELD", mname, sname, fl.line, fl, "unique field name", fnm, f"Rename duplicate field '{fnm}'.")
                        continue
                    seen_f.add(fnm)
                    fields.append((fnm, fty))
                if not fields:
                    self.err("E_EMPTY_STRUCT", mname, sname, item.line, item, "at least 1 field", "0 fields", "Add at least one (field type) pair.")
                    continue
                sdef = StructDef(sname, mname, fields, packed, is_soa, item.line, item)
                mir.structs[sname] = sdef
                self.all_structs[sname] = sdef
            elif head == "union":
                if not self._require_arity(item, min_n=3, mod=mname, fn="<module>", usage="(union <Name> (<Variant> <scalar_type>)...)"):
                    continue
                if not self._is_sym(item.items[1]):
                    self.err("E_INVALID_UNION", mname, "<module>", item.line, item.items[1], "union name", str(item.items[1]), "Use a valid identifier.")
                    continue
                uname = str(item.items[1].val)
                if uname in self.all_unions or uname in self.all_structs or uname in SCALAR_TYPES:
                    self.err("E_DUPLICATE_SYMBOL", mname, "<module>", item.line, item.items[1], "unique type name", uname, f"Rename duplicate type '{uname}'.")
                    continue
                variants: List[Tuple[str, str]] = []
                seen_v: Set[str] = set()
                for vt in item.items[2:]:
                    if not isinstance(vt, SList) or not self._require_arity(vt, exact=2, mod=mname, fn=uname, usage="(<Variant> <scalar_type>)"):
                        continue
                    if not self._is_sym(vt.items[0]) or not self._is_sym(vt.items[1]):
                        self.err("E_INVALID_VARIANT", mname, uname, vt.line, vt, "(<Variant> <type>)", str(vt), "Variant must be (Name scalar_type).")
                        continue
                    vnm, vty = str(vt.items[0].val), str(vt.items[1].val)
                    if vty not in SCALAR_TYPES - {"void"}:
                        self.err(
                            "E_INVALID_FIELD_TYPE",
                            mname,
                            uname,
                            vt.line,
                            vt,
                            "scalar payload type (u8/i32/i64/f32/f64/bool)",
                            vty,
                            "Union variant payloads must be fixed-size scalar types.",
                        )
                        continue
                    if vnm in seen_v:
                        self.err("E_DUPLICATE_VARIANT", mname, uname, vt.line, vt, "unique variant name", vnm, f"Rename duplicate variant '{vnm}'.")
                        continue
                    seen_v.add(vnm)
                    variants.append((vnm, vty))
                if not variants:
                    self.err("E_EMPTY_UNION", mname, uname, item.line, item, "at least 1 variant", "0 variants", "Add at least one (Variant type) pair.")
                    continue
                udef = UnionDef(uname, mname, variants, item.line, item)
                mir.unions[uname] = udef
                self.all_unions[uname] = udef
            elif head in ("fn", "export-fn"):
                raw_items.append(item)
            else:
                self.err(
                    "E_UNKNOWN_TOPLEVEL",
                    mname,
                    "<module>",
                    item.line,
                    item,
                    "use | intent | invariant | struct | struct-soa | union | fn | export-fn",
                    head,
                    f"Unknown top-level directive '{head}'.",
                )

        mir._raw_items = raw_items
        self.modules[mname] = mir
        return mir

    def load_directory(self, workspace_dir: str) -> None:
        ws = os.path.abspath(workspace_dir)
        if not os.path.isdir(ws):
            self.err("E_DIR_NOT_FOUND", "<workspace>", "<init>", 1, ws, "existing directory", ws, "Provide a valid existing workspace_dir path.")
            return
        files = sorted(
            f for f in os.listdir(ws)
            if f.endswith(".nex") and not f.endswith(".nex.sig")
        )
        if not files:
            # Backward-compatible fallback for AXIR v0.7 directories
            files = sorted(
                f for f in os.listdir(ws)
                if f.endswith(".axir") and not f.endswith(".axir.sig")
            )
        if not files:
            self.err("E_NO_FILES", "<workspace>", "<init>", 1, ws, "at least one .nex file", "0 files", "Place .nex modules in workspace_dir.")
            return
        for fname in files:
            fpath = os.path.join(ws, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                self.load_source(f.read(), path=fpath)

    def _topo_sort(self) -> None:
        visited: Dict[str, int] = {}
        order: List[str] = []

        def dfs(m: str) -> None:
            visited[m] = 1
            for dep in self.modules[m].uses:
                if dep not in self.modules:
                    self.err(
                        "E_UNKNOWN_MODULE",
                        m,
                        "<module>",
                        1,
                        f"(use {dep})",
                        "existing module in workspace",
                        dep,
                        f"Create {dep}.nex or remove (use {dep}).",
                    )
                    continue
                if visited.get(dep) == 1:
                    self.err("E_CYCLE", m, "<module>", 1, f"{m} -> {dep}", "acyclic module graph", "cycle", f"Break circular dependency between {m} and {dep}.")
                    continue
                if visited.get(dep, 0) == 0:
                    dfs(dep)
            visited[m] = 2
            order.append(m)

        for mname in sorted(self.modules.keys()):
            if visited.get(mname, 0) == 0:
                dfs(mname)
        self.topo_order = order

    def _parse_fn_signatures(self) -> None:
        for mname in self.topo_order:
            mir = self.modules[mname]
            for item in mir._raw_items:
                head = str(item.items[0].val)
                exported = head == "export-fn"
                if not self._require_arity(
                    item,
                    min_n=6,
                    mod=mname,
                    fn="<fn>",
                    usage=f"({head} <name> <@pure|@par> (<params>...) <ret_type> <body...>)",
                ):
                    continue
                if not self._is_sym(item.items[1]):
                    self.err("E_INVALID_FN", mname, "<fn>", item.line, item.items[1], "function name", str(item.items[1]), "Provide valid function identifier.")
                    continue
                fname = str(item.items[1].val)
                if fname in self.all_fns:
                    self.err("E_DUPLICATE_SYMBOL", mname, fname, item.line, item.items[1], "unique function name", fname, f"Rename duplicate function '{fname}'.")
                    continue
                if not self._is_sym(item.items[2]) or item.items[2].val not in ("@pure", "@par"):
                    self.err("E_INVALID_EFFECT", mname, fname, item.line, item.items[2], "@pure or @par", str(item.items[2]), "Specify @pure or @par effect tag.")
                    continue
                effect = str(item.items[2].val)
                if not isinstance(item.items[3], SList):
                    self.err("E_INVALID_PARAMS", mname, fname, item.line, item.items[3], "parameter list (...)", str(item.items[3]), "Wrap parameters in parentheses.")
                    continue

                params: List[Param] = []
                seen_params: Set[str] = set()
                used_structs: Set[str] = set()
                used_unions: Set[str] = set()
                for pnode in item.items[3].items:
                    if not isinstance(pnode, SList) or not self._require_arity(pnode, exact=3, mod=mname, fn=fname, usage="(<name> <val|ref|mut> <type>)"):
                        continue
                    if not self._is_sym(pnode.items[0]) or not self._is_sym(pnode.items[1]):
                        self.err("E_INVALID_PARAM", mname, fname, pnode.line, pnode, "(<name> <mode> <type>)", str(pnode), "Use (param_name val|ref|mut Type).")
                        continue
                    pname = str(pnode.items[0].val)
                    if pname in seen_params:
                        self.err("E_DUPLICATE_PARAM", mname, fname, pnode.line, pnode.items[0], "unique parameter name", pname, f"Rename duplicate parameter '{pname}'.")
                        continue
                    seen_params.add(pname)
                    pmode = str(pnode.items[1].val)
                    if pmode not in ("val", "ref", "mut"):
                        self.err("E_INVALID_MODE", mname, fname, pnode.line, pnode.items[1], "val | ref | mut", pmode, "Use val, ref, or mut.")
                        continue
                    pty = self._parse_type(pnode.items[2], mname, fname)
                    if pty is None:
                        continue
                    if pty.is_buf() and pmode == "val":
                        self.err("E_BUF_MODE", mname, fname, pnode.line, pnode, "ref or mut for buffer", "val", "Buffers must use ref or mut mode.")
                    if not pty.is_buf() and pty.name == "void":
                        self.err("E_INVALID_TYPE", mname, fname, pnode.line, pnode.items[2], "non-void parameter type", "void", "Parameters cannot have type void.")
                        continue
                    if not pty.is_buf() and pty.name in self.all_structs and self.all_structs[pty.name].is_soa:
                        self.err("E_SOA_MISUSE", mname, fname, pnode.line, pnode.items[2], f"(buf {pty.name})", pty.name, f"Pass @soa struct '{pty.name}' as (buf {pty.name}) with ref or mut mode.")
                        continue
                    if pty.elem in self.all_structs:
                        used_structs.add(pty.elem)
                    elif pty.name in self.all_structs:
                        used_structs.add(pty.name)
                    if pty.elem in self.all_unions:
                        used_unions.add(pty.elem)
                    elif pty.name in self.all_unions:
                        used_unions.add(pty.name)
                    params.append(Param(pname, pmode, pty))

                ret_ty = self._parse_type(item.items[4], mname, fname)
                if ret_ty is None:
                    continue
                if ret_ty.is_buf():
                    self.err("E_INVALID_RETURN_TYPE", mname, fname, item.line, item.items[4], "scalar, struct, union, or void", str(ret_ty), "Functions in @nostd cannot return buffers; write into a mut (buf T) parameter instead.")
                    continue
                if ret_ty.name in self.all_structs and self.all_structs[ret_ty.name].is_soa:
                    self.err("E_SOA_MISUSE", mname, fname, item.line, item.items[4], "non-SoA return type", ret_ty.name, f"@soa struct '{ret_ty.name}' cannot be returned by value; mutate a (buf {ret_ty.name}) parameter.")
                    continue
                if ret_ty.name in self.all_structs:
                    used_structs.add(ret_ty.name)
                if ret_ty.name in self.all_unions:
                    used_unions.add(ret_ty.name)

                intents: List[str] = []
                invariants: List[str] = []
                body: List[Any] = []
                for bnode in item.items[5:]:
                    if isinstance(bnode, SList) and bnode.items and self._is_sym(bnode.items[0]):
                        bhead = str(bnode.items[0].val)
                        if bhead == "intent":
                            if self._require_arity(bnode, exact=2, mod=mname, fn=fname, usage='(intent "...")'):
                                arg = bnode.items[1]
                                if isinstance(arg, Atom) and arg.kind == "STRING":
                                    intents.append(arg.val)
                                else:
                                    self.err(
                                        "E_INVALID_INTENT",
                                        mname,
                                        fname,
                                        bnode.line,
                                        arg,
                                        "string literal",
                                        str(arg),
                                        'Use (intent "...") with a string argument.',
                                    )
                            continue
                        if bhead == "invariant":
                            if self._require_arity(bnode, exact=2, mod=mname, fn=fname, usage='(invariant "...")'):
                                arg = bnode.items[1]
                                if isinstance(arg, Atom) and arg.kind == "STRING":
                                    invariants.append(arg.val)
                                else:
                                    self.err(
                                        "E_INVALID_INVARIANT",
                                        mname,
                                        fname,
                                        bnode.line,
                                        arg,
                                        "string literal",
                                        str(arg),
                                        'Use (invariant "...") con un argumento string.',
                                    )
                            continue
                    body.append(bnode)

                fsig = FnSig(
                    name=fname,
                    module=mname,
                    effect=effect,
                    params=params,
                    ret_type=ret_ty,
                    body=body,
                    line=item.line,
                    raw_node=item,
                    exported=exported,
                    intents=intents,
                    invariants=invariants,
                    used_structs=used_structs,
                    used_unions=used_unions,
                )
                mir.fns[fname] = fsig
                self.all_fns[fname] = fsig

    def _check_expr(
        self,
        node: Any,
        env: Dict[str, Tuple[AxType, bool]],
        fsig: FnSig,
    ) -> Optional[AxType]:
        mod, fn = fsig.module, fsig.name
        if isinstance(node, Atom):
            if node.kind == "INT":
                return AxType("i64")
            if node.kind == "FLOAT":
                return AxType("f64")
            if node.kind == "SYM":
                s = str(node.val)
                if s in ("true", "false"):
                    return AxType("bool")
                if s in env:
                    return env[s][0]
                self.err("E_UNDEFINED_VAR", mod, fn, node.line, node, "defined variable", s, f"Declare '{s}' with (let ...) or (var ...) or add as parameter.")
                return None
            self.err("E_UNEXPECTED_LITERAL", mod, fn, node.line, node, "numeric, bool, or symbol expression", str(node), "Strings are not valid inside @nostd compute expressions.")
            return None

        if not isinstance(node, SList) or not node.items:
            self.err("E_EMPTY_EXPR", mod, fn, getattr(node, "line", fsig.line), node, "non-empty expression", "()", "Remove empty parentheses ().")
            return None

        if not self._is_sym(node.items[0]):
            self.err("E_INVALID_OP", mod, fn, node.line, node.items[0], "operator symbol", str(node.items[0]), "First element of S-expression must be an operator.")
            return None

        op = str(node.items[0].val)

        # Scalar casts: (u8 x), (i32 x), (i64 x), (f32 x), (f64 x), (bool x)
        if op in SCALAR_TYPES - {"void"}:
            if not self._require_arity(node, exact=2, mod=mod, fn=fn, usage=f"({op} <expr>)"):
                return None
            inner_t = self._check_expr(node.items[1], env, fsig)
            if inner_t and (inner_t.is_buf() or inner_t.name not in SCALAR_TYPES - {"void"}):
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "non-void scalar expression", str(inner_t), f"Cannot cast '{inner_t}' directly to scalar '{op}'.")
            return AxType(op)

        # Unary boolean not
        if op == "not":
            if not self._require_arity(node, exact=2, mod=mod, fn=fn, usage="(not <bool_expr>)"):
                return None
            t = self._check_expr(node.items[1], env, fsig)
            if t and t.name != "bool":
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node, "bool", str(t), "Operator 'not' expects a bool expression.")
            return AxType("bool")

        # Binary boolean and / or
        if op in ("and", "or"):
            if not self._require_arity(node, exact=3, mod=mod, fn=fn, usage=f"({op} <bool_a> <bool_b>)"):
                return None
            ta = self._check_expr(node.items[1], env, fsig)
            tb = self._check_expr(node.items[2], env, fsig)
            if ta and ta.name != "bool":
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "bool", str(ta), f"'{op}' operands must be bool.")
            if tb and tb.name != "bool":
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[2], "bool", str(tb), f"'{op}' operands must be bool.")
            return AxType("bool")

        # Arithmetic + - * / % max min
        if op in ("+", "-", "*", "/", "%", "max", "min"):
            if not self._require_arity(node, exact=3, mod=mod, fn=fn, usage=f"({op} <a> <b>)"):
                return None
            ta = self._check_expr(node.items[1], env, fsig)
            tb = self._check_expr(node.items[2], env, fsig)
            if ta is None or tb is None:
                return None
            if op == "%" and (ta.name not in INT_TYPES or tb.name not in INT_TYPES):
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node, "integer operands (u8/i32/i64)", f"{ta}, {tb}", "Modulo '%' only supports integer types.")
                return None
            if ta.name not in NUMERIC_TYPES or tb.name not in NUMERIC_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node, "numeric operands", f"{ta}, {tb}", f"Operator '{op}' requires numeric operands.")
                return None
            if ta.name != tb.name:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node, f"matching types ({ta})", f"{ta} and {tb}", f"Cast explicitly, e.g. ({ta} ...).")
                return ta
            return ta

        # FMA
        if op == "fma":
            if not self._require_arity(node, exact=4, mod=mod, fn=fn, usage="(fma <a> <b> <c>)"):
                return None
            ta = self._check_expr(node.items[1], env, fsig)
            tb = self._check_expr(node.items[2], env, fsig)
            tc = self._check_expr(node.items[3], env, fsig)
            if ta and ta.name not in FLOAT_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node, "f32 or f64", str(ta), "fma requires float operands.")
            if ta and tb and tc and not (ta == tb == tc):
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node, f"all {ta}", f"{ta}, {tb}, {tc}", "Ensure all 3 fma arguments share the same float type.")
            return ta

        # Comparisons
        if op in ("==", "!=", "<", "<=", ">", ">="):
            if not self._require_arity(node, exact=3, mod=mod, fn=fn, usage=f"({op} <a> <b>)"):
                return None
            ta = self._check_expr(node.items[1], env, fsig)
            tb = self._check_expr(node.items[2], env, fsig)
            if ta and tb:
                allowed = NUMERIC_TYPES if op in ("<", "<=", ">", ">=") else (NUMERIC_TYPES | {"bool"})
                if ta.is_buf() or ta.name not in allowed:
                    self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "comparable scalar type", str(ta), f"Operator '{op}' only supports scalar operands.")
                elif ta != tb:
                    self.err("E_TYPE_MISMATCH", mod, fn, node.line, node, f"matching types ({ta})", f"{ta} vs {tb}", f"Cast operands to match type '{ta}'.")
            return AxType("bool")

        # Conditional expression: (if cond then else)
        if op == "if":
            if not self._require_arity(node, exact=4, mod=mod, fn=fn, usage="(if <cond> <then_expr> <else_expr>)"):
                return None
            tc = self._check_expr(node.items[1], env, fsig)
            if tc and tc.name != "bool":
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "bool", str(tc), "Condition of (if ...) must be bool.")
            tt = self._check_expr(node.items[2], env, fsig)
            te = self._check_expr(node.items[3], env, fsig)
            if tt and te and tt != te:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node, f"matching branch types ({tt})", f"{tt} vs {te}", "Both branches of (if ...) must return the same type.")
            return tt

        # Buffer load: (load buf idx)
        if op == "load":
            if not self._require_arity(node, exact=3, mod=mod, fn=fn, usage="(load <buf> <idx>)"):
                return None
            tb = self._check_expr(node.items[1], env, fsig)
            ti = self._check_expr(node.items[2], env, fsig)
            if tb is None or not tb.is_buf():
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "(buf T)", str(tb), "First argument to (load ...) must be a buffer.")
                return None
            if tb.elem in self.all_structs and self.all_structs[tb.elem].is_soa:
                self.err("E_SOA_MISUSE", mod, fn, node.line, node.items[1], "(field <soa_buf> <idx> <field>)", f"(load {node.items[1]} ...)", f"@soa buffer '{tb.elem}' must be read column-wise via (field <buf> <idx> <field>).")
                return None
            if ti and ti.name not in INT_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[2], "integer index", str(ti), "Buffer index must be i32 or i64.")
            return AxType(tb.elem)

        # Field access: (field buf idx fname) OR (field struct_val fname)
        if op == "field":
            if len(node.items) == 4:
                if not self._is_sym(node.items[3]):
                    self.err("E_INVALID_FIELD", mod, fn, node.line, node.items[3], "field name", str(node.items[3]), "Use (field <buf> <idx> <field_name>).")
                    return None
                tb = self._check_expr(node.items[1], env, fsig)
                ti = self._check_expr(node.items[2], env, fsig)
                fname_s = str(node.items[3].val)
                if tb is None or not tb.is_buf() or tb.elem not in self.all_structs:
                    self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "(buf StructName)", str(tb), "Indexed field access requires a buffer of structs.")
                    return None
                if ti and ti.name not in INT_TYPES:
                    self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[2], "integer index", str(ti), "Buffer index must be integer.")
                sdef = self.all_structs[tb.elem]
                fsig.used_structs.add(sdef.name)
                fty = sdef.field_type(fname_s)
                if fty is None:
                    self.err("E_UNKNOWN_FIELD", mod, fn, node.line, node, f"field of {sdef.name}", fname_s, f"Valid fields: {[k for k, _ in sdef.fields]}")
                    return None
                return AxType(fty)
            elif len(node.items) == 3:
                if not self._is_sym(node.items[2]):
                    self.err("E_INVALID_FIELD", mod, fn, node.line, node.items[2], "field name", str(node.items[2]), "Use (field <struct_val> <field_name>).")
                    return None
                ts = self._check_expr(node.items[1], env, fsig)
                fname_s = str(node.items[2].val)
                if ts is None or ts.is_buf() or ts.name not in self.all_structs:
                    self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "struct value", str(ts), "Use (field <buf> <idx> <field>) for buffers or (field <val> <field>) for struct values.")
                    return None
                sdef = self.all_structs[ts.name]
                fsig.used_structs.add(sdef.name)
                fty = sdef.field_type(fname_s)
                if fty is None:
                    self.err("E_UNKNOWN_FIELD", mod, fn, node.line, node, f"field of {sdef.name}", fname_s, f"Valid fields: {[k for k, _ in sdef.fields]}")
                    return None
                return AxType(fty)
            else:
                self._require_arity(node, exact=4, mod=mod, fn=fn, usage="(field <buf> <idx> <field>) or (field <val> <field>)")
                return None

        # Struct constructor: (struct-init StructName f1 f2 ...)
        if op == "struct-init":
            if not self._require_arity(node, min_n=3, mod=mod, fn=fn, usage="(struct-init <StructName> <field_exprs...>)"):
                return None
            if not self._is_sym(node.items[1]) or str(node.items[1].val) not in self.all_structs:
                self.err("E_UNKNOWN_STRUCT", mod, fn, node.line, node.items[1], "declared struct", str(node.items[1]), "Declare the struct before using struct-init.")
                return None
            sdef = self.all_structs[str(node.items[1].val)]
            if sdef.is_soa:
                self.err("E_SOA_MISUSE", mod, fn, node.line, node, "AoS (struct ...)", f"struct-soa {sdef.name}", f"'{sdef.name}' is a @soa columnar buffer; mutate columns via (set-field ...).")
                return None
            fsig.used_structs.add(sdef.name)
            args = node.items[2:]
            if len(args) != len(sdef.fields):
                self.err(
                    "E_ARITY_MISMATCH",
                    mod,
                    fn,
                    node.line,
                    node,
                    f"{len(sdef.fields)} field values for {sdef.name}",
                    f"{len(args)} values",
                    f"Pass values for fields: {[k for k, _ in sdef.fields]}",
                )
                return AxType(sdef.name)
            for (fk, fty), arg in zip(sdef.fields, args):
                at = self._check_expr(arg, env, fsig)
                if at and at.name != fty:
                    self.err("E_TYPE_MISMATCH", mod, fn, node.line, arg, f"{fty} (for field {fk})", str(at), f"Cast value to ({fty} ...).")
            return AxType(sdef.name)

        # Union constructor: (union-init UnionName Variant expr)
        if op == "union-init":
            if not self._require_arity(node, exact=4, mod=mod, fn=fn, usage="(union-init <UnionName> <Variant> <payload_expr>)"):
                return None
            if not self._is_sym(node.items[1]) or str(node.items[1].val) not in self.all_unions:
                self.err("E_UNKNOWN_UNION", mod, fn, node.line, node.items[1], "declared union", str(node.items[1]), "Declare the union before using union-init.")
                return None
            udef = self.all_unions[str(node.items[1].val)]
            fsig.used_unions.add(udef.name)
            if not self._is_sym(node.items[2]):
                self.err("E_INVALID_VARIANT", mod, fn, node.line, node.items[2], "variant name", str(node.items[2]), "Specify variant identifier.")
                return AxType(udef.name)
            vname = str(node.items[2].val)
            vty = udef.variant_type(vname)
            if vty is None:
                self.err("E_UNKNOWN_VARIANT", mod, fn, node.line, node.items[2], f"variant of {udef.name}", vname, f"Valid variants: {[k for k, _ in udef.variants]}")
                return AxType(udef.name)
            pt = self._check_expr(node.items[3], env, fsig)
            if pt and pt.name != vty:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[3], vty, str(pt), f"Variant {udef.name}::{vname} expects payload of type {vty}.")
            return AxType(udef.name)

        # Function call: (call fname arg1 ...)
        if op == "call":
            if not self._require_arity(node, min_n=2, mod=mod, fn=fn, usage="(call <fn_name> <args...>)"):
                return None
            if not self._is_sym(node.items[1]):
                self.err("E_INVALID_CALL", mod, fn, node.line, node.items[1], "function symbol", str(node.items[1]), "Pass function name as symbol.")
                return None
            callee_name = str(node.items[1].val)
            if callee_name not in self.all_fns:
                self.err("E_UNKNOWN_FN", mod, fn, node.line, node.items[1], "defined function", callee_name, f"Define '{callee_name}' or import its module via (use ...).")
                return None
            callee = self.all_fns[callee_name]
            fsig.callees.add(callee_name)
            if fsig.effect == "@pure" and callee.effect == "@par":
                self.err(
                    "E_PURE_CALLS_PAR",
                    mod,
                    fn,
                    node.line,
                    node,
                    "@pure function must not call @par function",
                    f"{callee_name} is @par",
                    f"Change '{fsig.name}' to @par or '{callee_name}' to @pure.",
                )
            args = node.items[2:]
            if len(args) != len(callee.params):
                self.err(
                    "E_ARITY_MISMATCH",
                    mod,
                    fn,
                    node.line,
                    node,
                    f"{len(callee.params)} arguments for {callee_name}",
                    f"{len(args)} arguments",
                    f"Expected signature: {callee.to_sig()}",
                )
                return callee.ret_type
            for p, a in zip(callee.params, args):
                at = self._check_expr(a, env, fsig)
                if at and at != p.ty:
                    self.err("E_TYPE_MISMATCH", mod, fn, node.line, a, str(p.ty), str(at), f"Argument '{p.name}' of {callee_name} expects {p.ty}.")
                elif p.ty.is_buf() and p.mode == "mut" and self._is_sym(a) and str(a.val) in env and not env[str(a.val)][1]:
                    self.err("E_IMMUTABLE_BUF", mod, fn, node.line, a, f"mut {p.ty}", f"ref {p.ty}", f"Parameter '{p.name}' of '{callee_name}' is mut; pass a mut buffer.")
            # No-aliasing: same buffer must not be passed to mut + ref/mut params.
            for i in range(len(callee.params)):
                for j in range(i + 1, len(callee.params)):
                    p1, p2 = callee.params[i], callee.params[j]
                    a1, a2 = args[i], args[j]
                    if not (p1.ty.is_buf() and p2.ty.is_buf()):
                        continue
                    if not (p1.mode == "mut" or p2.mode == "mut"):
                        continue
                    if self._is_sym(a1) and self._is_sym(a2) and str(a1.val) == str(a2.val):
                        self.err(
                            "E_BUFFER_ALIASING",
                            mod,
                            fn,
                            node.line,
                            node,
                            "distinct buffers for mut and ref/mut params",
                            f"{p1.name} ({p1.mode}) and {p2.name} ({p2.mode}) alias '{str(a1.val)}'",
                            f"Pass different buffers to '{callee_name}'.",
                        )
            return callee.ret_type

        self.err("E_UNKNOWN_EXPR", mod, fn, node.line, node, "valid NEX-0 expression", op, f"Unknown expression operator '{op}'.")
        return None

    def _check_stmt(
        self,
        node: Any,
        env: Dict[str, Tuple[AxType, bool]],
        fsig: FnSig,
        in_par_for: bool = False,
        par_for_idx: Optional[str] = None,
    ) -> None:
        mod, fn = fsig.module, fsig.name
        if not isinstance(node, SList) or not node.items or not self._is_sym(node.items[0]):
            self.err("E_INVALID_STMT", mod, fn, getattr(node, "line", fsig.line), node, "valid statement S-expression", str(node), "Statements must be non-empty forms like (let ...), (set ...), (for ...), (match ...), (ret ...).")
            return
        op = str(node.items[0].val)

        if op in ("let", "var"):
            if not self._require_arity(node, exact=4, mod=mod, fn=fn, usage=f"({op} <name> <type> <expr>)"):
                return
            if not self._is_sym(node.items[1]):
                self.err("E_INVALID_BINDING", mod, fn, node.line, node.items[1], "variable name", str(node.items[1]), "Use valid identifier.")
                return
            vname = str(node.items[1].val)
            vty = self._parse_type(node.items[2], mod, fn)
            if vty and (vty.is_buf() or vty.name == "void"):
                self.err("E_INVALID_BINDING_TYPE", mod, fn, node.line, node.items[2], "scalar, struct, or union value type", str(vty), "Local variables cannot have void or buffer type.")
                return
            if vty and vty.name in self.all_structs and self.all_structs[vty.name].is_soa:
                self.err("E_SOA_MISUSE", mod, fn, node.line, node.items[2], "non-SoA value type", vty.name, f"@soa struct '{vty.name}' cannot be bound as a scalar value.")
                return
            ety = self._check_expr(node.items[3], env, fsig)
            if vty and ety and vty != ety:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[3], str(vty), str(ety), f"Cast initializer to ({vty} ...).")
            if vty:
                if vty.name in self.all_structs:
                    fsig.used_structs.add(vty.name)
                if vty.name in self.all_unions:
                    fsig.used_unions.add(vty.name)
                env[vname] = (vty, op == "var")
            return

        if op == "set":
            if not self._require_arity(node, exact=3, mod=mod, fn=fn, usage="(set <var> <expr>)"):
                return
            if not self._is_sym(node.items[1]):
                self.err("E_INVALID_SET", mod, fn, node.line, node.items[1], "mutable variable name", str(node.items[1]), "Pass mutable variable symbol.")
                return
            vname = str(node.items[1].val)
            if vname not in env:
                self.err("E_UNDEFINED_VAR", mod, fn, node.line, node.items[1], "defined var", vname, f"Declare '{vname}' with (var ...).")
                return
            vty, is_mut = env[vname]
            if in_par_for and vname != par_for_idx:
                self.err(
                    "E_SET_EXTERNAL_IN_PAR_FOR",
                    mod,
                    fn,
                    node.line,
                    node.items[1],
                    "loop-local variable only",
                    vname,
                    "Do not assign to variables captured from outside a (par-for ...).",
                )
                return
            if not is_mut:
                self.err("E_IMMUTABLE_VAR", mod, fn, node.line, node.items[1], "mutable (var ...) binding", f"immutable (let {vname})", f"Change (let {vname} ...) to (var {vname} ...).")
            ety = self._check_expr(node.items[2], env, fsig)
            if ety and ety != vty:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[2], str(vty), str(ety), f"Assigned value must match '{vname}' type {vty}.")
            return

        if op == "store":
            if not self._require_arity(node, exact=4, mod=mod, fn=fn, usage="(store <mut_buf> <idx> <val>)"):
                return
            tb = self._check_expr(node.items[1], env, fsig)
            ti = self._check_expr(node.items[2], env, fsig)
            tv = self._check_expr(node.items[3], env, fsig)
            if tb is not None and not tb.is_buf():
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "mut (buf T)", str(tb), "First argument to (store ...) must be a mutable buffer.")
                return
            if tb and tb.elem in self.all_structs and self.all_structs[tb.elem].is_soa:
                self.err("E_SOA_MISUSE", mod, fn, node.line, node.items[1], "(set-field <soa_buf> <idx> <field> <val>)", f"(store {node.items[1]} ...)", f"Use (set-field ...) to write into @soa buffer '{tb.elem}'.")
                return
            if self._is_sym(node.items[1]) and str(node.items[1].val) in env:
                _, bmut = env[str(node.items[1].val)]
                if not bmut:
                    self.err("E_IMMUTABLE_BUF", mod, fn, node.line, node.items[1], "mut buffer", "ref buffer", "Change parameter mode from ref to mut.")
            if tb and tb.is_buf() and tv and tv.name != tb.elem:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[3], str(tb.elem), str(tv), f"Buffer element type is {tb.elem}.")
            if ti and ti.name not in INT_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[2], "integer index", str(ti), "Buffer index must be integer.")
            return

        if op == "set-field":
            if not self._require_arity(node, exact=5, mod=mod, fn=fn, usage="(set-field <mut_buf> <idx> <field> <val>)"):
                return
            if self._is_sym(node.items[1]) and str(node.items[1].val) in env:
                _, bmut = env[str(node.items[1].val)]
                if not bmut:
                    self.err("E_IMMUTABLE_BUF", mod, fn, node.line, node.items[1], "mut buffer", "ref buffer", "Change buffer parameter mode to mut.")
            tb = self._check_expr(node.items[1], env, fsig)
            ti = self._check_expr(node.items[2], env, fsig)
            if not self._is_sym(node.items[3]):
                self.err("E_INVALID_FIELD", mod, fn, node.line, node.items[3], "field name", str(node.items[3]), "Provide field identifier.")
                return
            fname_s = str(node.items[3].val)
            tv = self._check_expr(node.items[4], env, fsig)
            if tb and tb.is_buf() and tb.elem in self.all_structs:
                sdef = self.all_structs[tb.elem]
                fsig.used_structs.add(sdef.name)
                fty = sdef.field_type(fname_s)
                if fty is None:
                    self.err("E_UNKNOWN_FIELD", mod, fn, node.line, node.items[3], f"field of {sdef.name}", fname_s, f"Valid fields: {[k for k, _ in sdef.fields]}")
                elif tv and tv.name != fty:
                    self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[4], fty, str(tv), f"Field {fname_s} expects {fty}.")
            else:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "(buf StructName)", str(tb), "set-field requires a mutable struct buffer.")
            if ti and ti.name not in INT_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[2], "integer index", str(ti), "Index must be integer.")
            return

        if op == "when":
            if not self._require_arity(node, min_n=3, mod=mod, fn=fn, usage="(when <bool_cond> <stmts...>)"):
                return
            tc = self._check_expr(node.items[1], env, fsig)
            if tc and tc.name != "bool":
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "bool", str(tc), "(when ...) requires a bool condition.")
            sub_env = dict(env)
            for st in node.items[2:]:
                self._check_stmt(st, sub_env, fsig)
            return

        if op in ("for", "par-for"):
            if not self._require_arity(node, min_n=5, mod=mod, fn=fn, usage=f"({op} <var> <start> <end> <stmts...>)"):
                return
            if op == "par-for" and fsig.effect != "@par":
                self.err("E_EFFECT_MISMATCH", mod, fn, node.line, node, "@par function", fsig.effect, "Mark function @par to use (par-for ...).")
            if not self._is_sym(node.items[1]):
                self.err("E_INVALID_LOOP_VAR", mod, fn, node.line, node.items[1], "loop variable", str(node.items[1]), "Use valid identifier.")
                return
            ivar = str(node.items[1].val)
            ts = self._check_expr(node.items[2], env, fsig)
            te = self._check_expr(node.items[3], env, fsig)
            if ts and ts.name not in INT_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[2], "integer", str(ts), "Loop start must be integer.")
            if te and te.name not in INT_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[3], "integer", str(te), "Loop end must be integer.")
            sub_env = dict(env)
            sub_env[ivar] = (AxType("i64"), False)
            for st in node.items[4:]:
                self._check_stmt(
                    st,
                    sub_env,
                    fsig,
                    in_par_for=(op == "par-for"),
                    par_for_idx=(ivar if op == "par-for" else None),
                )
            return

        if op in ("reduce-sum", "reduce-max"):
            if not self._require_arity(node, min_n=6, mod=mod, fn=fn, usage=f"({op} <acc_var> <idx> <start> <end> <stmts...> <expr>)"):
                return
            if not self._is_sym(node.items[1]) or not self._is_sym(node.items[2]):
                self.err("E_INVALID_REDUCE", mod, fn, node.line, node, "acc and index symbols", str(node), f"Use ({op} acc i start end expr).")
                return
            acc = str(node.items[1].val)
            ivar = str(node.items[2].val)
            if acc not in env:
                self.err("E_UNDEFINED_VAR", mod, fn, node.line, node.items[1], "defined accumulator var", acc, f"Declare (var {acc} f64 0.0) before {op}.")
                return
            acc_ty, acc_mut = env[acc]
            if not acc_mut:
                self.err("E_IMMUTABLE_VAR", mod, fn, node.line, node.items[1], "mutable var", f"let {acc}", f"Declare '{acc}' with (var ...).")
            if acc_ty.name not in NUMERIC_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "numeric accumulator", str(acc_ty), f"Accumulator '{acc}' must have numeric type.")
            ts = self._check_expr(node.items[3], env, fsig)
            te = self._check_expr(node.items[4], env, fsig)
            if ts and ts.name not in INT_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[3], "integer", str(ts), "Reduction start index must be integer.")
            if te and te.name not in INT_TYPES:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[4], "integer", str(te), "Reduction end index must be integer.")
            sub_env = dict(env)
            sub_env[ivar] = (AxType("i64"), False)
            # Support optional preamble let statements before final reduction expression
            for pre in node.items[5:-1]:
                if isinstance(pre, SList) and pre.items and self._is_sym(pre.items[0]) and str(pre.items[0].val) in ("ret", "store"):
                    self.err(
                        "E_REDUCE_PREAMBLE_STMT",
                        mod,
                        fn,
                        pre.line,
                        pre,
                        "only (let ...) bindings allowed in reduce preamble",
                        str(pre.items[0].val),
                        f"Remove ({str(pre.items[0].val)} ...) from the {op} preamble; keep only (let ...) bindings.",
                    )
                else:
                    self._check_stmt(pre, sub_env, fsig)
            et = self._check_expr(node.items[-1], sub_env, fsig)
            if et and et != acc_ty:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[-1], str(acc_ty), str(et), f"Reduction expression must match accumulator type {acc_ty}.")
            return

        # Exhaustive discriminated union pattern match:
        # (match <union_expr> (<Variant> <binding> <stmts...>) ...)
        if op == "match":
            if not self._require_arity(node, min_n=3, mod=mod, fn=fn, usage="(match <union_expr> (<Variant> <binding> <stmts...>)...)"):
                return
            tu = self._check_expr(node.items[1], env, fsig)
            if tu is None or tu.is_buf() or tu.name not in self.all_unions:
                self.err("E_TYPE_MISMATCH", mod, fn, node.line, node.items[1], "discriminated union value", str(tu), "(match ...) requires a value of a declared (union ...) type.")
                return
            udef = self.all_unions[tu.name]
            fsig.used_unions.add(udef.name)
            covered: Set[str] = set()
            for arm in node.items[2:]:
                if not isinstance(arm, SList) or not self._require_arity(arm, min_n=3, mod=mod, fn=fn, usage="(<Variant> <binding> <stmts...>)"):
                    continue
                if not self._is_sym(arm.items[0]) or not self._is_sym(arm.items[1]):
                    self.err("E_INVALID_MATCH_ARM", mod, fn, arm.line, arm, "(<Variant> <binding> <stmts...>)", str(arm), "Provide Variant and binding identifier.")
                    continue
                vname = str(arm.items[0].val)
                bname = str(arm.items[1].val)
                vty = udef.variant_type(vname)
                if vty is None:
                    self.err("E_UNKNOWN_VARIANT", mod, fn, arm.line, arm.items[0], f"variant of {udef.name}", vname, f"Valid variants: {[k for k, _ in udef.variants]}")
                    continue
                if vname in covered:
                    self.err("E_DUPLICATE_MATCH_ARM", mod, fn, arm.line, arm.items[0], "unique match arm", vname, f"Remove duplicate match arm for '{vname}'.")
                    continue
                covered.add(vname)
                arm_env = dict(env)
                arm_env[bname] = (AxType(vty), False)
                for st in arm.items[2:]:
                    self._check_stmt(st, arm_env, fsig)
            missing = [v for v, _ in udef.variants if v not in covered]
            if missing:
                self.err(
                    "E_NON_EXHAUSTIVE_MATCH",
                    mod,
                    fn,
                    node.line,
                    node,
                    f"exhaustive arms for all variants of {udef.name}",
                    f"missing {missing}",
                    f"Add match arms for missing variants: {', '.join(missing)}.",
                )
            return

        if op == "ret":
            if fsig.ret_type.name == "void":
                if len(node.items) != 1:
                    self.err("E_ARITY_MISMATCH", mod, fn, node.line, node, "(ret) for void function", str(node), "Omit return expression in void function.")
                return
            if not self._require_arity(node, exact=2, mod=mod, fn=fn, usage="(ret <expr>)"):
                return
            rt = self._check_expr(node.items[1], env, fsig)
            if rt and rt != fsig.ret_type:
                self.err("E_RETURN_TYPE_MISMATCH", mod, fn, node.line, node.items[1], str(fsig.ret_type), str(rt), f"Return expression must have type {fsig.ret_type}.")
            return

        # Expression statement (e.g. void call)
        if op == "call":
            self._check_expr(node, env, fsig)
            return

        self.err("E_UNKNOWN_STMT", mod, fn, node.line, node, "valid statement", op, f"Unknown statement '{op}'.")

    def _guarantees_return(self, stmts: List[Any]) -> bool:
        for st in stmts:
            if not isinstance(st, SList) or not st.items or not self._is_sym(st.items[0]):
                continue
            op = str(st.items[0].val)
            if op == "ret":
                return True
            if op == "match" and len(st.items) >= 3:
                arms = st.items[2:]
                if arms and all(isinstance(arm, SList) and len(arm.items) >= 3 and self._guarantees_return(arm.items[2:]) for arm in arms):
                    return True
        return False

    def verify_all(self) -> List[Diagnostic]:
        self._topo_sort()
        self._parse_fn_signatures()
        for mname in self.topo_order:
            mir = self.modules[mname]
            for fsig in mir.fns.values():
                before_errs = len(self.errors)
                env: Dict[str, Tuple[AxType, bool]] = {}
                for p in fsig.params:
                    env[p.name] = (p.ty, p.mode == "mut")
                for st in fsig.body:
                    self._check_stmt(st, env, fsig)
                if fsig.ret_type.name != "void" and len(self.errors) == before_errs and not self._guarantees_return(fsig.body):
                    self.err(
                        "E_MISSING_RETURN",
                        fsig.module,
                        fsig.name,
                        fsig.line,
                        fsig.name,
                        f"(ret <{fsig.ret_type}>) on all execution paths",
                        "missing return path",
                        f"Ensure all execution paths in '{fsig.name}' end with (ret <{fsig.ret_type}>).",
                    )
        return self.errors

    # --------------------------------------------------------------------------
    # Anti-Context-Loss: Project Map (.nex.sig) & Surgical Dependency Slicer
    # --------------------------------------------------------------------------

    def generate_project_map(self, write_sig_files: bool = False) -> Dict[str, Any]:
        orig_chars = 0
        sig_chars = 0
        sigs: Dict[str, str] = {}
        written: List[str] = []

        for mname in self.topo_order:
            mir = self.modules[mname]
            sig_text = mir.to_sig()
            sigs[mname] = sig_text
            orig_chars += len(mir.raw_source)
            sig_chars += len(sig_text)
            if write_sig_files and mir.path and os.path.exists(mir.path):
                sig_path = mir.path + ".sig"
                with open(sig_path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(sig_text)
                written.append(sig_path)

        reduction = round((1.0 - (sig_chars / max(1, orig_chars))) * 100.0, 2) if orig_chars else 0.0
        return {
            "status": "ok",
            "modules": self.topo_order,
            "original_chars": orig_chars,
            "signature_chars": sig_chars,
            "context_reduction_pct": reduction,
            "written_sig_files": written,
            "signatures": sigs,
        }

    def _extract_raw_span(self, mir: ModuleIR, node: SList) -> str:
        if mir.raw_source and 0 <= node.start_pos < node.end_pos <= len(mir.raw_source):
            return mir.raw_source[node.start_pos:node.end_pos]
        return repr(node)

    def slice_symbol(self, symbol: str) -> Dict[str, Any]:
        if not isinstance(symbol, str) or not symbol.strip():
            return {
                "status": "error",
                "error_code": "E_INVALID_ARGS",
                "symbol": str(symbol or ""),
                "message": "Symbol must be a non-empty identifier.",
                "fix_hint": "Provide a function, struct, or union symbol from nex0_project_map.",
            }
        # Function slice
        if symbol in self.all_fns:
            fsig = self.all_fns[symbol]
            mir = self.modules[fsig.module]
            struct_deps = {s: self.all_structs[s].to_sig() for s in sorted(fsig.used_structs) if s in self.all_structs}
            union_deps = {u: self.all_unions[u].to_sig() for u in sorted(fsig.used_unions) if u in self.all_unions}
            callee_sigs = {c: self.all_fns[c].to_sig() for c in sorted(fsig.callees) if c in self.all_fns}
            raw_code = self._extract_raw_span(mir, fsig.raw_node)
            return {
                "status": "ok",
                "kind": "function",
                "symbol": symbol,
                "module": fsig.module,
                "file_path": mir.path,
                "line": fsig.line,
                "span": [fsig.raw_node.start_pos, fsig.raw_node.end_pos],
                "code": raw_code,
                "used_structs": struct_deps,
                "used_unions": union_deps,
                "callee_signatures": callee_sigs,
            }
        # Struct slice
        if symbol in self.all_structs:
            sdef = self.all_structs[symbol]
            mir = self.modules[sdef.module]
            users = sorted(f.name for f in self.all_fns.values() if symbol in f.used_structs)
            return {
                "status": "ok",
                "kind": "struct",
                "symbol": symbol,
                "module": sdef.module,
                "file_path": mir.path,
                "line": sdef.line,
                "span": [sdef.raw_node.start_pos, sdef.raw_node.end_pos],
                "code": self._extract_raw_span(mir, sdef.raw_node),
                "referenced_by": users,
            }
        # Union slice
        if symbol in self.all_unions:
            udef = self.all_unions[symbol]
            mir = self.modules[udef.module]
            users = sorted(f.name for f in self.all_fns.values() if symbol in f.used_unions)
            return {
                "status": "ok",
                "kind": "union",
                "symbol": symbol,
                "module": udef.module,
                "file_path": mir.path,
                "line": udef.line,
                "span": [udef.raw_node.start_pos, udef.raw_node.end_pos],
                "code": self._extract_raw_span(mir, udef.raw_node),
                "referenced_by": users,
            }
        avail = sorted(list(self.all_fns.keys()) + list(self.all_structs.keys()) + list(self.all_unions.keys()))
        return {
            "status": "error",
            "error_code": "E_SYMBOL_NOT_FOUND",
            "symbol": symbol,
            "available_symbols": avail,
            "fix_hint": f"Symbol '{symbol}' not found. Choose one of available_symbols from nex0_project_map.",
        }


# ------------------------------------------------------------------------------
# Transactional Atomic Symbol Patcher with Exact Byte-for-Byte Rollback
# ------------------------------------------------------------------------------

def patch_symbol_in_workspace(
    workspace_dir: str,
    symbol: str,
    replacement_code: str,
    write_sig: bool = True,
) -> Dict[str, Any]:
    if not isinstance(workspace_dir, str) or not workspace_dir.strip():
        return {
            "status": "error",
            "error_code": "E_INVALID_ARGS",
            "message": "workspace_dir must be a non-empty string path.",
            "fix_hint": "Pass an existing workspace directory containing .nex modules.",
        }
    ws = os.path.abspath(workspace_dir)
    if not os.path.isdir(ws):
        return {
            "status": "error",
            "error_code": "E_DIR_NOT_FOUND",
            "message": f"Workspace directory does not exist: {ws}",
            "fix_hint": "Verify workspace_dir points to an existing folder with .nex files.",
        }
    if not isinstance(symbol, str) or not symbol.strip():
        return {
            "status": "error",
            "error_code": "E_INVALID_ARGS",
            "message": "symbol must be a non-empty identifier.",
            "fix_hint": "Pass the target function, struct, or union name to nex0_patch.",
        }
    if not isinstance(replacement_code, str) or not replacement_code.strip():
        return {
            "status": "error",
            "error_code": "E_EMPTY_CODE",
            "message": "replacement_code must be a non-empty NEX-0 definition.",
            "fix_hint": "Provide a complete (fn ...), (export-fn ...), (struct ...), (struct-soa ...), or (union ...) form.",
        }

    pv = ProjectVerifier()
    try:
        pv.load_directory(ws)
    except SyntaxError as e:
        return {
            "status": "error",
            "error_code": "E_SYNTAX",
            "message": str(e),
            "fix_hint": "Fix pre-existing syntax errors in workspace before patching.",
        }
    init_errs = pv.verify_all()
    if init_errs:
        return {
            "status": "error",
            "error_code": "E_PREEXISTING_ERRORS",
            "fix_hint": init_errs[0].hint,
            "diagnostics": [d.to_dict() for d in init_errs],
        }

    sl = pv.slice_symbol(symbol)
    if sl.get("status") != "ok":
        return sl

    file_path = sl["file_path"]
    start_pos, end_pos = sl["span"]
    kind = sl["kind"]

    with open(file_path, "rb") as bf:
        original_bytes = bf.read()
    with open(file_path, "r", encoding="utf-8") as f:
        original_text = f.read()

    # --- Fase 1: validar replacement_code en memoria (ANTES de tocar el disco) ---
    try:
        rep_node = parse_sexpr(replacement_code)
    except SyntaxError as e:
        hint = "Balance all parentheses and provide a single valid NEX-0 S-expression."
        return {
            "status": "rolled_back",
            "error_code": "E_SYNTAX",
            "symbol": symbol,
            "reason": "syntax_error",
            "fix_hint": hint,
            "diagnostics": [{"error_code": "E_SYNTAX", "message": str(e), "fix_hint": hint}],
        }
    if (
        not isinstance(rep_node, SList)
        or len(rep_node.items) < 2
        or not isinstance(rep_node.items[0], Atom)
        or not isinstance(rep_node.items[1], Atom)
    ):
        return {
            "status": "rolled_back",
            "error_code": "E_INVALID_PATCH_FORM",
            "symbol": symbol,
            "reason": "invalid_patch_form",
            "fix_hint": "replacement_code must be a single top-level (fn|export-fn|struct|struct-soa|union ...) form.",
            "diagnostics": [
                {
                    "error_code": "E_INVALID_PATCH_FORM",
                    "message": "replacement_code must be a single top-level (fn|export-fn|struct|struct-soa|union ...) form.",
                    "fix_hint": "Wrap the patched symbol in a single valid NEX-0 declaration.",
                }
            ],
        }
    rep_head = str(rep_node.items[0].val)
    if rep_head not in ("fn", "export-fn", "struct", "struct-soa", "union"):
        return {
            "status": "rolled_back",
            "error_code": "E_INVALID_PATCH_FORM",
            "symbol": symbol,
            "reason": "invalid_patch_form",
            "fix_hint": "Use one of fn, export-fn, struct, struct-soa, union as the declaration head.",
            "diagnostics": [
                {
                    "error_code": "E_INVALID_PATCH_FORM",
                    "message": f"Invalid declaration head '{rep_head}'.",
                    "fix_hint": "Use one of fn, export-fn, struct, struct-soa, union.",
                }
            ],
        }
    rep_symbol = str(rep_node.items[1].val)
    if rep_symbol != symbol:
        return {
            "status": "rolled_back",
            "error_code": "E_SYMBOL_MISMATCH",
            "symbol": symbol,
            "reason": "symbol_mismatch",
            "fix_hint": f"replacement_code declares '{rep_symbol}', but the target symbol is '{symbol}'.",
            "diagnostics": [
                {
                    "error_code": "E_SYMBOL_MISMATCH",
                    "message": f"replacement_code declares '{rep_symbol}', but the target symbol is '{symbol}'.",
                    "fix_hint": f"Make the first identifier in replacement_code match '{symbol}'.",
                }
            ],
        }
    kind_to_heads = {"function": ("fn", "export-fn"), "struct": ("struct", "struct-soa"), "union": ("union",)}
    if rep_head not in kind_to_heads.get(kind, ()):
        return {
            "status": "rolled_back",
            "error_code": "E_INVALID_PATCH_FORM",
            "symbol": symbol,
            "reason": "declaration_kind_mismatch",
            "fix_hint": f"Target '{symbol}' is a {kind}; replacement_code must start with one of {kind_to_heads.get(kind, ())}.",
            "diagnostics": [
                {
                    "error_code": "E_INVALID_PATCH_FORM",
                    "message": f"Declaration kind mismatch: target '{symbol}' is {kind}, replacement starts with '{rep_head}'.",
                    "fix_hint": f"Use a declaration head matching {kind}: {kind_to_heads.get(kind, ())}.",
                }
            ],
        }

    # --- Fase 2: construir el nuevo texto completo en memoria y verificar con ProjectVerifier ---
    new_text = original_text[:start_pos] + replacement_code.strip() + original_text[end_pos:]

    pv2 = ProjectVerifier()
    try:
        pv2.load_source(new_text, path=file_path)
    except SyntaxError as e:
        hint = "Balance all parentheses and provide a single valid NEX-0 S-expression."
        return {
            "status": "rolled_back",
            "error_code": "E_SYNTAX",
            "symbol": symbol,
            "reason": "syntax_error",
            "fix_hint": hint,
            "diagnostics": [{"error_code": "E_SYNTAX", "message": str(e), "fix_hint": hint}],
        }
    errs2 = pv2.verify_all()
    if errs2:
        return {
            "status": "rolled_back",
            "error_code": errs2[0].code,
            "symbol": symbol,
            "reason": "contract_violation",
            "fix_hint": errs2[0].hint,
            "diagnostics": [d.to_dict() for d in errs2],
        }

    # --- Fase 3: escribir de forma atomica (temporal + os.replace) solo si todo verifico ---
    pmap = pv2.generate_project_map(write_sig_files=write_sig)
    tmp_path = file_path + ".tmp.nex0"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(new_text)
        os.replace(tmp_path, file_path)
    except Exception as exc:
        hint = "Inspect replacement_code and workspace permissions."
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return {
            "status": "rolled_back",
            "error_code": "E_PATCH_ABORTED",
            "symbol": symbol,
            "reason": "internal_rollback",
            "fix_hint": hint,
            "diagnostics": [{"error_code": "E_PATCH_ABORTED", "message": str(exc), "fix_hint": hint}],
        }

    return {
        "status": "ok",
        "symbol": symbol,
        "kind": sl["kind"],
        "file_path": file_path,
        "context_reduction_pct": pmap["context_reduction_pct"],
        "written_sig_files": pmap["written_sig_files"],
    }


# ------------------------------------------------------------------------------
# Adaptive C11 / Bare-Metal / WASM Backend (32B SIMD Alignment + Multi-Version)
# ------------------------------------------------------------------------------

class AdaptiveCBackend:
    def __init__(
        self,
        pv: ProjectVerifier,
        adaptive_multiversion: bool = False,
        wasm_mode: bool = False,
    ) -> None:
        self.pv = pv
        self.adaptive_multiversion = adaptive_multiversion and not wasm_mode
        self.wasm_mode = wasm_mode

    def _is_soa_param(self, fsig: FnSig, var_name: str) -> Optional[StructDef]:
        for p in fsig.params:
            if p.name == var_name and p.ty.is_buf() and p.ty.elem in self.pv.all_structs:
                sdef = self.pv.all_structs[p.ty.elem]
                if sdef.is_soa:
                    return sdef
        return None

    def _c_type(self, ty: AxType) -> str:
        if ty.is_buf():
            return f"{C_TYPES.get(ty.elem, c_ident(ty.elem))}*"
        return C_TYPES.get(ty.name, c_ident(ty.name))

    def _c_params(self, fsig: FnSig) -> str:
        parts: List[str] = []
        for p in fsig.params:
            if p.ty.is_buf() and p.ty.elem in self.pv.all_structs and self.pv.all_structs[p.ty.elem].is_soa:
                sdef = self.pv.all_structs[p.ty.elem]
                qual = "const " if p.mode == "ref" else ""
                for fname, fty in sdef.fields:
                    parts.append(f"{qual}{C_TYPES[fty]}* restrict {c_ident(p.name)}_{c_ident(fname)}")
            elif p.ty.is_buf():
                qual = "const " if p.mode == "ref" else ""
                base = C_TYPES.get(p.ty.elem, c_ident(p.ty.elem))
                parts.append(f"{qual}{base}* restrict {c_ident(p.name)}")
            else:
                parts.append(f"{self._c_type(p.ty)} {c_ident(p.name)}")
        return ", ".join(parts) if parts else "void"

    def _c_call_args_forward(self, fsig: FnSig) -> str:
        parts: List[str] = []
        for p in fsig.params:
            if p.ty.is_buf() and p.ty.elem in self.pv.all_structs and self.pv.all_structs[p.ty.elem].is_soa:
                sdef = self.pv.all_structs[p.ty.elem]
                for fname, _ in sdef.fields:
                    parts.append(f"{c_ident(p.name)}_{c_ident(fname)}")
            else:
                parts.append(c_ident(p.name))
        return ", ".join(parts)

    def _soa_align_hints(self, fsig: FnSig, indent: str) -> List[str]:
        if self.wasm_mode:
            return []
        lines: List[str] = []
        for p in fsig.params:
            if p.ty.is_buf() and p.ty.elem in self.pv.all_structs and self.pv.all_structs[p.ty.elem].is_soa:
                sdef = self.pv.all_structs[p.ty.elem]
                qual = "const " if p.mode == "ref" else ""
                for fname, fty in sdef.fields:
                    cname = f"{c_ident(p.name)}_{c_ident(fname)}"
                    lines.append(f"{indent}{cname} = ({qual}{C_TYPES[fty]}*)__builtin_assume_aligned({cname}, 32);")
        return lines

    def _expr_is_f32(self, node: Any, env: Dict[str, str], fsig: FnSig) -> bool:
        if isinstance(node, Atom):
            if node.kind == "SYM":
                return env.get(str(node.val)) == "f32"
            return False
        if isinstance(node, SList) and node.items and isinstance(node.items[0], Atom):
            op = str(node.items[0].val)
            if op == "f32":
                return True
            if op in SCALAR_TYPES:
                return False
            if op == "field":
                if len(node.items) == 4:
                    bname = str(node.items[1].val)
                    fname = str(node.items[3].val)
                    for p in fsig.params:
                        if p.name == bname and p.ty.is_buf() and p.ty.elem in self.pv.all_structs:
                            return self.pv.all_structs[p.ty.elem].field_type(fname) == "f32"
                elif len(node.items) == 3:
                    ts = self._check_expr(node.items[1], {}, fsig)
                    return ts is not None and ts.name == "f32"
                return False
            if op == "load" and len(node.items) >= 3:
                bname = str(node.items[1].val)
                return env.get(f"buf:{bname}", "") == "f32"
            if op == "call" and len(node.items) >= 2:
                callee_name = str(node.items[1].val)
                if callee_name in self.pv.all_fns:
                    return self.pv.all_fns[callee_name].ret_type.name == "f32"
                return False
            if op == "if" and len(node.items) >= 4:
                return self._expr_is_f32(node.items[2], env, fsig) and self._expr_is_f32(node.items[3], env, fsig)
            if op in ("+", "-", "*", "/", "max", "min", "fma"):
                return any(self._expr_is_f32(ch, env, fsig) for ch in node.items[1:])
        return False

    def _resolve_union_type(self, expr_node: Any, arms: List[Any], env: Dict[str, str]) -> UnionDef:
        utype_name: Optional[str] = None
        if isinstance(expr_node, Atom) and expr_node.kind == "SYM":
            utype_name = env.get(str(expr_node.val))
        elif isinstance(expr_node, SList) and expr_node.items and isinstance(expr_node.items[0], Atom):
            eop = str(expr_node.items[0].val)
            if eop == "union-init" and len(expr_node.items) >= 2:
                utype_name = str(expr_node.items[1].val)
            elif eop == "call" and len(expr_node.items) >= 2:
                fn_n = str(expr_node.items[1].val)
                if fn_n in self.pv.all_fns:
                    utype_name = self.pv.all_fns[fn_n].ret_type.name
            elif eop == "load" and len(expr_node.items) >= 2 and isinstance(expr_node.items[1], Atom):
                b_ty = env.get(str(expr_node.items[1].val), "")
                if b_ty.startswith("buf:"):
                    utype_name = b_ty.split(":", 1)[1]
        if utype_name and utype_name in self.pv.all_unions:
            return self.pv.all_unions[utype_name]
        arm_set = {str(arm.items[0].val) for arm in arms if isinstance(arm, SList) and arm.items}
        for un in self.pv.all_unions.values():
            if {k for k, _ in un.variants} == arm_set:
                return un
        first_v = str(arms[0].items[0].val)
        for un in self.pv.all_unions.values():
            if un.variant_type(first_v) is not None:
                return un
        raise RuntimeError(f"Unable to resolve union type for match on {expr_node}")

    def _emit_expr(self, node: Any, env: Dict[str, str], fsig: FnSig) -> str:
        if isinstance(node, Atom):
            if node.kind == "INT":
                if node.val == I64_MIN:
                    return "(-9223372036854775807LL - 1LL)"
                return f"((int64_t){node.val}LL)"
            if node.kind == "FLOAT":
                return repr(node.val)
            if node.kind == "SYM":
                s = str(node.val)
                if s == "true":
                    return "true"
                if s == "false":
                    return "false"
                return c_ident(s)
        assert isinstance(node, SList)
        op = str(node.items[0].val)

        if op in SCALAR_TYPES - {"void"}:
            return f"(({C_TYPES[op]})({self._emit_expr(node.items[1], env, fsig)}))"
        if op == "not":
            return f"(!({self._emit_expr(node.items[1], env, fsig)}))"
        if op == "and":
            return f"({self._emit_expr(node.items[1], env, fsig)} && {self._emit_expr(node.items[2], env, fsig)})"
        if op == "or":
            return f"({self._emit_expr(node.items[1], env, fsig)} || {self._emit_expr(node.items[2], env, fsig)})"
        if op in ("+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">="):
            a = self._emit_expr(node.items[1], env, fsig)
            b = self._emit_expr(node.items[2], env, fsig)
            return f"({a} {op} {b})"
        if op in ("max", "min"):
            a = self._emit_expr(node.items[1], env, fsig)
            b = self._emit_expr(node.items[2], env, fsig)
            f32 = self._expr_is_f32(node, env, fsig)
            if f32:
                fn = "nex0_max_f32" if op == "max" else "nex0_min_f32"
            else:
                fn = "nex0_max_f64" if op == "max" else "nex0_min_f64"
            return f"{fn}({a}, {b})"
        if op == "fma":
            a = self._emit_expr(node.items[1], env, fsig)
            b = self._emit_expr(node.items[2], env, fsig)
            c = self._emit_expr(node.items[3], env, fsig)
            if self.wasm_mode:
                return f"(({a}) * ({b}) + ({c}))"
            f32 = self._expr_is_f32(node, env, fsig)
            if self._nostd:
                fn_fma = "nex0_fma_f32" if f32 else "nex0_fma_f64"
                return f"{fn_fma}({a}, {b}, {c})"
            fn_fma = "__builtin_fmaf" if f32 else "__builtin_fma"
            return f"{fn_fma}({a}, {b}, {c})"
        if op == "if":
            c = self._emit_expr(node.items[1], env, fsig)
            t = self._emit_expr(node.items[2], env, fsig)
            e = self._emit_expr(node.items[3], env, fsig)
            return f"(({c}) ? ({t}) : ({e}))"
        if op == "load":
            b = self._emit_expr(node.items[1], env, fsig)
            idx = self._emit_expr(node.items[2], env, fsig)
            return f"{b}[{idx}]"
        if op == "field":
            if len(node.items) == 4:
                bname = str(node.items[1].val)
                idx = self._emit_expr(node.items[2], env, fsig)
                fnm = c_ident(str(node.items[3].val))
                if self._is_soa_param(fsig, bname):
                    return f"{c_ident(bname)}_{fnm}[{idx}]"
                return f"{c_ident(bname)}[{idx}].{fnm}"
            sval = self._emit_expr(node.items[1], env, fsig)
            fnm = c_ident(str(node.items[2].val))
            return f"({sval}).{fnm}"
        if op == "struct-init":
            sname = c_ident(str(node.items[1].val))
            vals = ", ".join(self._emit_expr(a, env, fsig) for a in node.items[2:])
            return f"({sname}){{ {vals} }}"
        if op == "union-init":
            uname = str(node.items[1].val)
            vname = str(node.items[2].val)
            udef = self.pv.all_unions[uname]
            tag = udef.variant_index(vname)
            payload = self._emit_expr(node.items[3], env, fsig)
            return f"({c_ident(uname)}){{ .tag = {tag}, .data = {{ .{c_ident(vname)} = {payload} }} }}"
        if op == "call":
            cname = c_ident(str(node.items[1].val))
            cargs: List[str] = []
            for a in node.items[2:]:
                if isinstance(a, Atom) and a.kind == "SYM":
                    soa_def = self._is_soa_param(fsig, str(a.val))
                    if soa_def is not None:
                        for fnm, _ in soa_def.fields:
                            cargs.append(f"{c_ident(str(a.val))}_{c_ident(fnm)}")
                        continue
                cargs.append(self._emit_expr(a, env, fsig))
            return f"{cname}({', '.join(cargs)})"
        return "0"

    def _emit_stmt(self, node: SList, indent: int, env: Dict[str, str], fsig: FnSig) -> List[str]:
        pad = "  " * indent
        op = str(node.items[0].val)
        lines: List[str] = []

        if op in ("let", "var"):
            vname = c_ident(str(node.items[1].val))
            tname = str(node.items[2].val) if isinstance(node.items[2], Atom) else str(node.items[2])
            ctype = C_TYPES.get(tname, c_ident(tname))
            qual = "const " if op == "let" else ""
            expr = self._emit_expr(node.items[3], env, fsig)
            env[str(node.items[1].val)] = tname
            lines.append(f"{pad}{qual}{ctype} {vname} = {expr};")
        elif op == "set":
            vname = c_ident(str(node.items[1].val))
            expr = self._emit_expr(node.items[2], env, fsig)
            lines.append(f"{pad}{vname} = {expr};")
        elif op == "store":
            b = self._emit_expr(node.items[1], env, fsig)
            idx = self._emit_expr(node.items[2], env, fsig)
            val = self._emit_expr(node.items[3], env, fsig)
            lines.append(f"{pad}{b}[{idx}] = {val};")
        elif op == "set-field":
            bname = str(node.items[1].val)
            idx = self._emit_expr(node.items[2], env, fsig)
            fnm = c_ident(str(node.items[3].val))
            val = self._emit_expr(node.items[4], env, fsig)
            if self._is_soa_param(fsig, bname):
                lines.append(f"{pad}{c_ident(bname)}_{fnm}[{idx}] = {val};")
            else:
                lines.append(f"{pad}{c_ident(bname)}[{idx}].{fnm} = {val};")
        elif op == "when":
            cond = self._emit_expr(node.items[1], env, fsig)
            lines.append(f"{pad}if ({cond}) {{")
            sub = dict(env)
            for st in node.items[2:]:
                lines.extend(self._emit_stmt(st, indent + 1, sub, fsig))
            lines.append(f"{pad}}}")
        elif op in ("for", "par-for"):
            ivar = c_ident(str(node.items[1].val))
            s = self._emit_expr(node.items[2], env, fsig)
            e = self._emit_expr(node.items[3], env, fsig)
            if op == "par-for" and not self.wasm_mode and not self._nostd:
                lines.append(f"{pad}const int64_t _nex0_end = ({e});")
                lines.append(f"{pad}#if defined(_OPENMP)")
                lines.append(f"{pad}#pragma omp parallel for simd schedule(static) if((_nex0_end - ({s})) >= 16384)")
                lines.append(f"{pad}#endif")
            elif op == "for" and not self.wasm_mode and not self._nostd:
                lines.append(f"{pad}#if defined(_OPENMP)")
                lines.append(f"{pad}#pragma omp simd")
                lines.append(f"{pad}#endif")
            lines.append(f"{pad}for (int64_t {ivar} = {s}; {ivar} < ({e}); ++{ivar}) {{")
            sub = dict(env)
            sub[str(node.items[1].val)] = "i64"
            for st in node.items[4:]:
                lines.extend(self._emit_stmt(st, indent + 1, sub, fsig))
            lines.append(f"{pad}}}")
        elif op in ("reduce-sum", "reduce-max"):
            acc = c_ident(str(node.items[1].val))
            ivar = c_ident(str(node.items[2].val))
            s = self._emit_expr(node.items[3], env, fsig)
            e = self._emit_expr(node.items[4], env, fsig)
            rop = "+" if op == "reduce-sum" else "max"
            if fsig.effect == "@par" and not self.wasm_mode and not self._nostd:
                lines.append(f"{pad}const int64_t _nex0_end = ({e});")
                lines.append(f"{pad}#if defined(_OPENMP)")
                lines.append(f"{pad}#pragma omp parallel for simd reduction({rop}:{acc}) schedule(static) if((_nex0_end - ({s})) >= 16384)")
                lines.append(f"{pad}#endif")
            lines.append(f"{pad}for (int64_t {ivar} = {s}; {ivar} < ({e}); ++{ivar}) {{")
            sub = dict(env)
            sub[str(node.items[2].val)] = "i64"
            for pre in node.items[5:-1]:
                lines.extend(self._emit_stmt(pre, indent + 1, sub, fsig))
            val = self._emit_expr(node.items[-1], sub, fsig)
            if op == "reduce-sum":
                lines.append(f"{pad}  {acc} += ({val});")
            else:
                acc_ty = C_TYPES.get(env.get(str(node.items[1].val), "f64"), "double")
                cand_v = f"_nex0_cand_{indent}"
                lines.append(f"{pad}  {acc_ty} {cand_v} = ({val});")
                lines.append(f"{pad}  if ({cand_v} > {acc}) {acc} = {cand_v};")
            lines.append(f"{pad}}}")
        elif op == "match":
            expr = self._emit_expr(node.items[1], env, fsig)
            udef = self._resolve_union_type(node.items[1], node.items[2:], env)
            mvar = f"_nex0_m_{indent}"
            lines.append(f"{pad}{{")
            lines.append(f"{pad}  const {c_ident(udef.name)} {mvar} = ({expr});")
            lines.append(f"{pad}  switch ({mvar}.tag) {{")
            for arm in node.items[2:]:
                vname = str(arm.items[0].val)
                bname = str(arm.items[1].val)
                tag = udef.variant_index(vname)
                vty = udef.variant_type(vname)
                lines.append(f"{pad}    case {tag}: {{")
                lines.append(f"{pad}      const {C_TYPES[vty]} {c_ident(bname)} = {mvar}.data.{c_ident(vname)};")
                lines.append(f"{pad}      (void){c_ident(bname)};")
                arm_env = dict(env)
                arm_env[bname] = vty
                for st in arm.items[2:]:
                    lines.extend(self._emit_stmt(st, indent + 3, arm_env, fsig))
                lines.append(f"{pad}      break;")
                lines.append(f"{pad}    }}")
            lines.append(f"{pad}    default: __builtin_unreachable();")
            lines.append(f"{pad}  }}")
            lines.append(f"{pad}}}")
        elif op == "ret":
            if len(node.items) == 1:
                lines.append(f"{pad}return;")
            else:
                lines.append(f"{pad}return {self._emit_expr(node.items[1], env, fsig)};")
        elif op == "call":
            lines.append(f"{pad}{self._emit_expr(node, env, fsig)};")
        return lines

    def _emit_fn_body(self, fsig: FnSig) -> List[str]:
        env: Dict[str, str] = {}
        for p in fsig.params:
            env[p.name] = p.ty.name if not p.ty.is_buf() else f"buf:{p.ty.elem}"
        lines = self._soa_align_hints(fsig, "  ")
        for st in fsig.body:
            lines.extend(self._emit_stmt(st, 1, env, fsig))
        return lines

    def emit(self) -> str:
        nostd_all = all(m.nostd for m in self.pv.modules.values())
        self._nostd = nostd_all
        out: List[str] = [
            "/* Generated by NEX-0 v1.2 Unified Compiler (Freestanding C11 + 32B SIMD + WASM) */",
            "typedef unsigned char uint8_t;",
            "typedef int int32_t;",
            "typedef long long int64_t;",
            "#if !defined(__cplusplus) && (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 202311L)",
            "typedef _Bool bool;",
            "#define true 1",
            "#define false 0",
            "#endif",
            "",
        ]

        # Helpers tipados sin doble evaluacion (max/min/fma) + bare-metal fma fallback
        out.extend([
            "static inline float nex0_max_f32(float a, float b) { return a > b ? a : b; }",
            "static inline float nex0_min_f32(float a, float b) { return a < b ? a : b; }",
            "static inline double nex0_max_f64(double a, double b) { return a > b ? a : b; }",
            "static inline double nex0_min_f64(double a, double b) { return a < b ? a : b; }",
            "static inline int64_t nex0_max_i64(int64_t a, int64_t b) { return a > b ? a : b; }",
            "static inline int64_t nex0_min_i64(int64_t a, int64_t b) { return a < b ? a : b; }",
            "static inline float nex0_fma_f32(float a, float b, float c) {",
            "#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)",
            "  return __builtin_fmaf(a, b, c);",
            "#else",
            "  return (a)*(b)+(c);",
            "#endif",
            "}",
            "static inline double nex0_fma_f64(double a, double b, double c) {",
            "#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)",
            "  return __builtin_fma(a, b, c);",
            "#else",
            "  return (a)*(b)+(c);",
            "#endif",
            "}",
            "",
        ])

        if self.wasm_mode:
            out.append("#define NEX0_EXPORT __attribute__((visibility(\"default\")))")
        elif nostd_all:
            out.append("#define NEX0_EXPORT")
        else:
            out.append("#if defined(_WIN32)")
            out.append("#define NEX0_EXPORT __declspec(dllexport)")
            out.append("#else")
            out.append("#define NEX0_EXPORT __attribute__((visibility(\"default\")))")
            out.append("#endif")
        out.append("")

        # Runtime SIMD detector (with backward-compatible alias axir_active_simd_bits)
        if self.adaptive_multiversion and not self._nostd:
            out.extend([
                "static inline int32_t _nex0_detect_simd_bits(void) {",
                "#if defined(__x86_64__) || defined(_M_X64)",
                "  __builtin_cpu_init();",
                "  if (__builtin_cpu_supports(\"avx512f\") && __builtin_cpu_supports(\"avx512dq\")) return 512;",
                "  if (__builtin_cpu_supports(\"avx2\") && __builtin_cpu_supports(\"fma\")) return 256;",
                "#endif",
                "  return 128;",
                "}",
                "NEX0_EXPORT int32_t nex0_active_simd_bits(void) { return _nex0_detect_simd_bits(); }",
                "NEX0_EXPORT int32_t axir_active_simd_bits(void) { return _nex0_detect_simd_bits(); }",
                "",
            ])
        else:
            bits = 128 if self.wasm_mode else 256
            out.extend([
                f"NEX0_EXPORT int32_t nex0_active_simd_bits(void) {{ return {bits}; }}",
                f"NEX0_EXPORT int32_t axir_active_simd_bits(void) {{ return {bits}; }}",
                "",
            ])

        # Structs & Unions in topological module order
        for mname in self.pv.topo_order:
            mir = self.pv.modules[mname]
            for sdef in mir.structs.values():
                if sdef.is_soa:
                    continue  # @soa structs lower to aligned column pointers
                pk = " __attribute__((packed))" if sdef.packed else ""
                out.append(f"typedef struct{pk} {{")
                for fnm, fty in sdef.fields:
                    out.append(f"  {C_TYPES[fty]} {c_ident(fnm)};")
                out.append(f"}} {c_ident(sdef.name)};")
                out.append("")
            for udef in mir.unions.values():
                un = c_ident(udef.name)
                out.append("typedef union {")
                for vnm, vty in udef.variants:
                    out.append(f"  {C_TYPES[vty]} {c_ident(vnm)};")
                out.append(f"}} {un}Data;")
                out.append("typedef struct {")
                out.append("  int32_t tag;")
                out.append(f"  {un}Data data;")
                out.append(f"}} {un};")
                out.append("")

        # Forward declarations
        for mname in self.pv.topo_order:
            mir = self.pv.modules[mname]
            for fsig in mir.fns.values():
                ret_c = self._c_type(fsig.ret_type)
                params_c = self._c_params(fsig)
                vis = "NEX0_EXPORT " if fsig.exported else "static inline "
                out.append(f"{vis}{ret_c} {c_ident(fsig.name)}({params_c});")
        out.append("")

        # Function definitions
        for mname in self.pv.topo_order:
            mir = self.pv.modules[mname]
            for fsig in mir.fns.values():
                ret_c = self._c_type(fsig.ret_type)
                params_c = self._c_params(fsig)
                cname = c_ident(fsig.name)
                body_lines = self._emit_fn_body(fsig)

                if self.adaptive_multiversion and not self._nostd and fsig.exported and fsig.effect == "@par":
                    for suffix, attr in (
                        ("_sse", ""),
                        ("_avx2", '__attribute__((target("avx2,fma"))) '),
                        ("_avx512", '__attribute__((target("avx512f,avx512dq"))) '),
                    ):
                        out.append(f"static {attr}{ret_c} {cname}{suffix}({params_c}) {{")
                        out.extend(body_lines)
                        out.append("}")
                    fwd = self._c_call_args_forward(fsig)
                    ret_kw = "" if fsig.ret_type.name == "void" else "return "
                    out.append(f"NEX0_EXPORT {ret_c} {cname}({params_c}) {{")
                    out.append("  int32_t bits = _nex0_detect_simd_bits();")
                    out.append(f"  if (bits >= 512) {{ {ret_kw}{cname}_avx512({fwd}); }}")
                    out.append(f"  if (bits >= 256) {{ {ret_kw}{cname}_avx2({fwd}); }}")
                    out.append(f"  {ret_kw}{cname}_sse({fwd});")
                    out.append("}")
                    out.append("")
                else:
                    vis = "NEX0_EXPORT " if fsig.exported else "static inline "
                    out.append(f"{vis}{ret_c} {cname}({params_c}) {{")
                    out.extend(body_lines)
                    out.append("}")
                    out.append("")

        return "\n".join(out)
