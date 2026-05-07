"""Parser for Japalitynil source files.

The grammar is indentation-sensitive (like YAML/Python) but purposefully
minimal. We hand-roll a small line-oriented parser rather than pulling in a
heavyweight parser generator: JNL's surface syntax is tiny and hand-rolling
gives us clearer error messages.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .ast_nodes import (
    Binding,
    Constraint,
    DoBlock,
    EnvRef,
    Expr,
    FileRef,
    Identifier,
    InputRef,
    NumberLit,
    Program,
    StringLit,
)


class ParseError(Exception):
    """Raised on malformed Japalitynil source."""

    def __init__(
        self,
        message: str,
        line_no: int,
        line_text: str = "",
        filename: Optional[str] = None,
    ) -> None:
        loc = f"{filename}:{line_no}" if filename else f"line {line_no}"
        super().__init__(f"{loc}: {message}\n    {line_text!r}")
        self.line_no = line_no
        self.line_text = line_text
        self.filename = filename


_INDENT = "  "  # 2 spaces, enforced

# Reserved keywords that cannot be used as identifiers.
RESERVED_WORDS = frozenset({
    "goal", "know", "must", "never", "do", "as", "using", "verify", "return",
    "native", "tool", "llm", "python", "rust", "parallel", "when", "is",
    "with", "confidence", "mentions", "promise", "apologize", "satisfies",
    "implies", "and", "or", "not",
})


# ---------------------------------------------------------------------------
# Line-level preprocessor
# ---------------------------------------------------------------------------


def _preprocess(
    source: str, filename: Optional[str] = None
) -> List[Tuple[int, int, str]]:
    """Return list of (line_no, indent_level, stripped_text).

    * Strips comments (anything after `#`, respecting quoted strings).
    * Drops blank lines.
    * Validates indentation is a multiple of 2 spaces.
    """
    out: List[Tuple[int, int, str]] = []
    for idx, raw in enumerate(source.splitlines(), start=1):
        stripped = _strip_comment(raw)
        if not stripped.strip():
            continue
        # Measure indent.
        leading = len(stripped) - len(stripped.lstrip(" "))
        if "\t" in stripped[:leading]:
            raise ParseError(
                "tabs are not allowed for indentation", idx, raw, filename
            )
        if leading % 2 != 0:
            raise ParseError(
                f"indent must be a multiple of 2 spaces (got {leading})",
                idx, raw, filename,
            )
        level = leading // 2
        out.append((idx, level, stripped.strip()))
    return out


def _strip_comment(line: str) -> str:
    """Remove `# ...` comments, keeping `#` inside double-quoted strings."""
    result = []
    in_string = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == '"' and (i == 0 or line[i - 1] != "\\"):
            in_string = not in_string
            result.append(ch)
        elif ch == "#" and not in_string:
            break
        else:
            result.append(ch)
        i += 1
    return "".join(result).rstrip()


# ---------------------------------------------------------------------------
# Expression parsing (right-hand side of `know`)
# ---------------------------------------------------------------------------


_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_NUMBER_RE = re.compile(r"^-?\d+(\.\d+)?$")


def _validate_identifier(name: str, line_no: int, context: str = "") -> None:
    if not _IDENT_RE.match(name):
        raise ParseError(f"invalid identifier: {name!r}", line_no, context)
    if name in RESERVED_WORDS:
        raise ParseError(
            f"{name!r} is a reserved keyword and cannot be used as an identifier",
            line_no, context,
        )


def _parse_expr(text: str, line_no: int) -> Expr:
    t = text.strip()
    if t == "@input":
        return InputRef()
    m = re.match(r'^@file\("([^"]+)"\)$', t)
    if m:
        return FileRef(path=m.group(1))
    m = re.match(r'^@env\("([^"]+)"\)$', t)
    if m:
        return EnvRef(name=m.group(1))
    if t.startswith('"') and t.endswith('"') and len(t) >= 2:
        return StringLit(value=t[1:-1])
    if _NUMBER_RE.match(t):
        return NumberLit(value=float(t))
    if _IDENT_RE.match(t):
        if t in RESERVED_WORDS:
            raise ParseError(
                f"reserved keyword {t!r} cannot be used as a value",
                line_no, text,
            )
        return Identifier(name=t)
    raise ParseError(f"cannot parse expression: {t!r}", line_no, text)


# ---------------------------------------------------------------------------
# Main parser
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(
        self,
        lines: List[Tuple[int, int, str]],
        filename: Optional[str] = None,
    ) -> None:
        self.lines = lines
        self.pos = 0
        self.filename = filename
        # Track which top-level blocks have been seen to detect duplicates.
        self._seen: dict[str, int] = {}

    # -- Error helper --------------------------------------------------------

    def _err(self, message: str, line_no: int, text: str = "") -> ParseError:
        return ParseError(message, line_no, text, self.filename)

    # -- Low-level helpers ---------------------------------------------------

    def _peek(self) -> Optional[Tuple[int, int, str]]:
        if self.pos >= len(self.lines):
            return None
        return self.lines[self.pos]

    def _advance(self) -> Tuple[int, int, str]:
        tup = self.lines[self.pos]
        self.pos += 1
        return tup

    def _at_end(self) -> bool:
        return self.pos >= len(self.lines)

    # -- Block dispatch ------------------------------------------------------

    def parse_program(self) -> Program:
        goal = self._parse_goal()
        self._seen["goal"] = 1
        prog = Program(goal=goal)

        while not self._at_end():
            line_no, level, text = self._peek()
            if level != 0:
                raise self._err(
                    "unexpected indentation at top level", line_no, text
                )
            head = text.split(":", 1)[0].strip()
            if head == "know":
                self._check_duplicate("know", line_no, text)
                prog.knows = self._parse_bindings("know")
            elif head == "must":
                self._check_duplicate("must", line_no, text)
                prog.musts = self._parse_constraints("must")
            elif head == "never":
                self._check_duplicate("never", line_no, text)
                prog.nevers = self._parse_constraints("never")
            elif head.startswith("do "):
                prog.dos.append(self._parse_do_block())
            elif head.startswith("native "):
                # `native python as x:` shorthand.
                prog.dos.append(self._parse_do_block(shorthand="native"))
            elif head.startswith("return"):
                self._check_duplicate("return", line_no, text)
                line_no, _, t = self._advance()
                if not t.startswith("return "):
                    raise self._err(
                        "`return` must be followed by a name", line_no, t
                    )
                name = t[len("return "):].strip()
                _validate_identifier(name, line_no, t)
                prog.return_name = name
            else:
                raise self._err(
                    f"unknown top-level block: {head!r}", line_no, text
                )

        return prog

    def _check_duplicate(self, kind: str, line_no: int, text: str) -> None:
        if kind in self._seen:
            raise self._err(
                f"duplicate `{kind}:` block (programs may declare it at most once)",
                line_no, text,
            )
        self._seen[kind] = line_no

    # -- `goal:` -------------------------------------------------------------

    def _parse_goal(self) -> str:
        if self._at_end():
            raise self._err("empty program: `goal:` is required", 1)
        line_no, level, text = self._advance()
        if level != 0 or not text.startswith("goal:"):
            raise self._err("program must start with `goal:`", line_no, text)
        goal_text = text[len("goal:"):].strip()

        # Support multi-line goal via indented block.
        extras: List[str] = []
        while not self._at_end():
            nl_no, nl_lv, nl_txt = self._peek()
            if nl_lv <= level:
                break
            self._advance()
            extras.append(nl_txt.strip())

        if not goal_text and not extras:
            raise self._err("goal must not be empty", line_no, text)

        parts = ([goal_text] if goal_text else []) + extras
        return " ".join(parts)

    # -- `know:` -------------------------------------------------------------

    def _parse_bindings(self, header: str) -> List[Binding]:
        line_no, level, text = self._advance()
        if text.strip() != f"{header}:":
            raise self._err(f"expected `{header}:`", line_no, text)
        bindings: List[Binding] = []
        names_seen: set[str] = set()
        while not self._at_end():
            nl_no, nl_lv, nl_txt = self._peek()
            if nl_lv <= level:
                break
            self._advance()
            if "=" not in nl_txt:
                raise self._err("expected `name = value`", nl_no, nl_txt)
            name, rhs = nl_txt.split("=", 1)
            name = name.strip()
            _validate_identifier(name, nl_no, nl_txt)
            if name in names_seen:
                raise self._err(
                    f"duplicate binding name in `know:`: {name!r}", nl_no, nl_txt
                )
            names_seen.add(name)
            bindings.append(Binding(name=name, value=_parse_expr(rhs, nl_no)))
        if not bindings:
            raise self._err(
                f"`{header}:` block must not be empty", line_no, text
            )
        return bindings

    # -- `must:` / `never:` --------------------------------------------------

    def _parse_constraints(self, kind: str) -> List[Constraint]:
        line_no, level, text = self._advance()
        if text.strip() != f"{kind}:":
            raise self._err(f"expected `{kind}:`", line_no, text)
        constraints: List[Constraint] = []
        while not self._at_end():
            nl_no, nl_lv, nl_txt = self._peek()
            if nl_lv <= level:
                break
            self._advance()
            constraints.append(Constraint(text=nl_txt.strip(), kind=kind))
        if not constraints:
            raise self._err(
                f"`{kind}:` block must not be empty", line_no, text
            )
        return constraints

    # -- `do ... as name:` --------------------------------------------------

    def _parse_do_block(self, shorthand: Optional[str] = None) -> DoBlock:
        line_no, level, text = self._advance()
        header = text.rstrip(":").strip()
        parts = header.split()
        if shorthand == "native":
            if len(parts) != 4 or parts[0] != "native" or parts[2] != "as":
                raise self._err(
                    "expected `native <lang> as <name>:`", line_no, text
                )
            engine = "native"
            lang_or_tool = parts[1]
            name = parts[3]
        else:
            if len(parts) < 4 or parts[0] != "do":
                raise self._err(
                    "expected `do <engine> [<lang|tool>] as <name>:`",
                    line_no, text,
                )
            engine = parts[1]
            if engine == "llm":
                if len(parts) != 4 or parts[2] != "as":
                    raise self._err(
                        "expected `do llm as <name>:`", line_no, text
                    )
                lang_or_tool = None
                name = parts[3]
            elif engine in ("native", "tool"):
                if len(parts) != 5 or parts[3] != "as":
                    raise self._err(
                        f"expected `do {engine} <arg> as <name>:`",
                        line_no, text,
                    )
                lang_or_tool = parts[2]
                name = parts[4]
            else:
                raise self._err(f"unknown engine: {engine!r}", line_no, text)

        _validate_identifier(name, line_no, text)
        if engine == "native" and lang_or_tool != "python":
            raise self._err(
                f"native language {lang_or_tool!r} is not supported "
                f"(only `python` in v0.1)",
                line_no, text,
            )

        block = DoBlock(engine=engine, lang_or_tool=lang_or_tool, name=name)

        # Parse body.
        instruction_lines: List[str] = []
        body_lines_seen = False
        while not self._at_end():
            nl_no, nl_lv, nl_txt = self._peek()
            if nl_lv <= level:
                break
            self._advance()
            body_lines_seen = True
            stripped = nl_txt.strip()

            is_direct_child = nl_lv == level + 1

            if is_direct_child and stripped.startswith("using "):
                refs = stripped[len("using "):]
                using_list = [r.strip() for r in refs.split(",") if r.strip()]
                for ref in using_list:
                    _validate_identifier(ref, nl_no, nl_txt)
                block.using = using_list
            elif is_direct_child and (
                stripped.startswith("verify:") or stripped.startswith("verify ")
            ):
                # Accept `verify: must, never` or `verify X satisfies must, never`.
                targets_text = stripped.split(":", 1)[1].strip() \
                    if ":" in stripped else stripped[len("verify "):].strip()
                if "satisfies" in targets_text:
                    targets_text = targets_text.split("satisfies", 1)[1].strip()
                tokens = [t.strip() for t in targets_text.split(",") if t.strip()]
                if not tokens:
                    raise self._err(
                        "`verify:` requires at least one target (must / never)",
                        nl_no, nl_txt,
                    )
                for t in tokens:
                    if t not in ("must", "never"):
                        raise self._err(
                            f"verify target must be `must` or `never`, got {t!r}",
                            nl_no, nl_txt,
                        )
                block.verify_targets = tokens
            else:
                if engine == "native":
                    # Native code: preserve relative indentation within the body.
                    relative_level = max(0, nl_lv - level - 1)
                    block.code_lines.append((_INDENT * relative_level) + stripped)
                else:
                    instruction_lines.append(stripped)

        if instruction_lines:
            block.instruction = "\n".join(instruction_lines)

        if engine == "native" and not block.code_lines:
            raise self._err(
                f"`native` block {name!r} must have a code body", line_no, text
            )
        if engine == "llm" and not body_lines_seen:
            raise self._err(
                f"`do llm as {name}:` must have a body (instruction or `using`)",
                line_no, text,
            )

        return block


def parse(source: str, filename: Optional[str] = None) -> Program:
    """Parse a Japalitynil source string into a Program AST."""
    lines = _preprocess(source, filename)
    if not lines:
        raise ParseError("empty source", 1, "", filename)
    return _Parser(lines, filename).parse_program()
