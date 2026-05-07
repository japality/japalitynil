"""JNL-N: neural-native source/IR for Japalitynil.

JNL-H (the human syntax parsed by ``parser.py``) is pleasant to write. JNL-N is
the compact language layer intended for LLM cognition: stable opcodes, explicit
edges, minimal punctuation, and no prose-only structure.
"""

from __future__ import annotations

from typing import Iterable, List, Optional
from urllib.parse import quote, unquote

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
from .parser import ParseError


NEURAL_HEADER = "@JNL-N/0.2"


class NeuralParseError(ParseError):
    """Raised on malformed JNL-N source."""


def is_neural_source(source: str) -> bool:
    """Return true when source starts with a JNL-N header."""

    for raw in source.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        return stripped.startswith("@JNL-N/")
    return False


def program_to_neural(program: Program) -> str:
    """Compile a human JNL AST into compact JNL-N source."""

    lines = [NEURAL_HEADER, f"G|{_enc(program.goal)}"]
    for binding in program.knows:
        lines.append(f"K|{_enc(binding.name)}|{_enc(_expr_to_neural(binding.value))}")
    for constraint in program.musts:
        lines.append(f"M|{_enc(constraint.text)}")
    for constraint in program.nevers:
        lines.append(f"X|{_enc(constraint.text)}")
    for block in program.dos:
        lines.extend(_do_to_neural_lines(block))
    if program.return_name:
        lines.append(f"R|{_enc(program.return_name)}")
    return "\n".join(lines) + "\n"


def parse_neural(source: str, filename: Optional[str] = None) -> Program:
    """Parse JNL-N source into the executable Program AST."""

    records = _records(source, filename)
    if not records:
        raise NeuralParseError("empty source", 1, "", filename)
    header_line, header_parts = records[0]
    if len(header_parts) != 1 or not header_parts[0].startswith("@JNL-N/"):
        raise NeuralParseError("JNL-N source must start with @JNL-N/<version>", header_line, "", filename)

    goal: Optional[str] = None
    knows: List[Binding] = []
    musts: List[Constraint] = []
    nevers: List[Constraint] = []
    dos: List[DoBlock] = []
    return_name: Optional[str] = None

    for line_no, parts in records[1:]:
        op = parts[0]
        if op == "G":
            _expect_fields(parts, 2, line_no, "G|goal", filename)
            if goal is not None:
                raise NeuralParseError("duplicate G goal record", line_no, "", filename)
            goal = _dec(parts[1])
        elif op == "K":
            _expect_fields(parts, 3, line_no, "K|name|expr", filename)
            knows.append(Binding(_dec(parts[1]), _expr_from_neural(_dec(parts[2]), line_no, filename)))
        elif op == "M":
            _expect_fields(parts, 2, line_no, "M|constraint", filename)
            musts.append(Constraint(text=_dec(parts[1]), kind="must"))
        elif op == "X":
            _expect_fields(parts, 2, line_no, "X|constraint", filename)
            nevers.append(Constraint(text=_dec(parts[1]), kind="never"))
        elif op == "L":
            _expect_fields(parts, 5, line_no, "L|name|using|verify|instruction", filename)
            dos.append(DoBlock(
                engine="llm",
                lang_or_tool=None,
                name=_dec(parts[1]),
                using=_split_names(_dec(parts[2])),
                verify_targets=_split_verify(_dec(parts[3]), line_no, filename),
                instruction=_empty_to_none(_dec(parts[4])),
            ))
        elif op == "P":
            _expect_fields(parts, 6, line_no, "P|name|lang|using|verify|code", filename)
            lang = _dec(parts[2])
            dos.append(DoBlock(
                engine="native",
                lang_or_tool=lang,
                name=_dec(parts[1]),
                using=_split_names(_dec(parts[3])),
                verify_targets=_split_verify(_dec(parts[4]), line_no, filename),
                code_lines=_split_body(_dec(parts[5])),
            ))
        elif op == "T":
            _expect_fields(parts, 5, line_no, "T|name|tool|using|instruction", filename)
            dos.append(DoBlock(
                engine="tool",
                lang_or_tool=_dec(parts[2]),
                name=_dec(parts[1]),
                using=_split_names(_dec(parts[3])),
                instruction=_empty_to_none(_dec(parts[4])),
            ))
        elif op == "R":
            _expect_fields(parts, 2, line_no, "R|name", filename)
            if return_name is not None:
                raise NeuralParseError("duplicate R return record", line_no, "", filename)
            return_name = _dec(parts[1])
        else:
            raise NeuralParseError(f"unknown JNL-N opcode {op!r}", line_no, "|".join(parts), filename)

    if goal is None:
        raise NeuralParseError("missing G goal record", header_line, "", filename)

    return Program(
        goal=goal,
        knows=knows,
        musts=musts,
        nevers=nevers,
        dos=dos,
        return_name=return_name,
    )


def neural_prompt(program: Program) -> str:
    """Render the LLM-facing prompt body as JNL-N plus a terse contract."""

    return (
        "Execute this JNL-N graph. Preserve constraints. Return only the node "
        "requested by R.\n\n"
        + program_to_neural(program)
    )


def _do_to_neural_lines(block: DoBlock) -> Iterable[str]:
    using = ",".join(block.using)
    verify = ",".join(_verify_to_neural(v) for v in block.verify_targets)
    if block.engine == "llm":
        yield "|".join([
            "L",
            _enc(block.name),
            _enc(using),
            _enc(verify),
            _enc(block.instruction or ""),
        ])
    elif block.engine == "native":
        yield "|".join([
            "P",
            _enc(block.name),
            _enc(block.lang_or_tool or ""),
            _enc(using),
            _enc(verify),
            _enc("\n".join(block.code_lines)),
        ])
    elif block.engine == "tool":
        yield "|".join([
            "T",
            _enc(block.name),
            _enc(block.lang_or_tool or ""),
            _enc(using),
            _enc(block.instruction or ""),
        ])
    else:
        raise ValueError(f"unknown engine: {block.engine!r}")


def _records(source: str, filename: Optional[str]) -> List[tuple[int, List[str]]]:
    records: List[tuple[int, List[str]]] = []
    for line_no, raw in enumerate(source.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        records.append((line_no, stripped.split("|")))
    return records


def _expect_fields(
    parts: List[str],
    count: int,
    line_no: int,
    shape: str,
    filename: Optional[str],
) -> None:
    if len(parts) != count:
        raise NeuralParseError(
            f"expected {shape} ({count} fields, got {len(parts)})",
            line_no,
            "|".join(parts),
            filename,
        )


def _expr_to_neural(expr: Expr) -> str:
    if isinstance(expr, InputRef):
        return "$in"
    if isinstance(expr, FileRef):
        return "$file:" + expr.path
    if isinstance(expr, EnvRef):
        return "$env:" + expr.name
    if isinstance(expr, StringLit):
        return "$str:" + expr.value
    if isinstance(expr, NumberLit):
        return "$num:" + f"{expr.value:g}"
    if isinstance(expr, Identifier):
        return "$id:" + expr.name
    raise TypeError(f"unhandled expression type: {type(expr).__name__}")


def _expr_from_neural(text: str, line_no: int, filename: Optional[str]) -> Expr:
    if text == "$in":
        return InputRef()
    if text.startswith("$file:"):
        return FileRef(text[len("$file:"):])
    if text.startswith("$env:"):
        return EnvRef(text[len("$env:"):])
    if text.startswith("$str:"):
        return StringLit(text[len("$str:"):])
    if text.startswith("$num:"):
        try:
            return NumberLit(float(text[len("$num:"):]))
        except ValueError as e:
            raise NeuralParseError("invalid numeric literal", line_no, text, filename) from e
    if text.startswith("$id:"):
        return Identifier(text[len("$id:"):])
    raise NeuralParseError(f"unknown JNL-N expression {text!r}", line_no, text, filename)


def _split_names(text: str) -> List[str]:
    return [name for name in text.split(",") if name]


def _split_verify(text: str, line_no: int, filename: Optional[str]) -> List[str]:
    out: List[str] = []
    for token in [t for t in text.split(",") if t]:
        if token == "M":
            out.append("must")
        elif token == "X":
            out.append("never")
        else:
            raise NeuralParseError(f"unknown verify target {token!r}", line_no, text, filename)
    return out


def _verify_to_neural(target: str) -> str:
    if target == "must":
        return "M"
    if target == "never":
        return "X"
    raise ValueError(f"unknown verify target: {target!r}")


def _split_body(text: str) -> List[str]:
    return text.splitlines() if text else []


def _empty_to_none(text: str) -> Optional[str]:
    return text if text else None


def _enc(text: str) -> str:
    return quote(text, safe=".,:;=<>+-_/@$()\"' ")


def _dec(text: str) -> str:
    return unquote(text)
