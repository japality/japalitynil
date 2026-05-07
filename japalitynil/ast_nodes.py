"""AST node definitions for Japalitynil.

The AST is intentionally minimal. Each node is a plain dataclass so it can be
serialized, inspected, and printed without any engine-specific coupling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union


# --- Expressions (right-hand side of `know` bindings) -----------------------


@dataclass
class StringLit:
    value: str


@dataclass
class NumberLit:
    value: float


@dataclass
class Identifier:
    name: str


@dataclass
class InputRef:
    """`@input` - value provided at runtime via CLI or API."""


@dataclass
class FileRef:
    """`@file("path")` - value loaded from a file."""
    path: str


@dataclass
class EnvRef:
    """`@env("NAME")` - value read from environment."""
    name: str


Expr = Union[StringLit, NumberLit, Identifier, InputRef, FileRef, EnvRef]


# --- Blocks -----------------------------------------------------------------


@dataclass
class Binding:
    name: str
    value: Expr


@dataclass
class Constraint:
    """A single line inside `must` or `never`. Stored as raw text; the
    verifier parses it further into a structured predicate."""
    text: str
    kind: str  # "must" or "never"


@dataclass
class DoBlock:
    engine: str            # "llm" | "native" | "tool"
    lang_or_tool: Optional[str]  # "python" for native, tool name for tool
    name: str              # output variable name (after `as`)
    using: List[str] = field(default_factory=list)
    instruction: Optional[str] = None  # free-form prompt body or code body
    verify_targets: List[str] = field(default_factory=list)  # ["must", "never"]
    code_lines: List[str] = field(default_factory=list)  # for native/tool bodies


@dataclass
class Program:
    goal: str
    knows: List[Binding] = field(default_factory=list)
    musts: List[Constraint] = field(default_factory=list)
    nevers: List[Constraint] = field(default_factory=list)
    dos: List[DoBlock] = field(default_factory=list)
    return_name: Optional[str] = None
