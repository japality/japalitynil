"""Executor: run a compiled Plan.

Responsibilities:
    * resolve `know` bindings from CLI input / files / env
    * for each step, assemble the right prompt / sandbox / tool invocation
    * run the step, then (if verification is requested) call the Verifier
    * on verification failure, retry up to N times, feeding back the reason
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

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
from .planner import Plan
from .providers import LLMProvider, MockLLMProvider
from .verifier import Verifier, VerificationReport
from .neural import program_to_neural


MAX_RETRIES = 3


class ExecutionError(Exception):
    """Raised when a step fails irrecoverably."""


class VerificationError(ExecutionError):
    """Raised when a step's output repeatedly fails verification."""

    def __init__(self, step_name: str, report: VerificationReport) -> None:
        super().__init__(
            f"verification failed for step {step_name!r}:\n{report.render()}"
        )
        self.step_name = step_name
        self.report = report


@dataclass
class ExecutionResult:
    bindings: Dict[str, Any]
    return_value: Any
    trace: List[str]


class Executor:
    def __init__(
        self,
        llm: Optional[LLMProvider] = None,
        *,
        tools: Optional[Dict[str, Callable[..., Any]]] = None,
        max_retries: int = MAX_RETRIES,
        prompt_mode: str = "structured",
    ) -> None:
        self.llm = llm or MockLLMProvider()
        self.tools = tools or {}
        self.max_retries = max_retries
        if prompt_mode not in ("structured", "neural"):
            raise ExecutionError("prompt_mode must be 'structured' or 'neural'")
        self.prompt_mode = prompt_mode

    # -- Entry point ---------------------------------------------------------

    def run(
        self,
        plan: Plan,
        *,
        input_value: Optional[str] = None,
        base_dir: str = ".",
    ) -> ExecutionResult:
        trace: List[str] = []
        bindings: Dict[str, Any] = {"_meta": {}}

        # 1. Resolve known bindings.
        for b in plan.program.knows:
            bindings[b.name] = self._resolve_expr(
                b.value, input_value=input_value, base_dir=base_dir
            )
            trace.append(f"know {b.name} = {_preview(bindings[b.name])}")

        # 2. Execute each step.
        for step in plan.steps:
            self._run_step(step.do, plan.program, bindings, trace)

        ret = bindings.get(plan.return_name) if plan.return_name else None
        return ExecutionResult(bindings=bindings, return_value=ret, trace=trace)

    # -- Step dispatch -------------------------------------------------------

    def _run_step(
        self,
        do: DoBlock,
        program: Program,
        bindings: Dict[str, Any],
        trace: List[str],
    ) -> None:
        if do.engine == "llm":
            self._run_llm(do, program, bindings, trace)
        elif do.engine == "native":
            self._run_native(do, bindings, trace)
        elif do.engine == "tool":
            self._run_tool(do, bindings, trace)
        else:
            raise ExecutionError(f"unknown engine: {do.engine!r}")

    # -- LLM step ------------------------------------------------------------

    def _run_llm(
        self,
        do: DoBlock,
        program: Program,
        bindings: Dict[str, Any],
        trace: List[str],
    ) -> None:
        retry_hint: Optional[str] = None
        last_report: Optional[VerificationReport] = None

        for attempt in range(1, self.max_retries + 1):
            prompt = self._build_prompt(do, program, bindings, retry_hint)
            resp = self.llm.complete(prompt, retry_hint=retry_hint)
            bindings[do.name] = resp.text
            bindings["_meta"] = {
                **bindings.get("_meta", {}),
                "confidence": resp.confidence,
            }
            trace.append(
                f"do llm {do.name} (attempt {attempt}) conf={resp.confidence:.2f} "
                f"-> {_preview(resp.text)}"
            )

            if not do.verify_targets:
                return

            # Run verification.
            constraints: List[Constraint] = []
            if "must" in do.verify_targets:
                constraints.extend(program.musts)
            if "never" in do.verify_targets:
                constraints.extend(program.nevers)

            verifier = Verifier(bindings=bindings, target_var=do.name)
            report = verifier.verify(constraints)
            last_report = report

            if report.passed:
                trace.append(f"verify {do.name}: OK")
                return

            # Build a retry hint the LLM can act on.
            retry_hint = "; ".join(i.reason for i in report.issues)
            trace.append(
                    f"verify {do.name}: FAIL ({len(report.issues)} issues) - "
                f"retrying with hint: {retry_hint}"
            )

        # Exhausted retries.
        assert last_report is not None
        raise VerificationError(do.name, last_report)

    def _build_prompt(
        self,
        do: DoBlock,
        program: Program,
        bindings: Dict[str, Any],
        retry_hint: Optional[str],
    ) -> str:
        if self.prompt_mode == "neural":
            return self._build_neural_prompt(do, program, bindings, retry_hint)

        lines: List[str] = []
        lines.append(f"[GOAL] {program.goal}")
        if do.using:
            lines.append("[CONTEXT]")
            for name in do.using:
                val = bindings.get(name, "")
                lines.append(f"- {name}: {val}")
        if program.musts:
            lines.append("[MUST]")
            for c in program.musts:
                lines.append(f"- {c.text}")
        if program.nevers:
            lines.append("[NEVER]")
            for c in program.nevers:
                lines.append(f"- {c.text}")
        if do.instruction:
            lines.append("[INSTRUCTION]")
            lines.append(do.instruction)
        if retry_hint:
            lines.append("[PREVIOUS ATTEMPT FAILED - FIX]")
            lines.append(retry_hint)
        lines.append("[OUTPUT]")
        return "\n".join(lines)

    def _build_neural_prompt(
        self,
        do: DoBlock,
        program: Program,
        bindings: Dict[str, Any],
        retry_hint: Optional[str],
    ) -> str:
        lines = [
            "@JNL-N/RUN",
            "contract: execute graph; satisfy M/X; emit only S node value",
            program_to_neural(program).strip(),
            "[BINDINGS]",
        ]
        for name in do.using:
            lines.append(f"B|{name}|{bindings.get(name, '')}")
        lines.append(f"S|{do.name}")
        if retry_hint:
            lines.append(f"H|repair|{retry_hint}")
        return "\n".join(lines)

    # -- Native (python sandbox) --------------------------------------------

    def _run_native(
        self,
        do: DoBlock,
        bindings: Dict[str, Any],
        trace: List[str],
    ) -> None:
        if do.lang_or_tool != "python":
            raise ExecutionError(
                f"native language {do.lang_or_tool!r} not supported"
            )

        local_ns: Dict[str, Any] = {
            name: bindings[name] for name in do.using if name in bindings
        }
        # Make all prior bindings visible read-only.
        for k, v in bindings.items():
            local_ns.setdefault(k, v)

        # Minimal safe builtins for the sandbox.
        safe_builtins = {
            "len": len, "range": range, "str": str, "int": int, "float": float,
            "min": min, "max": max, "sum": sum, "print": print,
        }
        helper_funcs = {
            "write": _sandbox_write,
            "read": _sandbox_read,
        }

        code = "\n".join(do.code_lines)
        if not code.strip():
            # An LLM-free native step with no body is just a no-op.
            bindings[do.name] = None
            trace.append(f"do native {do.name} (noop)")
            return

        try:
            exec(
                compile(code, f"<native:{do.name}>", "exec"),
                {"__builtins__": safe_builtins, **helper_funcs},
                local_ns,
            )
        except Exception as e:  # pragma: no cover - surfaced to the user
            raise ExecutionError(f"native step {do.name!r} failed: {e}") from e

        # Convention: if the code defines `result`, bind it; else bind last ns val.
        bindings[do.name] = local_ns.get("result", None)
        trace.append(f"do native {do.name} -> {_preview(bindings[do.name])}")

    # -- Tool step -----------------------------------------------------------

    def _run_tool(
        self,
        do: DoBlock,
        bindings: Dict[str, Any],
        trace: List[str],
    ) -> None:
        tool_name = do.lang_or_tool or ""
        if tool_name not in self.tools:
            raise ExecutionError(f"tool {tool_name!r} is not registered")
        args = {name: bindings.get(name) for name in do.using}
        bindings[do.name] = self.tools[tool_name](**args)
        trace.append(f"do tool {tool_name} -> {_preview(bindings[do.name])}")

    # -- Expression resolution ----------------------------------------------

    def _resolve_expr(
        self, expr: Expr, *, input_value: Optional[str], base_dir: str
    ) -> Any:
        if isinstance(expr, StringLit):
            return expr.value
        if isinstance(expr, NumberLit):
            return expr.value
        if isinstance(expr, Identifier):
            return expr.name
        if isinstance(expr, InputRef):
            if input_value is None:
                raise ExecutionError("@input used but no input provided")
            return input_value
        if isinstance(expr, FileRef):
            path = expr.path
            if not os.path.isabs(path):
                path = os.path.join(base_dir, path)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return f.read()
            except FileNotFoundError:
                raise ExecutionError(f"@file not found: {path}")
        if isinstance(expr, EnvRef):
            return os.environ.get(expr.name, "")
        raise ExecutionError(f"unhandled expression type: {type(expr).__name__}")


# ---------------------------------------------------------------------------
# Sandbox helpers
# ---------------------------------------------------------------------------


def _sandbox_write(content: str, *, to: str) -> str:
    """Append `content` to the given file, creating it if missing."""
    with open(to, "a", encoding="utf-8") as f:
        f.write(str(content).rstrip("\n") + "\n")
    return to


def _sandbox_read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _preview(value: Any, n: int = 60) -> str:
    s = str(value)
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."
