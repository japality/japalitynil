"""Planner: AST -> Execution DAG.

v0.1 is linear (no parallel branches yet), but we still materialize an explicit
Plan structure so the executor and the `jnl plan` CLI share a single view.

Static checks performed here:
    * every `using` reference is defined (in `know` or a prior `do`)
    * `return` names an existing binding
    * no duplicate `do` output names
    * lint: warn when `must`/`never` exist but no `do llm` verifies them
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .ast_nodes import DoBlock, Program


class PlanError(Exception):
    """Raised when static analysis of the program fails."""


@dataclass
class PlanStep:
    index: int
    do: DoBlock
    deps: List[str] = field(default_factory=list)  # names of prior bindings used


@dataclass
class Plan:
    goal: str
    known_names: List[str]
    steps: List[PlanStep]
    return_name: Optional[str]
    program: Program
    warnings: List[str] = field(default_factory=list)

    # Human-readable rendering (used by `jnl plan`).
    def render(self) -> str:
        lines = [f"GOAL: {self.goal}", ""]
        lines.append(f"KNOWNS ({len(self.known_names)}):")
        for n in self.known_names:
            lines.append(f"  - {n}")
        lines.append("")
        lines.append(f"MUST ({len(self.program.musts)}):")
        for c in self.program.musts:
            lines.append(f"  - {c.text}")
        lines.append("")
        lines.append(f"NEVER ({len(self.program.nevers)}):")
        for c in self.program.nevers:
            lines.append(f"  - {c.text}")
        lines.append("")
        lines.append(f"STEPS ({len(self.steps)}):")
        for s in self.steps:
            eng = s.do.engine
            if s.do.lang_or_tool:
                eng = f"{eng} {s.do.lang_or_tool}"
            deps = ", ".join(s.deps) if s.deps else "-"
            verify = (
                ", ".join(s.do.verify_targets) if s.do.verify_targets else "-"
            )
            lines.append(
                f"  [{s.index}] {eng} -> {s.do.name}"
                f"   deps=({deps})  verify=({verify})"
            )
        lines.append("")
        lines.append(f"RETURN: {self.return_name or '(none)'}")
        if self.warnings:
            lines.append("")
            lines.append("WARNINGS:")
            for w in self.warnings:
                lines.append(f"  ! {w}")
        return "\n".join(lines)


def plan(program: Program) -> Plan:
    known: Dict[str, str] = {b.name: "know" for b in program.knows}
    steps: List[PlanStep] = []

    for i, d in enumerate(program.dos):
        if d.name in known:
            raise PlanError(f"duplicate binding name: {d.name!r}")
        # Native blocks cannot use a binding they're about to overwrite, etc.
        for ref in d.using:
            if ref not in known:
                raise PlanError(
                    f"step {i} ({d.name!r}) uses undefined name: {ref!r}"
                )
        # Tool engine requires a tool name.
        if d.engine == "tool" and not d.lang_or_tool:
            raise PlanError(f"tool step {d.name!r} missing tool name")
        known[d.name] = f"do:{d.engine}"
        steps.append(PlanStep(index=i, do=d, deps=list(d.using)))

    if program.return_name and program.return_name not in known:
        raise PlanError(
            f"`return` names undefined binding: {program.return_name!r}"
        )

    if not steps:
        raise PlanError("program must contain at least one `do` block")

    # Lint warnings.
    warnings: List[str] = []
    has_constraints = bool(program.musts) or bool(program.nevers)
    if has_constraints:
        any_verified = any(
            s.do.engine == "llm" and s.do.verify_targets for s in steps
        )
        if not any_verified:
            warnings.append(
                "program declares `must`/`never` but no `do llm` step has "
                "a `verify:` clause - constraints will never be checked"
            )

    # Warn if a `do llm` block declares `verify: must` but there are no musts.
    for s in steps:
        if s.do.engine != "llm":
            continue
        if "must" in s.do.verify_targets and not program.musts:
            warnings.append(
                f"step {s.do.name!r} verifies `must` but no `must:` block exists"
            )
        if "never" in s.do.verify_targets and not program.nevers:
            warnings.append(
                f"step {s.do.name!r} verifies `never` but no `never:` block exists"
            )

    return Plan(
        goal=program.goal,
        known_names=[b.name for b in program.knows],
        steps=steps,
        return_name=program.return_name,
        program=program,
        warnings=warnings,
    )
