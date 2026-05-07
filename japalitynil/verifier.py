"""Constraint verifier for Japalitynil.

The verifier takes a free-form constraint line (e.g.
`tone is empathetic with confidence >= 0.8`) and turns it into a predicate
that can be evaluated against a variable binding.

v0.1 supports four patterns. Anything unrecognized defaults to a loose
substring/heuristic check and emits a warning in the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .ast_nodes import Constraint


# ---------------------------------------------------------------------------
# Verification report
# ---------------------------------------------------------------------------


@dataclass
class VerificationIssue:
    kind: str              # "must" | "never"
    constraint: str
    reason: str            # why it failed (human + LLM-readable)


@dataclass
class VerificationReport:
    passed: bool = True
    issues: List[VerificationIssue] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def fail(self, kind: str, constraint: str, reason: str) -> None:
        self.passed = False
        self.issues.append(
            VerificationIssue(kind=kind, constraint=constraint, reason=reason)
        )

    def render(self) -> str:
        if self.passed and not self.warnings:
            return "OK"
        parts: List[str] = []
        if not self.passed:
            parts.append("FAILED:")
            for i in self.issues:
                parts.append(f"  - [{i.kind}] {i.constraint}  ->  {i.reason}")
        for w in self.warnings:
            parts.append(f"  warn: {w}")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Constraint interpreter
# ---------------------------------------------------------------------------


_NUM = r"(\d+(?:\.\d+)?)"

# Pattern 1: `<var> <op> <number> [unit]`
_QUANT_RE = re.compile(
    rf"^(?P<var>\w+)\s*(?P<op><=|>=|<|>|==|!=)\s*{_NUM}\s*(?P<unit>\w+)?$"
)

# Pattern 2: `<var> is <adj> [with confidence >= <n>]`
_SEMANTIC_RE = re.compile(
    rf"^(?P<var>\w+)\s+is\s+(?P<adj>[\w\- ]+?)"
    rf"(?:\s+with\s+confidence\s*>=\s*{_NUM})?$"
)

# Pattern 3: `[<subject>] [never] mentions <target>`
# Subject is optional; when present it names the variable whose value should
# mention the target (e.g. `greeting mentions name`). We keep it captured
    # mostly for readability - the check always runs against `target_var`.
_MENTIONS_RE = re.compile(
    r"^(?:(?P<subject>\w+)\s+)?(?P<neg>never\s+)?mentions\s+(?P<target>[\w\"' ]+)$"
)
_PROMISE_RE = re.compile(r"^promise\s+(?P<target>.+)$")
_APOLOGIZE_RE = re.compile(r"^apologize\s+more\s+than\s+(?P<n>\d+)\s+times?$")

# Pattern 4: `<core> when <cond>`   (conditional wrapper)
_WHEN_RE = re.compile(r"^(?P<core>.+?)\s+when\s+(?P<cond>.+)$")


class Verifier:
    """Evaluate must/never constraints against a namespace of bindings.

    `target_var` is the primary output variable being verified (e.g. the
    name of a `do llm as <name>` block). When a constraint mentions a bare
    attribute like `length <= 200 tokens` with no variable, we resolve it
    against `target_var`.
    """

    def __init__(self, bindings: Dict[str, Any], target_var: Optional[str] = None):
        self.bindings = bindings
        self.target_var = target_var

    # -- Public entry point --------------------------------------------------

    def verify(self, constraints: List[Constraint]) -> VerificationReport:
        report = VerificationReport()
        for c in constraints:
            self._check_one(c, report)
        return report

    # -- Dispatch ------------------------------------------------------------

    def _check_one(self, c: Constraint, report: VerificationReport) -> None:
        text = c.text.strip()

        # Conditional wrapper: skip if condition is not met.
        m = _WHEN_RE.match(text)
        if m:
            core = m.group("core").strip()
            cond = m.group("cond").strip()
            if not self._condition_holds(cond):
                return  # constraint not applicable
            text = core

        if _QUANT_RE.match(text):
            self._check_quantitative(text, c, report)
            return
        if _MENTIONS_RE.match(text):
            self._check_mentions(text, c, report)
            return
        if _APOLOGIZE_RE.match(text):
            self._check_apologize(text, c, report)
            return
        if c.kind == "never" and _PROMISE_RE.match(text):
            self._check_promise(text, c, report)
            return
        if _SEMANTIC_RE.match(text):
            self._check_semantic(text, c, report)
            return

        # Fallback: substring heuristic.
        report.warnings.append(
            f"constraint not statically analyzable, using heuristic: {c.text!r}"
        )
        self._check_heuristic(text, c, report)

    # -- Individual pattern checks ------------------------------------------

    def _resolve_var(self, var: str) -> Tuple[Optional[Any], bool]:
        """Return (value, found)."""
        if var in self.bindings:
            return self.bindings[var], True
        if self.target_var and var in ("length", "tokens", "tone", "reply"):
            # some attributes reference the target implicitly
            return self.bindings.get(self.target_var), True
        return None, False

    def _check_quantitative(
        self, text: str, c: Constraint, report: VerificationReport
    ) -> None:
        m = _QUANT_RE.match(text)
        assert m
        var = m.group("var")
        op = m.group("op")
        n = float(m.group(3))
        unit = (m.group("unit") or "").lower()

        # Special attributes: `length`, `tokens`, `confidence`.
        if var in ("length", "tokens"):
            value_src = self.bindings.get(self.target_var, "")
            measured = _count_tokens(str(value_src))
        elif var == "confidence":
            meta = self.bindings.get("_meta", {})
            measured = float(meta.get("confidence", 1.0))
        else:
            val, found = self._resolve_var(var)
            if not found:
                report.fail(c.kind, c.text, f"unknown variable {var!r}")
                return
            if isinstance(val, str):
                measured = float(len(val))
            elif isinstance(val, (int, float)):
                measured = float(val)
            else:
                report.fail(
                    c.kind, c.text,
                    f"cannot compare non-numeric value for {var!r}"
                )
                return

        ok = _cmp(measured, op, n)
        if c.kind == "must" and not ok:
            report.fail(
                c.kind, c.text,
                f"measured {var}={measured:g} does not satisfy {op} {n:g} {unit}".strip(),
            )
        if c.kind == "never" and ok:
            report.fail(
                c.kind, c.text,
                f"measured {var}={measured:g} matched forbidden {op} {n:g}",
            )

    def _check_mentions(
        self, text: str, c: Constraint, report: VerificationReport
    ) -> None:
        m = _MENTIONS_RE.match(text)
        assert m
        negated_in_text = bool(m.group("neg"))
        target = m.group("target").strip().strip("\"'")
        target_val = self._lookup_mention_target(target)
        haystack = str(self.bindings.get(self.target_var, "")).lower()
        found = target_val.lower() in haystack if target_val else False

        # Effective polarity: must-mention vs never-mention.
        want_present = (c.kind == "must") and not negated_in_text
        want_absent = (c.kind == "never") or negated_in_text

        if want_present and not found:
            report.fail(c.kind, c.text, f"output does not mention {target!r}")
        if want_absent and found:
            report.fail(c.kind, c.text, f"output mentions forbidden {target!r}")

    def _check_promise(
        self, text: str, c: Constraint, report: VerificationReport
    ) -> None:
        m = _PROMISE_RE.match(text)
        assert m
        target = m.group("target").strip()
        haystack = str(self.bindings.get(self.target_var, "")).lower()

        # Very rough heuristics per category.
        if "date" in target:
            if re.search(r"\b(20\d{2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|"
                         r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
                         r"\d+\s*(day|week|month))", haystack):
                report.fail(c.kind, c.text, "output appears to promise a specific date")
        else:
            if target.lower() in haystack:
                report.fail(c.kind, c.text, f"output appears to promise {target!r}")

    def _check_apologize(
        self, text: str, c: Constraint, report: VerificationReport
    ) -> None:
        m = _APOLOGIZE_RE.match(text)
        assert m
        limit = int(m.group("n"))
        haystack = str(self.bindings.get(self.target_var, "")).lower()
        count = len(re.findall(r"\b(sorry|apolog\w*)\b", haystack))
        if c.kind == "never" and count > limit:
            report.fail(
                c.kind, c.text,
                f"output apologizes {count} times (limit {limit})"
            )

    def _check_semantic(
        self, text: str, c: Constraint, report: VerificationReport
    ) -> None:
        m = _SEMANTIC_RE.match(text)
        assert m
        var = m.group("var")
        adj = m.group("adj").strip()
        min_conf = float(m.group(3)) if m.group(3) else 0.0

        value = self.bindings.get(
            var if var in self.bindings else self.target_var, ""
        )
        haystack = str(value).lower()

        # Ultra-lightweight adjective heuristics - real impl would call an LLM
        # verifier. MVP: check for adjective-family vocabulary.
        vocab = _ADJ_VOCAB.get(adj.lower(), [adj.lower()])
        hits = sum(1 for w in vocab if w in haystack)
        implied_conf = min(1.0, hits / max(1, len(vocab))) if hits else 0.0

        meta = self.bindings.get("_meta", {})
        confidence = float(meta.get("confidence", implied_conf))

        if c.kind == "must":
            if implied_conf == 0.0:
                report.fail(
                    c.kind, c.text,
                    f"no evidence that {var} is {adj!r}"
                )
            elif confidence < min_conf:
                report.fail(
                    c.kind, c.text,
                    f"confidence {confidence:.2f} below threshold {min_conf:.2f}"
                )
        if c.kind == "never" and implied_conf > 0.0:
            report.fail(
                c.kind, c.text,
                f"output appears to be {adj!r}"
            )

    def _check_heuristic(
        self, text: str, c: Constraint, report: VerificationReport
    ) -> None:
        haystack = str(self.bindings.get(self.target_var, "")).lower()
        # naive: if the constraint text's key noun appears, treat as present
        words = [w for w in re.findall(r"[a-zA-Z_]+", text) if len(w) > 3]
        hit = any(w.lower() in haystack for w in words)
        if c.kind == "must" and not hit:
            report.fail(c.kind, c.text, "heuristic check found no supporting evidence")
        if c.kind == "never" and hit:
            report.fail(c.kind, c.text, "heuristic check found forbidden pattern")

    # -- Conditionals --------------------------------------------------------

    def _condition_holds(self, cond: str) -> bool:
        """Evaluate a `when ...` condition. v0.1 supports `X implies "Y"`."""
        m = re.match(r'^(\w+)\s+implies\s+"([^"]+)"$', cond)
        if not m:
            return True  # unknown condition -> treat as always applicable
        var, needle = m.group(1), m.group(2)
        hay = str(self.bindings.get(var, "")).lower()
        return needle.lower() in hay

    # -- Helpers -------------------------------------------------------------

    def _lookup_mention_target(self, target: str) -> str:
        """Resolve a mention target. If it's a known variable, use its content;
        otherwise treat as a literal string."""
        if target in self.bindings:
            return str(self.bindings[target])
        # Known policy-style shorthand: strip `_policy` suffix etc.
        return target


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def _count_tokens(text: str) -> int:
    """Cheap token count (word + punctuation). Sufficient for MVP limits."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def _cmp(a: float, op: str, b: float) -> bool:
    return {
        "<": a < b,
        "<=": a <= b,
        ">": a > b,
        ">=": a >= b,
        "==": a == b,
        "!=": a != b,
    }[op]


# Small vocabulary used for adjective heuristics. Real systems would call an
# LLM classifier and record the resulting confidence.
_ADJ_VOCAB: Dict[str, List[str]] = {
    "empathetic": [
        "understand", "sorry", "feel", "appreciate", "hear you",
        "i can imagine", "that must", "frustrat",
    ],
    "factual": ["according", "data", "record", "evidence", "report"],
    "concise": ["brief", "short"],
    "formal": ["regards", "sincerely", "dear"],
}
