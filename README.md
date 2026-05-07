# Japalitynil

> A compact research prototype for an **LLM-oriented workflow DSL**.

Japalitynil is a small language and runtime for describing LLM workflows as
explicit programs instead of long prompt strings. A workflow declares its
**goal**, its **known context**, its **constraints**, and the **steps** that
combine LLM reasoning with exact native code.

The project is intentionally small. It focuses on the parts that are most
useful to think about when building reliable LLM workflows: syntax, a compact
intermediate representation, planning, execution, and constraint verification.

---

## Why a DSL for LLM workflows?

Most production LLM code today still looks like this:

```python
prompt = f"""
Answer the customer politely.
Customer: {msg}
Policy: {policy}
Rules:
- be empathetic
- do not promise dates
- keep it short
"""
response = llm.complete(prompt)
```

This works, but the important structure is hidden:

- the **goal** is buried in prose
- the **constraints** live inside string literals
- the **verification logic** is reinvented per project
- the **boundary** between exact code and LLM behavior is unclear

Japalitynil makes each of those pieces a first-class language construct, so a
runtime can inspect, plan, execute, and verify them.

---

## A first look

### Source program (`.jnl`)

```jnl
goal: greet the user warmly

know:
  name = @input

do llm as greeting:
  using name
  produce a one-line greeting that mentions name
  verify: must

must:
  greeting mentions name
  length <= 30 tokens

return greeting
```

### Compact IR (`.nnl`)

```text
@JNL-N/0.2
G|greet the user warmly
K|name|$in
M|greeting mentions name
M|length <= 30 tokens
L|greeting|name|M|produce a one-line greeting that mentions name
R|greeting
```

The IR is not about shorter code for humans. It is a stable, opcode-style
representation that the runtime and downstream tooling can rely on.

---

## Execution model

A workflow is built from typed steps:

- `do llm` — semantic, language-heavy work executed by an LLM provider
- `do native` — exact computation executed by a sandboxed Python step
- `do tool` — calls into a registered external tool

Constraints declared with `must` and `never` are checked by the verifier after
each LLM step; failed constraints can trigger a guided retry with feedback.

---

## What this repository contains

- A parser for the human-readable `.jnl` syntax
- A compiler and parser for the compact `.nnl` IR
- A planner that builds a typed execution plan with static checks
- An executor with retry-on-failure for LLM steps
- A constraint verifier for `must` / `never`
- A small CLI: `run`, `plan`, `compile`, `check`
- Provider abstractions: mock, OpenAI-compatible, Anthropic, Ollama,
  and a self-consistency wrapper
- Example programs and smoke tests

---

## Installation

```bash
git clone https://github.com/YOUR_NAME/japalitynil.git
cd japalitynil
pip install .
```

Or run directly from a source checkout without installing:

```bash
python3 -m japalitynil.cli --help
```

---

## Quick start

Run a workflow with the default mock provider:

```bash
jnl run examples/greeting.jnl --input "Alice"
```

Compile a `.jnl` program to its compact IR:

```bash
jnl compile examples/greeting.jnl
```

Execute the compact IR directly:

```bash
jnl run examples/greeting.nnl --input "Alice"
```

Inspect the static execution plan:

```bash
jnl plan examples/customer_reply.jnl
```

Use a local Ollama model:

```bash
jnl run examples/customer_reply.jnl \
  --provider ollama \
  --model llama3.1:8b \
  --input "I want my money back!"
```

---

## Examples

- `examples/greeting.jnl` — minimal program covering `goal`, `know`, `must`,
  `do llm`, `verify`, and `return`.
- `examples/customer_reply.jnl` — file-loaded context via `@file`,
  `must` / `never` constraints, a verified LLM step, and a `do native python`
  audit step.

---

## Status

Japalitynil is a research prototype. The language surface is intentionally
small and may evolve. APIs are not yet stable.

---

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

---

## License

MIT — see [`LICENSE`](LICENSE).

Copyright (c) 2026 Japality Limited.
