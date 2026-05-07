"""Command-line interface for Japalitynil.

Usage:
    jnl run <file.jnl|file.nnl> [--input TEXT] [--provider mock|openai|anthropic|ollama]
    jnl compile <file.jnl>      (emit JNL-N neural-native source)
    jnl plan <file.jnl|file.nnl>
    jnl check <file.jnl|file.nnl>      (parse+plan only, exit 0 if OK)
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from .executor import ExecutionError, Executor
from .neural import is_neural_source, parse_neural, program_to_neural
from .parser import ParseError, parse
from .planner import PlanError, plan
from .providers import ProviderError, provider_from_config


def main(argv: Optional[List[str]] = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="jnl", description="Japalitynil CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="execute a .jnl program")
    p_run.add_argument("file")
    p_run.add_argument("--input", default=None, help="value for @input")
    p_run.add_argument(
        "--no-warn", action="store_true", help="suppress compile warnings"
    )
    p_run.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "openai", "openai-compatible", "anthropic", "ollama"],
        help="LLM provider to use (default: mock)",
    )
    p_run.add_argument("--model", default=None, help="provider model name")
    p_run.add_argument(
        "--base-url", default=None, help="override provider base URL"
    )
    p_run.add_argument(
        "--api-key",
        default=None,
        help="API key for hosted providers (prefer env vars in shell history)",
    )
    p_run.add_argument(
        "--api-key-env",
        default=None,
        help="environment variable containing the API key",
    )
    p_run.add_argument(
        "--consistency",
        type=int,
        default=1,
        help="sample the provider N times and use agreement as confidence",
    )
    p_run.add_argument(
        "--prompt-mode",
        choices=["auto", "structured", "neural"],
        default="auto",
        help="prompt format sent to LLM steps (auto uses neural for JNL-N files)",
    )

    p_compile = sub.add_parser(
        "compile", help="compile JNL-H source into JNL-N neural-native source"
    )
    p_compile.add_argument("file")

    p_plan = sub.add_parser(
        "plan", help="show compiled execution plan (no LLM call)"
    )
    p_plan.add_argument("file")

    p_check = sub.add_parser(
        "check", help="validate syntax and plan; no execution"
    )
    p_check.add_argument("file")

    args = parser.parse_args(argv)

    try:
        with open(args.file, "r", encoding="utf-8") as f:
            source = f.read()
    except OSError as e:
        print(f"error: cannot read {args.file}: {e}", file=sys.stderr)
        return 2

    try:
        source_is_neural = is_neural_source(source)
        program = parse_neural(source, filename=args.file) if source_is_neural else parse(source, filename=args.file)
        compiled = plan(program)
    except (ParseError, PlanError) as e:
        print(f"compile error: {e}", file=sys.stderr)
        return 1

    if args.cmd == "compile":
        print(program_to_neural(program), end="")
        return 0

    if args.cmd == "plan":
        print(compiled.render())
        return 0

    if args.cmd == "check":
        print(f"OK: {args.file} parsed and planned successfully.")
        for w in compiled.warnings:
            print(f"warning: {w}", file=sys.stderr)
        return 0

    # args.cmd == "run"
    if not getattr(args, "no_warn", False):
        for w in compiled.warnings:
            print(f"warning: {w}", file=sys.stderr)

    base_dir = os.path.dirname(os.path.abspath(args.file)) or "."
    try:
        llm = provider_from_config(
            args.provider,
            model=args.model,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            base_url=args.base_url,
            consistency=args.consistency,
        )
        prompt_mode = args.prompt_mode
        if prompt_mode == "auto":
            prompt_mode = "neural" if source_is_neural else "structured"
        result = Executor(llm, prompt_mode=prompt_mode).run(
            compiled, input_value=args.input, base_dir=base_dir
        )
    except (ExecutionError, ProviderError) as e:
        print(f"runtime error: {e}", file=sys.stderr)
        return 1

    for line in result.trace:
        print(f"[trace] {line}", file=sys.stderr)
    if result.return_value is not None:
        print(result.return_value)
    return 0


# Additional CLI commands for advanced features
def cmd_synthesize(args):
    """Synthesize a program from examples."""
    import json
    from .advanced_features import ProgramSynthesizer, Example, SynthesisStrategy
    
    try:
        examples_data = json.loads(args.examples)
        examples = [
            Example(
                inputs=ex.get("inputs", {}),
                output=ex.get("output"),
                description=ex.get("description", "")
            )
            for ex in examples_data
        ]
        
        strategy = SynthesisStrategy[args.strategy.upper()]
        result = ProgramSynthesizer.from_examples(examples, strategy)
        
        print(f"Confidence: {result.confidence:.2%}")
        print(result.program)
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_testgen(args):
    """Generate test cases."""
    import json
    from .advanced_features import TestGenerator
    
    try:
        schema = json.loads(args.schema) if args.schema else {"input": "string"}
        suite = TestGenerator.generate_tests(
            args.program,
            schema,
            num_tests=args.num_tests
        )
        
        print(f"Generated {len(suite.test_cases)} tests ({suite.coverage_percentage:.1f}% coverage)")
        for i, test in enumerate(suite.test_cases, 1):
            print(f"{i}. {test.name}")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_repl(args):
    """Start interactive REPL."""
    from .advanced_features import InteractiveREPL
    
    try:
        repl = InteractiveREPL()
        repl.start()
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


# Register new commands in main()
def register_new_commands(parser):
    """Register synthesize, test-gen, and repl commands."""
    
    # Synthesize command
    p_synth = parser.add_parser("synthesize", help="synthesize program from examples")
    p_synth.add_argument("examples", help="JSON array of examples")
    p_synth.add_argument("--strategy", default="hybrid", 
                        choices=["literal", "pattern", "constraint", "hybrid"])
    p_synth.set_defaults(func=cmd_synthesize)
    
    # Test generation command
    p_test = parser.add_parser("test-gen", help="generate test cases")
    p_test.add_argument("program", help="program name")
    p_test.add_argument("--schema", help="input schema JSON")
    p_test.add_argument("--num-tests", type=int, default=10)
    p_test.set_defaults(func=cmd_testgen)
    
    # REPL command
    p_repl = parser.add_parser("repl", help="interactive REPL")
    p_repl.set_defaults(func=cmd_repl)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
