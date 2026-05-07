from pathlib import Path

from japalitynil import Executor, MockLLMProvider, parse, plan, program_to_neural


ROOT = Path(__file__).parent.parent


def test_greeting_program_runs_with_mock_provider():
    source = (ROOT / "examples" / "greeting.jnl").read_text(encoding="utf-8")
    compiled = plan(parse(source))
    result = Executor(MockLLMProvider()).run(compiled, input_value="Alice")
    assert "Alice" in result.return_value


def test_greeting_compiles_to_neural_ir():
    source = (ROOT / "examples" / "greeting.jnl").read_text(encoding="utf-8")
    program = parse(source)
    neural = program_to_neural(program)
    assert neural.startswith("@JNL-N/")
    assert "L|greeting" in neural


def test_customer_reply_plan_renders():
    source = (ROOT / "examples" / "customer_reply.jnl").read_text(encoding="utf-8")
    compiled = plan(parse(source))
    rendered = compiled.render()
    assert "customer_msg" in rendered
    assert "reply" in rendered
