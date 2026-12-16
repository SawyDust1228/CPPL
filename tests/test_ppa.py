"""Regression tests for post-simulation IR optimization."""

import json
from pathlib import Path
import sys

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from cppl import AgentConfig, Case, Clock, CompileOptions, Design, In, Out, PPAOptions, Sequence, Step, module
from cppl.agents.backend import BackendResponse, DeepAgentsBackend
from cppl.agents.models import PPAMetrics
from cppl.agents.runtime import CompilationCoordinator
from cppl.cli import main
from cppl.ir.models import BinaryOp
from cppl.ir.parser import parse_design
from cppl.verification import ppa, synthesis
from cppl.verification.infer import infer_widths


linux_yosys = pytest.mark.skipif(
    sys.platform != "linux" or not (synthesis.YOSYS_BIN / "yosys").is_file(),
    reason="requires bundled Linux Yosys",
)


def output(source):
    return [{"op": "output", "args": {"out": source}}]


def binary(op, rhs):
    return [{"id": "value", "op": op, "args": ["x", rhs]}, *output("value")]


BASE_LEAF = [{"id": "zero", "op": "constant", "value": 0, "width": 8}, *binary("or", "zero")]


def coordinator(tmp_path, respond):
    class Backend:
        def __init__(self, config):
            pass

        def generate(self, system_prompt, user_prompt, *, output_tokens=None):
            return BackendResponse(json.dumps(respond(json.loads(user_prompt))), 0)

    return CompilationCoordinator(
        AgentConfig(
            cache_enabled=True, cache_dir=tmp_path / "cache",
            checkpoint_enabled=True, checkpoint_path=tmp_path / "checkpoint.db",
            max_parallelism=1, log_enabled=False, tool_mode="off",
        ),
        backend_factory=Backend,
        model_identity={"model": "test"},
    )


def test_candidate_requires_parent_simulation_and_pareto_improvement(tmp_path, monkeypatch):
    @module
    def Leaf(x: In[8], y: In[8]) -> Out[8]:
        """Pass through x."""

    @module(patterns=[Case({"x": 4, "y": 2}, {"out": 4})])
    def Left(x: In[8], y: In[8]) -> Out[8]:
        result = Leaf(x, y)
        return f"Forward {result}."

    @module
    def Right(x: In[8], y: In[8]) -> Out[8]:
        result = Leaf(x, y)
        return f"Forward {result}."

    wanted = iter([output("y"), binary("and", "x"), binary("xor", "x"), binary("or", "x"), output("x")])
    generation_order = []

    def respond(request):
        name = request["module"]
        if name == "Leaf":
            assert [p["module"] for p in request["design_context"]["parents"]] == ["Left", "Right"]
        else:
            assert "design_context" not in request
        if request["task"] == "optimize_module_body":
            generation_order.append(name)
            assert "synthesis" in request and "candidate" in request
            return next(wanted) if name == "Leaf" else request["candidate"]
        return BASE_LEAF if name == "Leaf" else output(request["instances"][0]["outputs"][0]["id"])

    def measure(modules, widths, top):
        leaf = next(mod for mod in modules if mod.name == "Leaf")
        first = leaf.body[0]
        if isinstance(first, BinaryOp):
            if first.op == "xor":
                # The static module patterns are empty, but an ancestor rejects invalid behavior.
                pytest.fail("a candidate that fails parent simulation reached synthesis")
            if first.op == "and":
                return PPAMetrics(11, 4) if top == "Right" else PPAMetrics(5, 3)
            return PPAMetrics(10, 4)
        if first.op == "output":
            assert first.args["out"] == "x"
            return PPAMetrics(2, 1)
        return PPAMetrics(10, 4)

    monkeypatch.setattr(ppa, "synthesize", measure)
    runner = coordinator(tmp_path, respond)
    report = runner.compile([Right, Leaf, Left], options=CompileOptions(ppa=PPAOptions(5)))
    assert report.success, {name: item.error for name, item in report.failures.items()}
    assert generation_order == ["Leaf"] * 5 + ["Right"] * 5 + ["Left"] * 5
    leaf = report.ppa.modules["Leaf"]
    assert leaf.patterns_checked == 0
    assert leaf.baseline == PPAMetrics(10, 4) and leaf.final == PPAMetrics(2, 1)
    assert [item.accepted for item in leaf.attempts] == [False, False, False, False, True]
    assert "pattern" in leaf.attempts[0].reason.lower()
    assert "regresses top 'Right'" in leaf.attempts[1].reason
    assert "pattern" in leaf.attempts[2].reason.lower()
    assert "without regression" in leaf.attempts[3].reason
    assert report.ppa.top_baselines == {name: PPAMetrics(10, 4) for name in ("Right", "Left")}
    assert report.ppa.top_final == {name: PPAMetrics(2, 1) for name in ("Right", "Left")}
    assert report.module_reports["Leaf"].module_dict["body"] == output("x")
    assert report.module_reports["Left"].dependency_hashes["Leaf"] == report.module_reports["Leaf"].artifact_hash

    ordinary = runner.compile([Right, Leaf, Left])
    assert ordinary.success and ordinary.resumed_modules == 3
    assert ordinary.ppa is None and ordinary.module_reports["Leaf"].module_dict["body"] == BASE_LEAF


def test_simulation_failure_does_not_start_synthesis(tmp_path, monkeypatch):
    @module(patterns=[Case({"x": 1, "y": 0}, {"out": 1})])
    def Checked(x: In[1], y: In[1]) -> Out[1]:
        """Pass through x."""

    def unexpected_measurement(*args):
        pytest.fail("synthesis ran before simulation succeeded")

    monkeypatch.setattr(ppa, "synthesize", unexpected_measurement)
    report = coordinator(tmp_path, lambda request: output("y")).compile(
        [Checked], max_retries=1, options=CompileOptions(ppa=PPAOptions()),
    )
    assert not report.success and report.ppa is None


@pytest.mark.parametrize("baseline_fails", [False, True])
def test_cli_ppa_reports_and_timeouts(tmp_path, monkeypatch, capsys, baseline_fails):
    source = tmp_path / "design.py"
    source.write_text(
        'from cppl import Design, In, Out, module\n'
        '@module\ndef Example(x: In[8]) -> Out[8]:\n    """Pass through x."""\n'
        'design = Design().add(Example)\n',
        encoding="utf-8",
    )
    runner = coordinator(tmp_path, lambda request: BASE_LEAF if request["task"] == "generate_module_body" else output("x"))
    monkeypatch.setattr("cppl.design.compile_modules_with_report", lambda mods, **kw: runner.compile(mods, options=kw.get("options")))

    def measure(modules, widths, top):
        assert top == "Example"
        if baseline_fails or modules[0].body[0].op == "output":
            raise synthesis.SynthesisError(f"Yosys synthesis for '{top}': timed out after 60 seconds")
        return PPAMetrics(1, 0)

    monkeypatch.setattr(ppa, "synthesize", measure)
    status = main([str(source), "--verilog", "--optimize-ppa", "--ppa-iterations", "1"])
    stdout, stderr = capsys.readouterr()
    if baseline_fails:
        assert status == 1 and not stdout
        assert "PPA baseline failed" in stderr and "Example" in stderr
    else:
        assert status == 0 and "module Example" in stdout and "Yosys" not in stdout
        report = json.loads(stderr.splitlines()[-1])
        assert report["modules"]["Example"]["final"] == {"cell_count": 1, "logic_depth": 0, "power": None}
        assert "timed out" in report["modules"]["Example"]["attempts"][0]["reason"]


def test_design_switches_between_default_and_optimized_results(tmp_path, monkeypatch):
    @module
    def Example(x: In[8]) -> Out[8]:
        """Pass through x."""

    runner = coordinator(tmp_path, lambda req: BASE_LEAF if req["task"] == "generate_module_body" else output("x"))
    monkeypatch.setattr("cppl.design.compile_modules_with_report", lambda mods, **kw: runner.compile(mods, options=kw.get("options")))
    monkeypatch.setattr(ppa, "synthesize", lambda modules, widths, name: PPAMetrics(len(modules[0].body), 0))
    design = Design().add(Example)
    base = design.compile_with_report()
    options = CompileOptions(ppa=PPAOptions(1))
    assert design.compile(options=options)[0]["body"] == output("x")
    assert design.last_compile_report.ppa.modules["Example"].attempts[0].accepted
    assert design.compile_with_report() is base and base.modules[0]["body"] == BASE_LEAF


@linux_yosys
def test_real_yosys_measures_sequential_and_hierarchical_designs():
    examples = Path(__file__).resolve().parents[1] / "examples" / "json"
    registers = parse_design((examples / "register.json").read_text())
    assert synthesis.synthesize(registers, infer_widths(registers), "BasicReg") == PPAMetrics(8, 0)
    hierarchy = parse_design((examples / "hierarchy.json").read_text())
    widths = infer_widths(hierarchy)
    adder = synthesis.synthesize(hierarchy, widths, "Adder8")
    assert adder.cell_count > 0 and adder.logic_depth > 0
    assert synthesis.synthesize(hierarchy, widths, "Top") == adder


@linux_yosys
def test_real_yosys_accepts_a_smaller_register_after_structured_agent_edits(tmp_path):
    @module(patterns=[Sequence([
        Step({"clk": 0, "x": 7}, {"out": 0}),
        Step({"clk": 1}, {"out": 1}),
        Step({"clk": 0, "x": 3}, {"out": 1}),
        Step({"clk": 1}, {"out": 0}),
    ])])
    def ClockedParity(clk: Clock, x: In[8]) -> Out[1]:
        """Output the parity of x sampled on rising edges."""

    class ToolModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    def tool_call(name, arguments, call_id):
        return AIMessage(content="", tool_calls=[{"name": name, "args": arguments, "id": call_id}])

    original = [
        {"id": "sample", "op": "reg", "args": ["x"], "clock": "clk"},
        {"id": "parity", "op": "xor_reduce", "args": ["sample"]},
        *output("parity"),
    ]
    model = ToolModel(responses=[
        AIMessage(content=json.dumps(original)),
        tool_call("edit_ir_op", {"action": "replace", "value_id": "sample",
                  "operation": {"op": "xor_reduce", "args": ["x"]}}, "compute-parity"),
        tool_call("edit_ir_op", {"action": "replace", "value_id": "parity",
                  "operation": {"op": "reg", "args": ["sample"], "clock": "clk"}}, "sample-parity"),
        tool_call("submit_ir", {}, "submit-parity"),
    ])
    runner = CompilationCoordinator(
        AgentConfig(cache_enabled=False, checkpoint_enabled=False, log_enabled=False,
                    cache_dir=tmp_path / "cache", tool_mode="required"),
        backend_factory=lambda resolved: DeepAgentsBackend(resolved, chat_model=model),
        model_identity={"model": "test"},
    )
    report = runner.compile([ClockedParity], options=CompileOptions(ppa=PPAOptions(1)))
    assert report.success, report.design_error
    result = report.ppa.modules["ClockedParity"]
    assert result.attempts[0].accepted, result.attempts[0].reason
    assert result.baseline.cell_count - result.final.cell_count == 7
    assert result.final.logic_depth <= result.baseline.logic_depth
    assert report.modules[0]["body"][0]["op"] == "xor_reduce"
