"""Tests for cppl.compiler: JSON extraction, prompt building, and compile flow."""

import json

import pytest

from cppl.frontend.types import In, Out
from cppl.frontend.module import module, ModuleDef, PortInfo, InstanceCall
from cppl.agents.worker import (
    extract_json_array,
    build_ports_dict,
    build_instance_ops,
    build_stub_modules,
)
from cppl.frontend.compiler import CompileResult
from cppl.agents.context import GENERATION_SYSTEM_PROMPT, build_agent_context
from cppl.harness.schema import IRSchemaError, validate_ir_body


# -----------------------------------------------------------------------
# JSON extraction
# -----------------------------------------------------------------------


class TestExtractJson:
    def test_plain_array(self):
        text = '[{"id":"x","op":"constant","value":0,"width":8},{"op":"output","args":{"out":"x"}}]'
        arr = extract_json_array(text)
        assert isinstance(arr, list)
        assert len(arr) == 2


class TestIRSchemaDiagnostics:
    def test_reports_all_schema_errors(self):
        candidate = [
            {"id": "1", "op": "constant", "value": 0, "width": 0},
            {"id": "sum", "op": "add", "args": ["a"]},
        ]
        with pytest.raises(IRSchemaError) as error:
            validate_ir_body(candidate)

        assert len(error.value.issues) >= 3
        locations = {issue.location for issue in error.value.issues}
        assert any(location.startswith("0") for location in locations)
        assert any(location.startswith("1") for location in locations)

    def test_markdown_fenced(self):
        text = '```json\n[{"op":"output","args":{"out":"a"}}]\n```'
        arr = extract_json_array(text)
        assert arr[0]["op"] == "output"

    def test_markdown_no_lang(self):
        text = '```\n[{"op":"output","args":{}}]\n```'
        arr = extract_json_array(text)
        assert len(arr) == 1

    def test_with_surrounding_text(self):
        text = 'Here is the body:\n```json\n[{"op":"output","args":{}}]\n```\nDone.'
        arr = extract_json_array(text)
        assert arr[0]["op"] == "output"

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError):
            extract_json_array("this is not json")

    def test_truncated_json_raises(self):
        with pytest.raises(ValueError, match="complete JSON array"):
            extract_json_array('[{"op":"output"}')

    def test_incomplete_fence_raises(self):
        with pytest.raises(ValueError, match="fence is incomplete"):
            extract_json_array('```json\n[{"op":"output"}]')


# -----------------------------------------------------------------------
# Ports dict builder
# -----------------------------------------------------------------------


class TestPortsDict:
    def test_basic(self):
        @module
        def M(a: In[8]) -> Out[1]:
            """doc."""
            pass

        d = build_ports_dict(M)
        assert d == {
            "a": {"dir": "input", "width": 8},
            "out": {"dir": "output", "width": 1},
        }

    def test_multi_output(self):
        @module
        def M(x: In[2]) -> {"y": Out[4], "z": Out[1]}:
            """doc."""
            pass

        d = build_ports_dict(M)
        assert "y" in d
        assert d["y"]["dir"] == "output"
        assert d["z"]["width"] == 1


# -----------------------------------------------------------------------
# Prompt building
# -----------------------------------------------------------------------


class TestPromptBuilding:
    def test_user_prompt_contains_module_name(self):
        @module
        def Adder(a: In[8], b: In[8]) -> Out[8]:
            """out = a + b."""
            pass

        prompt = json.loads(build_agent_context(Adder, [], []).user_prompt)
        assert prompt["module"] == "Adder"
        assert prompt["ports"][0] == {"name": "a", "direction": "input", "width": 8, "type": "bits"}
        assert prompt["requirements"] == "out = a + b."

    def test_system_prompt_not_empty(self):
        assert len(GENERATION_SYSTEM_PROMPT) > 100
        assert "output" in GENERATION_SYSTEM_PROMPT
        assert "constant" in GENERATION_SYSTEM_PROMPT


# -----------------------------------------------------------------------
# CompileResult dataclass
# -----------------------------------------------------------------------


class TestCompileResult:
    def test_success(self):
        r = CompileResult(module_dict={"name": "X"}, success=True, attempts=1)
        assert r.success
        assert r.error is None

    def test_failure(self):
        r = CompileResult(success=False, error="boom", attempts=3)
        assert not r.success
        assert r.error == "boom"


# -----------------------------------------------------------------------
# Prompt with instances
# -----------------------------------------------------------------------


class TestPromptWithInstances:
    def test_user_prompt_with_instances(self):
        @module
        def Adder8(a: In[8], b: In[8]) -> Out[8]:
            """out equals a plus b."""
            pass

        @module
        def ALU(
            op_code: In[2], op_a: In[8], op_b: In[8]
        ) -> {"res": Out[8], "zero": Out[1]}:
            adder8_out = Adder8(op_a, op_b)
            return f"res = {adder8_out} when op_code is 00. zero = 1 when res is 0."

        prompt = json.loads(build_agent_context(ALU, ALU.instances, []).user_prompt)
        instance, = prompt["instances"]
        assert instance["placement"] == "already_preplaced"
        assert instance["module"] == "Adder8"
        assert instance["args"] == {"a": "op_a", "b": "op_b"}
        assert instance["outputs"] == [{"id": "adder8_out", "port": "out", "width": 8, "type": "bits"}]

    def test_user_prompt_no_instances(self):
        @module
        def Simple(a: In[8]) -> Out[8]:
            """out = a."""
            pass

        prompt = json.loads(build_agent_context(Simple, [], []).user_prompt)
        assert not prompt["instances"]


# -----------------------------------------------------------------------
# Instance ops and stub generation
# -----------------------------------------------------------------------


class TestInstanceOps:
    def test_instance_ops(self):
        inst = InstanceCall(
            name=None,
            target_name="Adder8",
            target_ports=[
                PortInfo("a", 8, "input"),
                PortInfo("b", 8, "input"),
                PortInfo("out", 8, "output"),
            ],
            input_map={"a": "x", "b": "y"},
            output_ids=["adder8_out"],
        )
        ops = build_instance_ops([inst])
        assert len(ops) == 1
        assert ops[0]["op"] == "instance"
        assert ops[0]["module"] == "Adder8"
        assert ops[0]["id"] == ["adder8_out"]
        assert ops[0]["args"] == {"a": "x", "b": "y"}

    def test_make_stub_dicts(self):
        inst = InstanceCall(
            name=None,
            target_name="Adder8",
            target_ports=[
                PortInfo("a", 8, "input"),
                PortInfo("b", 8, "input"),
                PortInfo("out", 8, "output"),
            ],
            input_map={"a": "x", "b": "y"},
            output_ids=["adder8_out"],
        )
        stubs = build_stub_modules([inst])
        assert len(stubs) == 1
        stub = stubs[0]
        assert stub["name"] == "Adder8"
        assert "a" in stub["ports"]
        assert "out" in stub["ports"]
        assert stub["body"][-1]["op"] == "output"

    def test_make_stub_deduplicates(self):
        inst1 = InstanceCall(
            name=None,
            target_name="Adder8",
            target_ports=[
                PortInfo("a", 8, "input"),
                PortInfo("b", 8, "input"),
                PortInfo("out", 8, "output"),
            ],
            input_map={"a": "x", "b": "y"},
            output_ids=["adder8_out"],
        )
        inst2 = InstanceCall(
            name=None,
            target_name="Adder8",
            target_ports=inst1.target_ports,
            input_map={"a": "p", "b": "q"},
            output_ids=["adder8_out_1"],
        )
        stubs = build_stub_modules([inst1, inst2])
        assert len(stubs) == 1
