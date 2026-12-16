"""Synchronization checks for the RV32I CPU example and problem image."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from cppl.agents.context import build_agent_context, build_design_context
from cppl.agents.hierarchy import build_hierarchy_plan


CPU_EXAMPLE = Path(__file__).parents[1] / "examples" / "python" / "cpu.py"


def load_cpu_example():
    spec = importlib.util.spec_from_file_location("cppl_cpu_example", CPU_EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cpu_pattern_loads_current_problem_image():
    cpu = load_cpu_example()
    expected_words = {
        index: int(word, 16)
        for index, word in enumerate(
            cpu.INSTRUCTION_IMAGE.read_text(encoding="utf-8").split()
        )
    }

    pattern = cpu.CPU.patterns[0]
    assert dict(pattern.fixtures[0].words) == expected_words
    assert dict(pattern.fixtures[0].words) == cpu.PROGRAM_WORDS


def test_ctrl_receives_complete_encoding_tables_and_parent_wiring():
    cpu = load_cpu_example()
    plan = build_hierarchy_plan(cpu.design._modules)
    sources = build_design_context("ctrl", plan)
    prompt = build_agent_context(
        cpu.ctrl, [], [], design_context=sources,
        input_budget_tokens=cpu.design.agent_config.resolve().input_budget_tokens,
    )
    payload = json.loads(prompt.user_prompt)
    assert payload["requirements"] == cpu.ctrl.docstring
    assert payload["instances"] == []
    assert len(payload["patterns"]) == len(cpu.ctrl.patterns)
    parent, = payload["design_context"]["parents"]
    assert parent["requirements"] == cpu.CPU.docstring
    assert "comp_ctrl is ctrl_BrType" in parent["requirements"]
    instances = {inst["module"]: inst for inst in parent["instances"]}
    assert instances["branch"]["args"]["Type"] == "comp_ctrl"
    assert instances["mem"]["args"]["dm_rd_ctrl"] == "dm_rd_ctrl"
    assert {out["port"]: out["id"] for out in instances["ctrl"]["outputs"]}["BrType"] == "ctrl_BrType"
    assert all("placement" not in inst for inst in instances.values())
    siblings = payload["design_context"]["siblings"]
    assert {s["module"] for s in siblings} == {"alu", "branch", "mem", "imm", "reg_file", "pc"}
    for sibling in siblings:
        assert set(sibling) == {"module", "ports", "requirements"}
        assert sibling["requirements"] == plan.by_name[sibling["module"]].docstring
    assert "fixtures" not in parent and "patterns" not in parent
    assert not prompt.omitted_modules


def test_cpu_pattern_checks_current_program_final_state():
    cpu = load_cpu_example()
    pattern = cpu.CPU.patterns[0]
    final_step = pattern.steps[-1]

    assert len(cpu.PROGRAM_WORDS) == 46
    assert final_step.inputs == {"clk": 1}
    assert final_step.probes == {
        "pc0.pc": 0x0B4,
        "reg_file0.reg_file[0]": 0,
        "reg_file0.reg_file[20]": 2,
        "reg_file0.reg_file[21]": 3,
        "reg_file0.reg_file[22]": 4,
        "mem0.mem[66]": 2,
    }
