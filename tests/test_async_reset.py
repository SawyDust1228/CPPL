"""Async reset semantics shared by JSON-IR simulation and CIRCT export."""

import shutil
import subprocess

import pytest

from cppl import Interpreter
from cppl.harness.schema import IRSchemaError, validate_ir_body
from cppl.ir.errors import ParseError
from cppl.ir.parser import parse_design


def register_module(*, active_low=False):
    reset = "rst"
    body = []
    if active_low:
        reset = "asserted"
        body.append({"op": "not", "id": reset, "args": ["rst"]})
    body.extend([
        {
            "op": "reg", "id": "r", "args": ["d"], "clock": "clk",
            "reset": reset, "resetValue": "0xa", "enable": "en", "asyncReset": True,
        },
        {"op": "output", "args": {"q": "r"}},
    ])
    return {
        "name": "Register",
        "ports": {
            "clk": {"dir": "input", "width": 1, "type": "clock"},
            "rst": {"dir": "input", "width": 1},
            "en": {"dir": "input", "width": 1},
            "d": {"dir": "input", "width": 8},
            "q": {"dir": "output", "width": 8},
        },
        "body": body,
    }


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_flag_requires_boolean(value):
    mod = register_module()
    mod["body"][0]["asyncReset"] = value
    with pytest.raises(ParseError, match="asyncReset"):
        parse_design(mod)
    with pytest.raises(IRSchemaError, match="asyncReset"):
        validate_ir_body(mod["body"])


@pytest.mark.parametrize("field", ["reset", "resetValue"])
def test_async_reset_requires_signal_and_value(field):
    mod = register_module()
    del mod["body"][0][field]
    with pytest.raises(ParseError, match=field):
        parse_design(mod)
    with pytest.raises(IRSchemaError, match=field):
        validate_ir_body(mod["body"])


def test_flag_has_no_memory_semantics():
    mod = register_module()
    mod["body"][0]["op"] = "mem"
    with pytest.raises(ParseError, match="asyncReset"):
        parse_design(mod)


@pytest.mark.parametrize("flag", [False, None])
def test_legacy_registers_remain_synchronous(flag):
    mod = register_module()
    reg = mod["body"][0]
    if flag is None:
        del reg["asyncReset"]
    else:
        reg["asyncReset"] = flag
    assert validate_ir_body(mod["body"]) == mod["body"]
    sim = Interpreter.from_json(mod)
    assert sim.evaluate({"rst": 1}) == {"q": 0}
    assert sim.evaluate({"clk": 1}) == {"q": 10}


def test_assert_hold_and_release_without_clock_edges():
    sim = Interpreter.from_json(register_module())
    assert sim.evaluate({"clk": 1, "d": 7, "en": 1}) == {"q": 7}
    assert sim.evaluate({"en": 0, "rst": 1}) == {"q": 10}
    assert sim.evaluate({"rst": 0, "en": 1}) == {"q": 10}
    assert sim.evaluate({"clk": 0}) == {"q": 10}
    assert sim.evaluate({"clk": 1}) == {"q": 7}
    assert sim.evaluate({"clk": 0, "rst": 1}) == {"q": 10}
    assert sim.evaluate({"clk": 1, "d": 42}) == {"q": 10}
    assert sim.evaluate({"rst": 0}) == {"q": 10}
    sim.evaluate({"clk": 0})
    assert sim.evaluate({"clk": 1}) == {"q": 42}


def test_nested_registers_reset_independently():
    child = register_module(active_low=True)
    del child["body"][1]["enable"]
    del child["ports"]["en"]
    top = {"name": "Top", "ports": {}, "body": []}
    for n in ("a", "b"):
        for key, port in child["ports"].items():
            top["ports"][key + n] = port
        top["body"].append({
            "op": "instance", "name": n, "module": "Register", "id": ["r" + n],
            "args": {port: port + n for port in ("clk", "rst", "d")},
        })
    top["body"].append({"op": "output", "args": {"qa": "ra", "qb": "rb"}})
    sim = Interpreter.from_json([child, top], top="Top")
    assert sim.peek_outputs() == {"qa": 10, "qb": 10}
    sim.evaluate({"rsta": 1, "rstb": 1, "da": 2, "db": 3})
    assert sim.evaluate({"clka": 1}) == {"qa": 2, "qb": 10}
    assert sim.evaluate({"clkb": 1}) == {"qa": 2, "qb": 3}
    assert sim.evaluate({"rsta": 0}) == {"qa": 10, "qb": 3}
    sim.reset_state()
    assert sim.peek_outputs() == {"qa": 10, "qb": 10}


@pytest.mark.parametrize("optimize", [False, True])
def test_active_low_reset_in_systemverilog(tmp_path, optimize):
    pytest.importorskip("pycde")
    from cppl.codegen import generate_mlir, generate_verilog
    from cppl.verification.infer import infer_widths

    modules = parse_design(register_module(active_low=True))
    widths = infer_widths(modules)
    mlir = generate_mlir(modules, widths)
    assert "seq.firreg" in mlir and "reset async" in mlir
    assert "comb.mux" in mlir
    sv = generate_verilog(modules, widths, optimize=optimize)
    assert "posedge clk or " in sv
    if not all(shutil.which(tool) for tool in ("iverilog", "vvp")):
        pytest.skip("Icarus Verilog is required for waveform checks")
    tb = """
module tb;
  reg clk = 0, rst = 1, en = 1;
  reg [7:0] d = 7;
  wire [7:0] q;
  Register dut(.*);
  initial begin
    #1 clk = 1;
    #1 if (q !== 7) $fatal;
    en = 0; rst = 0;
    #1 if (q !== 10) $fatal;
    en = 1; d = 42; clk = 0;
    #1 clk = 1;
    #1 if (q !== 10) $fatal;
    rst = 1;
    #1 if (q !== 10) $fatal;
    clk = 0;
    #1 clk = 1;
    #1 if (q !== 42) $fatal;
    en = 0; d = 1; clk = 0;
    #1 clk = 1;
    #1 if (q !== 42) $fatal;
    $finish;
  end
endmodule
"""
    (tmp_path / "dut.sv").write_text(sv + tb, encoding="utf-8")
    for command in (["iverilog", "-g2012", "-o", "simv", "dut.sv"], ["vvp", "simv"]):
        result = subprocess.run(
            command, cwd=tmp_path, input="", capture_output=True, text=True, timeout=15
        )
        assert result.returncode == 0, result.stdout + result.stderr
