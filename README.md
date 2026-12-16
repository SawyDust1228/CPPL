# CircuitPPL

A Python DSL for hardware description with LLM-powered compilation. Define hardware modules as Python functions, let an LLM generate the logic, and compile to MLIR or Verilog.

## Architecture

```
Python DSL (@module)  →  LLM Compilation  →  JSON-IR  →  MLIR / Verilog
```

- **Frontend**: `@module` decorator extracts ports and logic descriptions from Python functions
- **Compiler**: LLM generates JSON-IR body from natural-language descriptions (with validation feedback loop)
- **IR**: SSA-based intermediate representation with parsing, validation, and bit-width inference
- **Interpreter**: pure-Python, two-state functional and cycle simulation of JSON-IR
- **Codegen**: MLIR/CIRCT emission via pycde, with Verilog export

## Quick Start

### Define Modules

```python
from cppl import module, In, Out, Clock, Design

@module
def Adder8(a: In[8], b: In[8]) -> Out[8]:
    """out equals a plus b (8-bit addition)."""
    pass

@module
def ALU(op_code: In[2], op_a: In[8], op_b: In[8]) -> {"res": Out[8], "zero": Out[1]}:
    adder8_out = Adder8(op_a, op_b)
    return f"""
    Based on op_code:
    - 00: res = {adder8_out} (from Adder8 instance)
    - 01: res = op_a - op_b
    - 10: res = op_a & op_b
    - 11: res = op_a | op_b
    zero is 1 when res equals 0, otherwise 0.
    """

design = Design()
design.add(ALU)  # automatically discovers and adds Adder8
print(design.to_verilog())
```

Key points:
- `In[N]` / `Out[N]` specify N-bit input/output ports
- `Clock` specifies a dedicated clock input port, for example `clk: Clock`
- For an asynchronous register, describe the reset polarity and value in the module docstring, e.g. "On a falling edge of rst_n immediately clear q to zero. Otherwise capture d on rising clk when en is high."
- Single output uses `-> Out[N]` (named `"out"`), multiple outputs use `-> {"name": Out[N], ...}`
- Docstrings describe the logic in natural language for the LLM
- Modules can instantiate other modules by calling them; use f-string returns to reference instance outputs
- `Design.add()` recursively discovers and adds all sub-modules — only the top-level module needs to be added

### Executable I/O Patterns

Use `@module(patterns=[...])` to provide examples that are executed against each
generated IR candidate. Patterns are included in the generation prompt and are
also independently checked by the IR interpreter. A mismatch is returned to the
repair agent with the failing inputs, expected outputs, and actual outputs.

```python
from cppl import Case, Clock, In, Out, Sequence, Step, module

@module(patterns=[
    Case(inputs={"a": 1, "b": 2}, outputs={"out": 3}),
])
def Adder(a: In[8], b: In[8]) -> Out[8]:
    """out equals a plus b."""
    pass

@module(patterns=[
    Sequence(steps=[
        Step(inputs={"clk": 0, "d": 7}),
        Step(inputs={"clk": 1}, outputs={"out": 7}),
    ]),
])
def Register(clk: Clock, d: In[8]) -> Out[8]:
    """Capture d on the rising edge of clk."""
    pass
```

Each `Case` or `Sequence` starts from reset interpreter state. Steps within one
sequence share state, omitted inputs retain their previous values, and only the
listed outputs are checked. Passing patterns demonstrate agreement with those
examples; they are executable tests rather than a formal proof for every input.

### Agent Runtime

CPPL uses Deep Agents for model calls, context management and IR tool execution.
Within a compilation, modules and repairs reuse a compiled agent graph for
each tool set and system prompt. LangChain passes each invocation its own IR
session, budgets and counters through runtime context. Conversations, virtual
files and large tool results stay local to that invocation. Independent modules
can run concurrently. Edits within one module run in order.

CPPL reuses the latest static checks for an unchanged candidate within a module.
It validates the complete design separately, including all executable patterns.
Validated artifacts live in `.cppl/cache`. SQLite checkpoints identify which
revalidated cache hits belong to a resumed run.

Optional runtime controls and reports are
available through `AgentConfig`:

```python
from cppl import AgentConfig, Design

design = Design(agent_config=AgentConfig(
    max_parallelism=4,
    context_window_tokens=32768,
    cache_enabled=True,
    tool_mode="auto",       # auto | off | required
    max_tool_rounds=12,
))
design.add(ALU)

report = design.compile_with_report(max_retries=3)
print(report.llm_calls, report.cache_hits)
for name, module_report in report.module_reports.items():
    print(
        name,
        module_report.status,
        module_report.attempts,             # generation/repair sessions
        module_report.model_turns,           # actual provider requests
        module_report.tool_calls,            # isolated IR tool calls
        module_report.simulation_attempts,  # candidates checked by patterns
        module_report.static_repairs,       # JSON/schema/SSA/width repairs
    )
```

`max_retries` limits only executable simulation/pattern attempts. JSON syntax,
schema, SSA, port, instance, and width errors are sent back to the Repair Agent
without consuming this counter; those repairs continue until valid or until the
module time/token budget is exhausted. `CompileOptions.max_simulation_attempts`
provides the equivalent per-run override.

Python configuration overrides `CPPL_AGENT_*` environment variables. Reports
contain timing, token estimates, cache and diagnostic metadata, but never store
API keys or complete prompts/responses.

Tool-capable models can incrementally construct and repair JSON-IR through an
isolated module-local session. The always-available tools cover replacement,
JSON Patch edits, JSON Pointer queries, validation, pattern simulation, and
submission. CPPL looks up optional `jq` and `rg` executables once per compilation
when tools are enabled. It runs them directly with a timeout. Diffing uses Python.
Tools operate only on temporary candidate snapshots and cannot modify project
files. In the default `auto` mode, models or custom backends without native tool
calling use direct JSON generation. After a model rejects tool calling, later
requests in the same compilation skip tool binding. An empty reply triggers a
fallback only for that request.

The corresponding environment controls are `CPPL_AGENT_TOOL_MODE`,
`CPPL_AGENT_MAX_TOOL_ROUNDS`, `CPPL_AGENT_TOOL_TIMEOUT`, and
`CPPL_AGENT_MAX_TOOL_OUTPUT_CHARS`.

Compilation logs are enabled by default and written to `stderr`, so JSON, MLIR,
and Verilog output on `stdout` remains clean:

```text
[CPPL    0.02s] START    — compiling 2 module(s)
[CPPL    0.05s] GENERATE Adder8 — generation call 1; next simulation attempt 1/3
[CPPL    1.24s] SUCCESS  Adder8 — validated in 1.19s
[CPPL    2.12s] DONE     — 2 module(s), 2 LLM call(s), 0 cache hit(s) in 2.10s
```

Use `AgentConfig(log_enabled=False)` or `CPPL_AGENT_LOG_ENABLED=false` for
silent compilation. Custom applications can receive the same structured event
stream through an observer:

```python
from cppl import CompileEvent, Design

class MyObserver:
    def on_event(self, event: CompileEvent) -> None:
        save_event(event)

design = Design(observer=MyObserver())
```

### Run the Demo

Install from a Linux checkout with Python 3.11 or later. A source install uses
GNU Make and compiles the pinned Yosys 0.44 and ABC submodules alongside CPPL.
Install the [Yosys build prerequisites](https://yosyshq.readthedocs.io/projects/yosys/en/0.44/getting_started/installation.html#build-prerequisites)
first.

```console
python -m pip install .
./cppl/yosys/bin/yosys -V
```

The source install creates `cppl/yosys/` if the Yosys executable, ABC executable,
or runtime data is missing. Subsequent installs reuse the complete build.
Linux wheels also include this directory. Use `CPPL_YOSYS_JOBS` to set the
number of parallel compilation jobs.

```console
circuitppl examples/json/adder.json --mlir
circuitppl examples/json/hierarchy.json --verilog --top Top -o top.v
circuitppl examples/json/adder.json --validate-only --dump-widths
circuitppl examples/python/cppl_demo.py --verilog
```

Use `-` to read JSON IR from stdin. A Python input runs as a module and must
expose a CPPL `Design` named `design`. Use `--design NAME` for a different
variable and only run Python files you trust. Python DSL compilation uses the
configured model. JSON IR validation and code generation work offline.

### Optimize after simulation

On Linux, enable synthesis-driven optimization for a Python DSL design.

```console
circuitppl examples/python/cppl_demo.py --verilog --optimize-ppa --ppa-iterations 3
```

The agent edits module IR through the same tools used for simulation repairs.
After a candidate passes validation and the existing simulation patterns, Yosys
measures the generated hardware. CPPL retains a candidate only when it improves
one module metric without increasing either metric for the module or its affected
design tops. Cell count and combinational depth are proxies for area and timing.
Power is unmeasured. Modules without patterns can still be optimized and report
zero checked patterns.

The CLI prints measurements and candidate outcomes to stderr. In Python, request
the same flow with `CompileOptions(ppa=PPAOptions(max_iterations=3))` and read
`report.ppa` from `design.compile_with_report(options=options)`.

## JSON-IR Format

The intermediate representation is a JSON array of modules. Each module has `name`, `ports`, and a `body` of SSA operations:

```json
[{
  "name": "Adder8",
  "ports": {
    "a": {"dir": "input", "width": 8},
    "b": {"dir": "input", "width": 8},
    "sum": {"dir": "output", "width": 8}
  },
  "body": [
    {"id": "result", "op": "add", "args": ["a", "b"]},
    {"op": "output", "args": {"sum": "result"}}
  ]
}]
```

Supported operations: `constant`, `add`, `sub`, `mul`, `div`, `div_s`, `mod_u`, `mod_s`, `and`, `or`, `xor`, `not`, `neg`, `reverse`, `shl`, `shr_u`, `shr_s`, `eq`, `ne`, `lt_s`, `lt_u`, `ge_s`, `ge_u`, `gt_s`, `gt_u`, `le_s`, `le_u`, `or_reduce`, `and_reduce`, `xor_reduce`, `concat`, `extract`, `mux`, `sext`, `zext`, `reg`, `mem`, `instance`, `output`.

### Register reset (`reg`)

The optional boolean `asyncReset` defaults to `false`. A register with a
`reset` needs a constant `resetValue`. Reset takes priority over `enable`.
The following body fragment uses the same active-low input for two registers.

```json
[
  {"id": "rst", "op": "not", "args": ["rst_n"]},
  {"id": "sync_q", "op": "reg", "args": ["d"], "clock": "clk",
   "reset": "rst", "resetValue": 0, "enable": "en"},
  {"id": "async_q", "op": "reg", "args": ["d"], "clock": "clk",
   "reset": "rst", "resetValue": 0, "asyncReset": true, "enable": "en"}
]
```

When `rst_n` falls between clock edges, `async_q` clears immediately and
`sync_q` waits for a rising edge. Releasing reset alone leaves both values
unchanged. Both capture `d` on the next enabled rising edge. Use the reset
signal directly for active-high inputs. Only registers support `asyncReset`.

## IR Simulation

The pure-Python interpreter supports the complete JSON-IR, including registers,
memories, multiple clock domains, and hierarchical instances. Inputs retain
their previous values when omitted. Registers and uninitialized memories start
at zero, then any asserted asynchronous resets take effect. Register data,
synchronous resets and memory writes update on rising clock edges.

```python
from cppl import Interpreter

sim = Interpreter.from_json(
    open("examples/json/register.json").read(), top="BasicReg"
)

print(sim.evaluate({"clk": 0, "d": 42}))  # {"q": 0}
print(sim.evaluate({"clk": 1}))           # {"q": 42}
print(sim.peek("q_reg"))                   # inspect an internal SSA value
```

For DSL designs, use `design.interpreter(top="ModuleName")` after adding the
modules. `peek_memory("instance.path.memory_name")` returns an immutable memory
snapshot, and `reset_state()` restores initial register and memory contents.

### Memory (`mem`)

The `mem` op creates register-array memories with configurable read/write ports:

```json
{
  "id": ["rdata"],
  "op": "mem",
  "width": 32,
  "depth": 1024,
  "clock": "clk",
  "reset": "rst",
  "reads": [{"addr": "raddr", "enable": "ren"}],
  "writes": [
    {"addr": "waddr", "data": "wdata", "enable": "wen", "mask": "wmask"}
  ]
}
```

- `id` has one entry per read port; each output is `width` bits wide
- `reads`: combinational read ports (latency 0); `writes`: synchronous write ports (latency 1)
- `mask` is optional and `width` bits wide; `1` updates the corresponding stored
  bit from `data`, while `0` preserves the old stored bit
- Generates CIRCT `seq.hlmem` ops, lowered to `sv.reg` arrays in Verilog

## Model configuration

Set the model in the process environment or in the working directory's `.env`.
For OpenAI, Azure OpenAI, Anthropic and Google Gemini, CPPL reads project credentials
from that project file and passes them to the model. Process environment variables
take precedence. Configure credentials for additional provider integrations in the
process environment.

```dotenv
CPPL_AGENT_MODEL=openai:gpt-4.1
OPENAI_API_KEY=your_api_key
```

For Anthropic, set an `anthropic:model-id` value and `ANTHROPIC_API_KEY`.
For a compatible OpenAI endpoint, also set `OPENAI_BASE_URL`.
See [Model providers](https://docs.langchain.com/oss/python/deepagents/models)
for supported model identifiers. Optional compiler settings use the
`CPPL_AGENT_` prefix. See `.env.example` for examples.

The compiler uses [Deep Agents](https://github.com/langchain-ai/deepagents) for
agent execution and [PyCDE 0.13.1](https://pypi.org/project/pycde/0.13.1/) for MLIR and Verilog
generation.

## Citation

If you use CPPL in your research, please cite:

```bibtex
@misc{yin2026cpplcircuitpromptprogramming,
      title={CPPL: A Circuit Prompt Programming Language}, 
      author={Shuo Yin and Yihe Wang and Lancheng Zou and Xufeng Yao and Tinghuan Chen and Chen Bai and Zhengrong Wang and Tsung-Yi Ho and Bei Yu},
      year={2026},
      eprint={2605.17892},
      archivePrefix={arXiv},
      primaryClass={cs.AR},
      url={https://arxiv.org/abs/2605.17892}, 
}
```

## Project Structure

```
cppl/
├── frontend/          # DSL types, @module decorator, compiler entry points
├── agents/            # Deep Agents compilation
├── tools/             # Shared SSA edits and IR tool sessions
├── ir/                # JSON-IR models and parser
├── verification/      # IR validation, simulation, and Yosys optimization
├── codegen/           # MLIR/Verilog generation via CIRCT
examples/
├── json/              # JSON-IR examples
└── python/            # Python DSL examples
pyproject.toml         # Package configuration
```
