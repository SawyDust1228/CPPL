# CircuitPPL

CircuitPPL (CPPL) is a Python DSL for describing hardware. Define ports with
type annotations and describe the logic in a docstring. An LLM generates
JSON-IR, which CPPL validates and simulates before emitting MLIR or Verilog.

```text
Python DSL (@module) → LLM → JSON-IR → Validation and simulation → MLIR / Verilog
```

## Installation

Building from source requires Linux, Python 3.11+, GNU Make, and the
[Yosys build prerequisites](https://yosyshq.readthedocs.io/projects/yosys/en/0.44/getting_started/installation.html#build-prerequisites).
Run these commands from the repository root to install CPPL with Yosys and ABC.

```sh
git submodule update --init --recursive
python -m pip install .
```

## Configuration

Compiling Python designs requires a model. Set the model and credentials in
your environment or in a `.env` file in the working directory. Environment
variables take precedence.

```dotenv
CPPL_AGENT_MODEL=openai:gpt-4.1
OPENAI_API_KEY=your_api_key
```

See [`.env.example`](.env.example) for runtime settings and
[Deep Agents model providers](https://docs.langchain.com/oss/python/deepagents/models)
for model identifiers. You can validate and compile existing JSON-IR offline.

## Quick Start

Save this example as `adder.py`. A single `Out[8]` return value defines an
8-bit port named `out`. The two cases check addition and wraparound.

```python
from cppl import Case, Design, In, Out, module


@module(patterns=[
    Case(inputs={"a": 1, "b": 2}, outputs={"out": 3}),
    Case(inputs={"a": 255, "b": 1}, outputs={"out": 0}),
])
def Adder8(a: In[8], b: In[8]) -> Out[8]:
    """Return the low 8 bits of a + b."""
    pass


design = Design()
design.add(Adder8)

if __name__ == "__main__":
    print(design.to_verilog())
```

Run `python adder.py` to print Verilog. CPPL checks the generated logic against
both cases and sends any mismatches back to the model for repair.

## CLI

Run the bundled JSON-IR examples without model credentials.

```sh
circuitppl examples/json/adder.json --validate-only --dump-widths
circuitppl examples/json/adder.json --mlir
circuitppl examples/json/hierarchy.json --verilog --top Top -o top.v
```

The CLI executes Python input files, so use only trusted code. It looks for a
`Design` named `design` by default. Use `--design NAME` to select another variable.

```sh
circuitppl examples/python/cppl_demo.py --verilog
circuitppl examples/python/cppl_demo.py --verilog --optimize-ppa --ppa-iterations 3
```

On Linux, `--optimize-ppa` uses Yosys to compare cell count and combinational
depth after simulation. These metrics estimate area and timing. Power is unmeasured.

## Features

- **Hierarchy** — Call a module inside another module. `Design.add()` discovers dependencies.
  During compilation, a module sees its parents' wiring and its siblings' ports
  and requirements. For example, the CPU decoder can use the load encodings
  defined in `mem`. Local requirements and tests take priority. If the input
  budget is tight, CPPL omits whole related descriptions and records their
  module names in the compile report's `compression_events`.
- **Simulation** — Use `Case` for individual inputs and `Sequence` with `Step` for clocked behavior.
- **Repair** — The compiler feeds validation errors and failed patterns back to the model.
- **Parallel compilation** — Independent modules compile concurrently. CPPL caches validated IR in `.cppl/cache`.

## Examples

- [Python DSL](examples/python/) — [Adder and ALU](examples/python/cppl_demo.py) and [CPU](examples/python/cpu.py)
- [JSON-IR](examples/json/) — [Adder](examples/json/adder.json), [register](examples/json/register.json), and [module hierarchy](examples/json/hierarchy.json)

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
