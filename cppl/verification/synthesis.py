"""Generic synthesis measurements using the packaged Yosys and ABC."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from .infer import ValueInfo
from ..agents.models import PPAMetrics
from ..ir.errors import CodegenError
from ..ir.models import InstanceOp, MemOp, Module, Operation


class SynthesisError(CodegenError):
    """The Yosys synthesis flow did not produce valid metrics."""


YOSYS_BIN = Path(__file__).resolve().parents[1] / "yosys" / "bin"
SYNTHESIS_TIMEOUT_SECONDS = 60
SYNTHESIS_SCRIPT = """\
read_verilog -sv design.sv
hierarchy -check -top cppl_ppa_top
flatten -noscopeinfo
synth -top cppl_ppa_top
check -assert
select -module cppl_ppa_top
tee -o stats.json stat -json
tee -o depth.txt ltp -noff
"""


def prepare_operation(operation: Operation, names: dict[str, str]) -> Operation:
    if isinstance(operation, InstanceOp):
        return replace(operation, module=names[operation.module])
    if isinstance(operation, MemOp) and operation.initFile:
        return replace(operation, initFile=str(Path(operation.initFile).resolve()))
    return operation


def synthesize(modules: list[Module], widths: dict[str, dict[str, ValueInfo]], top: str) -> PPAMetrics:
    """Measure a flattened design rooted at ``top`` in an isolated directory."""
    from ..codegen.circt import generate_verilog, resolve_top_modules

    try:
        if sys.platform != "linux":
            raise SynthesisError("the bundled Yosys flow requires Linux")
        for executable in ("yosys", "yosys-abc"):
            if not (YOSYS_BIN / executable).is_file():
                raise SynthesisError(f"missing bundled {executable}; install CPPL from source on Linux")

        closure = resolve_top_modules(modules, top)
        # Use fixed legal Verilog names regardless of CIRCT's symbol legalization.
        names = {module.name: f"cppl_ppa_module_{index}" for index, module in enumerate(closure)}
        names[top] = "cppl_ppa_top"
        renamed = [
            replace(module, name=names[module.name], body=[
                prepare_operation(operation, names) for operation in module.body
            ])
            for module in closure
        ]
        renamed_widths = {name: widths[original] for original, name in names.items()}
        try:
            verilog = generate_verilog(renamed, renamed_widths)
        except Exception as exc:
            raise SynthesisError(f"cannot generate Verilog for synthesis: {exc}") from exc
        with TemporaryDirectory(prefix="cppl-ppa-") as directory:
            work = Path(directory)
            (work / "design.sv").write_text(verilog, encoding="utf-8")
            (work / "synth.ys").write_text(SYNTHESIS_SCRIPT, encoding="utf-8")
            run_yosys(work)
            return read_metrics(work)
    except (CodegenError, OSError, KeyError, TypeError, ValueError) as exc:
        raise SynthesisError(f"Yosys synthesis for '{top}': {exc}") from exc


def run_yosys(work: Path) -> None:
    with (work / "yosys.log").open("w+b") as log:
        with subprocess.Popen(
            [str(YOSYS_BIN / "yosys"), "-Q", "-T", "-s", "synth.ys"],
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process:
            try:
                process.wait(timeout=SYNTHESIS_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as exc:
                # ABC runs in the same process group as Yosys.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise SynthesisError(f"timed out after {SYNTHESIS_TIMEOUT_SECONDS} seconds") from exc
            if process.returncode:
                size = log.seek(0, os.SEEK_END)
                log.seek(max(0, size - 4096))
                output = log.read().decode("utf-8", errors="replace").strip()
                diagnostics = [line for line in output.splitlines() if line.startswith(("Warning:", "ERROR:"))]
                raise SynthesisError("\n".join(diagnostics[-8:]) or output or f"exit status {process.returncode}")


def read_metrics(work: Path) -> PPAMetrics:
    stats = json.loads((work / "stats.json").read_text(encoding="utf-8"))
    cells = stats["modules"]["\\cppl_ppa_top"]["num_cells"]
    depth_output = (work / "depth.txt").read_text(encoding="utf-8")
    depth = re.search(r"Longest topological path in cppl_ppa_top \(length=(-?\d+)\):", depth_output)
    if type(cells) is not int or cells < 0 or depth is None or int(depth[1]) < -1:
        raise SynthesisError("invalid cell count or logic depth in Yosys report")
    return PPAMetrics(cell_count=cells, logic_depth=max(0, int(depth[1])))
