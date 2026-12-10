"""Command line compiler for JSON IR and trusted Python DSL files."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from pathlib import Path
import runpy
import sys

from .design import Design
from .ir.infer import infer_widths
from .ir.parser import parse_design
from .ir.validator import validate_design


def load_python_ir(path: Path, name: str) -> list[dict]:
    original_path = sys.path[:]
    with redirect_stdout(sys.stderr):
        try:
            sys.path.insert(0, str(path.resolve().parent))
            namespace = runpy.run_path(str(path.resolve()))
            design = namespace.get(name)
            if not isinstance(design, Design):
                raise ValueError(f"{path} must define a CPPL Design named {name!r}.")
            report = design.compile_with_report()
        finally:
            sys.path[:] = original_path
    if not report.success:
        details = [report.design_error or "Compilation failed"]
        details.extend(
            f"{name}: {item.error}" for name, item in report.module_reports.items() if item.error
        )
        raise ValueError("\n".join(details))
    return report.modules


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="circuitppl",
        description="Compile JSON IR or a trusted Python DSL file to MLIR or Verilog.",
    )
    parser.add_argument("input", help="JSON or Python file, or - for JSON on stdin")
    parser.add_argument("--design", help="Design variable in a Python file (default: design)")
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--mlir", action="store_true", help="Emit MLIR (default)")
    formats.add_argument("--verilog", action="store_true", help="Emit Verilog")
    parser.add_argument("--validate-only", action="store_true", help="Validate without code generation")
    parser.add_argument("--dump-widths", action="store_true", help="Report inferred widths on stderr")
    parser.add_argument("--top", help="Select a top module and its dependencies")
    parser.add_argument("-o", "--output", type=Path, help="Write compiled output to this file")
    args = parser.parse_args(argv)
    source = Path(args.input)
    is_python = source.suffix.lower() == ".py"
    if args.design is not None and not is_python:
        parser.error("--design requires a Python file")
    if args.validate_only and (args.output or args.mlir or args.verilog):
        parser.error("--validate-only cannot be combined with output options")

    try:
        if is_python:
            raw = load_python_ir(source, args.design or "design")
        else:
            raw = sys.stdin.read() if args.input == "-" else source.read_text(encoding="utf-8-sig")
        modules = parse_design(raw)
        validate_design(modules)
        widths = infer_widths(modules)
        if args.top and all(module.name != args.top for module in modules):
            raise ValueError(f"Unknown top module {args.top!r}.")
        if args.dump_widths:
            for module_name, values in widths.items():
                for name, info in values.items():
                    print(f"{module_name}.{name}: i{info.width}", file=sys.stderr)
        if args.validate_only:
            print("Validation passed", file=sys.stderr)
            return 0

        from .codegen.circt import generate_mlir, generate_verilog

        generate = generate_verilog if args.verilog else generate_mlir
        output = generate(modules, widths, top=args.top)
        if args.output is None:
            print(output, end="" if output.endswith("\n") else "\n")
        else:
            args.output.write_text(output, encoding="utf-8")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
