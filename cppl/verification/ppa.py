"""Optimize validated CPPL IR using Yosys measurements as agent feedback."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
import time

from .infer import ValueInfo, infer_widths
from .patterns import run_patterns
from .synthesis import SynthesisError, synthesize
from .validator import validate_design
from ..agents.context import build_design_context
from ..agents.hierarchy import HierarchyPlan, collect_dependency_closure
from ..agents.models import (
    GenerationBudgetError,
    ModuleCompileReport,
    ModulePPAReport,
    PPAAttempt,
    PPAMetrics,
    PPAOptions,
    PPAReport,
)
from ..agents.worker import ModuleAgentState, ModuleCompiler, extract_json_array
from ..ir.errors import CircuitPPLError
from ..ir.models import Module
from ..ir.parser import parse_design


def instance_contract(body: list[dict]) -> Counter[str]:
    return Counter(
        json.dumps(
            [op["module"], op.get("name") or "", op["id"], op["args"]], sort_keys=True
        )
        for op in body if op["op"] == "instance"
    )


def measure_baseline(
    modules: list[Module], widths: dict[str, dict[str, ValueInfo]], name: str,
) -> PPAMetrics:
    try:
        return synthesize(modules, widths, name)
    except SynthesisError as exc:
        raise SynthesisError(f"PPA baseline failed: {exc}") from exc


def optimize_design(
    ordered: list[dict],
    parsed: list[Module],
    widths: dict[str, dict[str, ValueInfo]],
    hierarchy: HierarchyPlan,
    compiler: ModuleCompiler,
    module_reports: dict[str, ModuleCompileReport],
    options: PPAOptions,
    report: PPAReport,
) -> list[dict]:
    modules = {module["name"]: module for module in ordered}
    sorted_names = sorted(modules, key=hierarchy.depths.__getitem__)
    roots = [name for name in modules if not hierarchy.dependents[name]]
    closures = {name: collect_dependency_closure(name, hierarchy) for name in modules}
    for root in roots:
        report.top_baselines[root] = measure_baseline(parsed, widths, root)
        report.top_final[root] = report.top_baselines[root]

    for name in sorted_names:
        affected = [parent for parent in modules if parent == name or name in closures[parent]]
        affected_roots = [root for root in roots if root in affected]
        baseline = report.top_final.get(name)
        if baseline is None:
            baseline = measure_baseline(parsed, widths, name)
        base_report = module_reports[name]
        result = report.modules[name] = ModulePPAReport(baseline, baseline, base_report.patterns_checked)
        state: ModuleAgentState = {
            "mod": hierarchy.by_name[name],
            "design_context": build_design_context(name, hierarchy),
            "dependency_modules": [module for key, module in modules.items() if key in closures[name]],
        }
        state.update(compiler.initialize(state))
        state["started"] -= base_report.duration_seconds
        generation = state["report"]
        generation.input_tokens_estimate = base_report.input_tokens_estimate
        generation.output_tokens_estimate = base_report.output_tokens_estimate
        contract = instance_contract(modules[name]["body"])

        for _ in range(options.max_iterations):
            try:
                compiler.check_budget(state)
            except GenerationBudgetError:
                break
            state["candidate"] = modules[name]["body"][len(state["preplaced"]):]
            state["ppa_feedback"] = {
                "incumbent": asdict(result.final),
                "affected_tops": {root: asdict(report.top_final[root]) for root in affected_roots},
                "previous_attempt": asdict(result.attempts[-1]) if result.attempts else None,
            }
            state.update(compiler.build_context(state))
            generated = compiler.generate(state)
            result.model_turns = generation.model_turns
            if generated["route"] != "validate":
                result.attempts.append(PPAAttempt(False, generation.error or "IR generation failed"))
                if generation.error_category == GenerationBudgetError.__name__:
                    break
                continue

            metrics = None
            try:
                body = extract_json_array(generated["response_text"])
                candidate = compiler.materialize(state, body).module_dict
                if instance_contract(candidate["body"]) != contract:
                    raise ValueError("candidate changes the instance contract")
                if candidate == modules[name]:
                    raise ValueError("candidate leaves IR unchanged")
                proposed = {**modules, name: candidate}
                candidate_parsed = parse_design(list(proposed.values()))
                validate_design(candidate_parsed)
                candidate_widths = infer_widths(candidate_parsed)
                for parent in affected:
                    run_patterns(
                        candidate_parsed, parent, hierarchy.by_name[parent].patterns,
                        widths=candidate_widths,
                    )
                metrics = synthesize(candidate_parsed, candidate_widths, name)
                if not metrics.no_worse_than(result.final) or metrics == result.final:
                    raise ValueError("candidate must improve at least one module metric without regression")
                top_metrics = {}
                for root in affected_roots:
                    measured = metrics if root == name else synthesize(candidate_parsed, candidate_widths, root)
                    if not measured.no_worse_than(report.top_final[root]):
                        raise ValueError(f"candidate regresses top '{root}': {measured}")
                    top_metrics[root] = measured
            except (CircuitPPLError, ValueError) as exc:
                result.attempts.append(PPAAttempt(False, str(exc)[:1000], metrics))
                continue

            modules = proposed
            parsed, widths = candidate_parsed, candidate_widths
            result.final = metrics
            report.top_final.update(top_metrics)
            result.attempts.append(PPAAttempt(True, "improved synthesis metrics", metrics))

        # The optimization worker has a separate, short-lived generation report.
        base_report.compression_events = list(dict.fromkeys(
            base_report.compression_events + generation.compression_events
        ))

    return list(modules.values())
