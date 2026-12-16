"""Deterministic context construction and budgeting for module agents."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, Literal

from .hierarchy import HierarchyPlan
from .models import DiagnosticPacket
from ..frontend.module import InstanceCall, ModuleDef
from ..frontend.patterns import pattern_as_dict


PROMPT_VERSION = "cppl-agent-v8-design-context"
IR_VERSION = "json-ir-v3"

# Ordered sources, before per-request budgeting. Only DSL metadata belongs here.
ContextEntry = tuple[Literal["parents", "siblings"], dict]
DesignContext = tuple[ContextEntry, ...]

COMPACT_SYSTEM_PROMPT = r"""You compile one hardware module into a CPPL JSON-IR body.
For a text response, return only one JSON array starting with [ and ending with ].
Inputs are existing SSA IDs. Every result ID is unique. SSA IDs must begin with a
letter or underscore and contain only letters, digits, underscores, or $. Use
descriptive IDs such as byte_select, write_enable, or next_pc. Numeric IDs such
as "1" or "300" are forbidden. End with exactly one output op. Its args keys
must exactly equal the names of ports whose direction is output; copy their
spelling and capitalization verbatim. Never rename or omit an output.

Operations:
constant{id,op,value,width}; unary not/neg/reverse/or_reduce/and_reduce/xor_reduce{id,op,args:[x]};
binary add/sub/mul/div/div_s/mod_u/mod_s/and/or/xor/shl/shr_u/shr_s/eq/ne/lt_s/lt_u/le_s/le_u/gt_s/gt_u/ge_s/ge_u{id,op,args:[a,b]};
concat{id,op,args:[msb,...,lsb]}; extract{id,op,args:[x],lowBit,width};
mux{id,op,args:[sel,true,false]}; sext/zext{id,op,args:[x],width};
reg{id,op,args:[data],clock,reset?,resetValue?,asyncReset?,enable?,width?};
mem{id:[read_ids],op,width,depth,clock,reset?,name?,initFile?,initFormat?,reads:[{addr,enable}],writes:[{addr,data,enable,mask?}]};
instance{id:[output_ids],op,module,name?,args:{child_input:value_id}};
output{op:"output",args:{output_port:value_id}}.

Register reset is synchronous by default. For asynchronous reset set asyncReset
to true on reg and supply reset and a constant resetValue. Reset is active high
and overrides enable. For active-low resets use a not op on the reset input.
Memory reset is synchronous.

For a masked memory write, mask has the memory element width: 1 bits update the
corresponding stored bits from data and 0 bits preserve old stored bits. Omit mask
for a full-width write. Binary operands must have equal widths; comparisons and
reductions return 1 bit; mux select is 1 bit; concat is MSB to LSB. Decimal JSON
numbers may be used in operand positions and will be converted to typed constants.
Use an extract op for bit selection. Bracket notation like x[1] is not an SSA ID.
Preserve every required instance exactly. Do not emit comments, markdown, prose,
or a module wrapper."""

TOOL_SYSTEM_SUFFIX = r"""

Use the available IR tools to edit the candidate. Changes persist across tool
rounds and repairs. Call submit_ir when ready. It validates the body and runs
patterns. Fix reported errors before submitting again. A successful submission
finishes the task. Use read_file only for virtual contracts, history, and tool
results provided by the compiler. Never run shell commands."""

GENERATION_SYSTEM_PROMPT = COMPACT_SYSTEM_PROMPT + TOOL_SYSTEM_SUFFIX


def direct_system_prompt(prompt: str) -> str:
    """Remove compiler tool instructions while preserving caller-defined prompts."""
    return COMPACT_SYSTEM_PROMPT if prompt == GENERATION_SYSTEM_PROMPT else prompt


@dataclass(frozen=True)
class AgentContext:
    system_prompt: str
    user_prompt: str
    input_tokens_estimate: int
    omitted_modules: tuple[str, ...] = ()


def _token_units(text: str) -> int:
    """Quarter-token units, additive across serialized JSON fragments."""
    if text.isascii():
        return len(text)
    return 4 * len(text) - 3 * len(text.encode("ascii", errors="ignore"))


def estimate_tokens(text: str) -> int:
    """Conservative tokenizer-free estimate suitable across providers."""
    if not text:
        return 0
    return max(1, (_token_units(text) + 1) // 4)


def build_port_contract(mod: ModuleDef) -> list[dict]:
    return [
        {
            "name": port.name,
            "direction": port.direction,
            "width": port.width,
            "type": port.kind,
        }
        for port in mod.ports
    ]


def build_instance_contract(inst: InstanceCall, placement: str | None = None) -> dict:
    return {
        **({"placement": placement} if placement else {}),
        "module": inst.target_name,
        "name": inst.name or None,
        "args": inst.input_map,
        "outputs": [
            {
                "id": output_id,
                "port": port.name,
                "width": port.width,
                "type": port.kind,
            }
            for port, output_id in zip(
                (p for p in inst.target_ports if p.direction == "output"),
                inst.output_ids,
            )
        ],
    }


def build_design_context(name: str, plan: HierarchyPlan) -> DesignContext:
    """Order related contracts without creating scheduling dependencies."""
    parents = sorted(plan.dependents[name])
    if not parents:
        return ()
    mentioned = set(re.findall(r"[\w$]+", plan.by_name[name].docstring))
    siblings: set[str] = set()
    referenced: set[str] = set()
    connected: set[str] = set()
    for parent in parents:
        instances = plan.by_name[parent].instances
        local = [inst for inst in instances if inst.target_name == name]
        inputs = {value for inst in local for value in inst.input_map.values()}
        outputs = {value for inst in local for value in inst.output_ids}
        for inst in instances:
            target = inst.target_name
            if target == name or target not in plan.by_name:
                continue
            siblings.add(target)
            if target in mentioned or inst.name in mentioned:
                referenced.add(target)
            if not inputs.isdisjoint(inst.output_ids) or not outputs.isdisjoint(inst.input_map.values()):
                connected.add(target)

    def sibling_contract(target: str) -> dict:
        mod = plan.by_name[target]
        return {"module": target, "ports": build_port_contract(mod), "requirements": mod.docstring}

    entries: list[ContextEntry] = []
    for target in sorted(referenced):
        entries.append(("siblings", sibling_contract(target)))
    for parent in parents:
        mod = plan.by_name[parent]
        entries.append(("parents", {
            "module": parent,
            "requirements": mod.docstring,
            "instances": [build_instance_contract(inst) for inst in mod.instances],
        }))
    for target in sorted(siblings - referenced, key=lambda s: (s not in connected, s)):
        entries.append(("siblings", sibling_contract(target)))
    return tuple(entries)


def _serialize(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _add_design_context(
    payload: dict, sources: DesignContext, available_tokens: int | None,
) -> tuple[str, ...]:
    """Pack whole contracts after reserving the entire local request."""
    selected: dict[str, list[dict]] = {"parents": [], "siblings": []}
    payload["design_context"] = selected
    payload["rules"].append(
        "Implement only the current module. Use design_context as reference for wiring, "
        "encodings and shared behavior. Follow referenced port encodings exactly. "
        "Never emit parent or sibling logic or use their signal IDs as local inputs."
    )
    units = _token_units(_serialize(payload))
    omitted = []
    for group, contract in sources:
        # Adding to a nonempty JSON array also inserts one comma.
        cost = _token_units(_serialize(contract)) + bool(selected[group])
        if available_tokens is not None and (units + cost + 1) // 4 > available_tokens:
            omitted.append(contract["module"])
            continue
        selected[group].append(contract)
        units += cost
    if not any(selected.values()):
        del payload["design_context"]
        payload["rules"].pop()
    return tuple(omitted)


def build_base_payload(
    mod: ModuleDef,
    preplaced_instances: Iterable[InstanceCall],
    deferred_instances: Iterable[InstanceCall],
    description: str,
) -> dict:
    return {
        "task": "generate_module_body",
        "module": mod.name,
        "ports": build_port_contract(mod),
        "requirements": description,
        "patterns": [pattern_as_dict(pattern) for pattern in mod.patterns],
        "instances": [
            *(
                build_instance_contract(inst, "already_preplaced")
                for inst in preplaced_instances
            ),
            *(
                build_instance_contract(inst, "must_emit")
                for inst in deferred_instances
            ),
        ],
        "rules": [
            "Do not emit already_preplaced instance operations.",
            "Emit every must_emit instance exactly once after its inputs exist.",
            "The final output args keys must exactly equal the names of ports whose "
            "direction is output, with identical spelling and capitalization.",
            "Do not rename, omit, or add output ports.",
            "Satisfy every executable input/output pattern.",
            "Each case starts from zero/reset simulation state.",
            "Each sequence starts from zero/reset state; its steps share state.",
            "Step inputs are partial updates and step outputs are partial checks.",
        ],
    }


def build_agent_context(
    mod: ModuleDef,
    preplaced_instances: list[InstanceCall],
    deferred_instances: list[InstanceCall],
    *,
    candidate: list | None = None,
    diagnostic: DiagnosticPacket | None = None,
    ppa_feedback: dict | None = None,
    use_tools: bool = True,
    design_context: DesignContext = (),
    input_budget_tokens: int | None = None,
) -> AgentContext:
    payload = build_base_payload(mod, preplaced_instances, deferred_instances, mod.docstring)
    if ppa_feedback is not None:
        payload.update(task="optimize_module_body", candidate=candidate, synthesis=ppa_feedback)
        payload["rules"].extend([
            "Preserve all behavior and instance targets, names, result IDs, and connections.",
            "Reduce cell count or combinational logic depth without increasing either metric.",
        ])
    elif candidate is not None:
        payload["task"] = "repair_module_body"
        payload["candidate"] = candidate
        payload["diagnostic"] = diagnostic.as_dict() if diagnostic else {}
        payload["rules"].append("Correct the candidate to resolve the diagnostic.")
        payload["rules"].append(
            "Before returning, compare the final output args keys against the output "
            "names already listed in ports and correct any mismatch."
        )
        if diagnostic is not None and diagnostic.fingerprint:
            payload["rules"].append(
                "Do not reproduce the failing operation shape identified by diagnostic fingerprint "
                + diagnostic.fingerprint
                + "."
            )

    system_prompt = GENERATION_SYSTEM_PROMPT if use_tools else COMPACT_SYSTEM_PROMPT
    system_tokens = estimate_tokens(system_prompt)
    omitted = ()
    if design_context:
        available = None if input_budget_tokens is None else input_budget_tokens - system_tokens
        omitted = _add_design_context(payload, design_context, available)
    user_prompt = _serialize(payload)

    return AgentContext(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        input_tokens_estimate=system_tokens + estimate_tokens(user_prompt),
        omitted_modules=omitted,
    )
