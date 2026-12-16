"""Deterministic context construction and budgeting for module agents."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable

from .models import DiagnosticPacket
from ..frontend.module import InstanceCall, ModuleDef
from ..frontend.patterns import pattern_as_dict


PROMPT_VERSION = "cppl-agent-v6-deepagents"
IR_VERSION = "json-ir-v3"

COMPACT_SYSTEM_PROMPT = r"""You compile one hardware module into a CPPL JSON-IR body.
Return only one JSON array. The first character must be [ and the last must be ].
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
Preserve every required instance exactly. Do not emit comments, markdown, prose,
or a module wrapper."""

TOOL_SYSTEM_SUFFIX = r"""

When JSON-IR tools are available, use them to build or repair the candidate, inspect
focused values, validate the result, and call submit_ir only after it is ready. Tool
errors are actionable validation feedback. The candidate persists across tool rounds
and repair sessions. Inspect producers and users with inspect_ir_value, edit operations
with edit_ir_op, and redirect references with redirect_ir_uses. Use patch_ir for edits
those tools cannot express. Bracket notation such as x[1] is never an SSA reference; create an extract
operation first. Never emit shell commands or attempt to access paths; only use the
named tools. You may still return one complete JSON array directly when tools are
unavailable."""

GENERATION_SYSTEM_PROMPT = COMPACT_SYSTEM_PROMPT + TOOL_SYSTEM_SUFFIX

@dataclass(frozen=True)
class AgentContext:
    system_prompt: str
    user_prompt: str
    input_tokens_estimate: int


def estimate_tokens(text: str) -> int:
    """Conservative tokenizer-free estimate suitable across providers."""
    if not text:
        return 0
    ascii_chars = sum(1 for char in text if ord(char) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return max(1, (ascii_chars + 1) // 4 + non_ascii_chars)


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


def build_instance_contract(inst: InstanceCall, placement: str) -> dict:
    return {
        "placement": placement,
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
) -> AgentContext:
    payload = build_base_payload(mod, preplaced_instances, deferred_instances, mod.docstring)
    if ppa_feedback is not None:
        payload.update(task="optimize_module_body", candidate=candidate, synthesis=ppa_feedback)
        payload["rules"].extend([
            "Edit the incumbent IR with the SSA tools, then call submit_ir.",
            "Preserve all behavior and instance targets, names, result IDs, and connections.",
            "Reduce cell count or combinational logic depth without increasing either metric.",
        ])
    elif candidate is not None:
        payload["task"] = "repair_module_body"
        payload["candidate"] = candidate
        payload["diagnostic"] = diagnostic.as_dict() if diagnostic else {}
        payload["rules"].append("Replace the candidate with a complete corrected body.")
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

    user_prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    estimate = estimate_tokens(GENERATION_SYSTEM_PROMPT) + estimate_tokens(user_prompt)

    return AgentContext(
        system_prompt=GENERATION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        input_tokens_estimate=estimate,
    )
