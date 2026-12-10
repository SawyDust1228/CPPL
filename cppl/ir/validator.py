"""Compatibility exports for semantic IR validation."""

from ..verification.validator import (
    build_combinational_graph,
    check_arguments_defined,
    check_combinational_cycles,
    check_instances,
    check_module_names,
    check_output_coverage,
    check_ports,
    check_ssa_and_terminator,
    define_ids,
    module_output_input_dependencies,
    validate_design,
)
