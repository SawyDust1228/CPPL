import json
import threading
import time
from dataclasses import replace

from cppl import AgentConfig, Case, In, Out, module
from cppl.agents.backend import BackendResponse
from cppl.agents.cache import ModuleCache
from cppl.agents.context import build_agent_context, build_design_context
from cppl.agents.hierarchy import build_hierarchy_plan
from cppl.agents.models import DiagnosticPacket
from cppl.agents.runtime import CompilationCoordinator


def config(tmp_path, *, parallelism=4, fail_fast=True):
    return AgentConfig(
        log_enabled=False,
        cache_enabled=False,
        checkpoint_enabled=False,
        cache_dir=tmp_path / "cache",
        checkpoint_path=tmp_path / "checkpoints.sqlite3",
        max_parallelism=parallelism,
        fail_fast=fail_fast,
        context_window_tokens=8192,
        output_tokens=2048,
        safety_margin_tokens=512,
    )


def test_large_multi_output_module_remains_one_atomic_task(tmp_path):
    @module
    def Decoder(inst: In[32]) -> {
        "a": Out[1],
        "b": Out[1],
        "c": Out[1],
        "d": Out[1],
    }:
        """Decode a deliberately detailed instruction control table.

        This long description previously caused output-cone planning. The user-defined
        module is now the only compilation boundary regardless of its complexity or
        output count. Reserved encodings drive zero on every output.
        """
        pass

    class Backend:
        calls = 0

        def __init__(self, resolved):
            pass

        def generate(self, system_prompt, user_prompt, *, output_tokens=None):
            self.__class__.calls += 1
            return BackendResponse(
                json.dumps(
                    [
                        {"id": "zero", "op": "constant", "value": 0, "width": 1},
                        {
                            "op": "output",
                            "args": {"a": "zero", "b": "zero", "c": "zero", "d": "zero"},
                        },
                    ]
                ),
                0,
            )

    report = CompilationCoordinator(
        config(tmp_path),
        backend_factory=Backend,
        model_identity={"model": "fake"},
    ).compile([Decoder])

    assert report.success
    assert Backend.calls == 1
    assert set(report.module_reports) == {"Decoder"}
    assert report.module_reports["Decoder"].plan_strategy == "hierarchy_node"
    assert report.module_reports["Decoder"].planned_blocks == []


def test_hierarchy_plan_uses_user_modules_as_dag_nodes():
    @module
    def Leaf(a: In[8]) -> Out[8]:
        """out equals a."""
        pass

    @module
    def Left(a: In[8]) -> Out[8]:
        leaf = Leaf(a)
        return f"out equals {leaf}."

    @module
    def Right(a: In[8]) -> Out[8]:
        leaf = Leaf(a)
        return f"out equals {leaf}."

    @module
    def Top(a: In[8]) -> Out[8]:
        left = Left(a)
        Right(a)
        return f"out equals {left}."

    plan = build_hierarchy_plan([Leaf, Left, Right, Top])
    assert plan.dependencies["Leaf"] == frozenset()
    assert plan.dependencies["Left"] == frozenset({"Leaf"})
    assert plan.dependencies["Right"] == frozenset({"Leaf"})
    assert plan.dependencies["Top"] == frozenset({"Left", "Right"})
    assert plan.depths == {"Leaf": 0, "Left": 1, "Right": 1, "Top": 2}
    sources = build_design_context("Leaf", plan)
    assert [item["module"] for _, item in sources] == ["Left", "Right"]
    assert not build_design_context("Top", plan)


def test_design_context_priority_deduplication_and_budget():
    @module
    def Producer(x: In[8]) -> Out[8]:
        """Use the encoding in Table. Ignore AuxiliaryWords."""

    @module
    def Table(x: In[8]) -> Out[8]:
        """Encoding table 01 \u2192 read, 10 \u2192 write."""

    @module
    def Receiver(x: In[8]) -> Out[8]:
        """Read the producer output."""

    @module
    def Auxiliary(x: In[8]) -> Out[8]:
        """Shares an input but has no direct data connection."""

    @module
    def Left(x: In[8]) -> Out[8]:
        a = Producer(x)
        Table(x)
        Table(x)
        Auxiliary(x)
        return f"out equals {Receiver(a)}."

    @module
    def Right(x: In[8]) -> Out[8]:
        Table(x)
        return f"out equals {Producer(x)}."

    modules = [Left, Right, Producer, Table, Receiver, Auxiliary]
    sources = build_design_context("Producer", build_hierarchy_plan(modules))
    assert sources == build_design_context("Producer", build_hierarchy_plan(modules[::-1]))
    assert [item["module"] for _, item in sources] == [
        "Table", "Left", "Right", "Receiver", "Auxiliary",
    ]
    assert len(sources[1][1]["instances"]) == 5

    def prompt(entries, budget=None, **kwargs):
        return build_agent_context(
            Producer, [], [], design_context=entries, input_budget_tokens=budget, **kwargs
        )

    first = prompt(sources[:1])
    packed = prompt(sources, first.input_tokens_estimate)
    assert packed.user_prompt == first.user_prompt
    assert packed.omitted_modules == ("Left", "Right", "Receiver", "Auxiliary")
    table, = json.loads(packed.user_prompt)["design_context"]["siblings"]
    assert table["requirements"] == Table.docstring
    repair = dict(
        candidate=[{"op": "output", "args": {}}],
        diagnostic=DiagnosticPacket("bad", "Mismatch x \u2260 y. " * 20),
    )
    local = prompt((), **repair)
    trimmed = prompt(sources, local.input_tokens_estimate, **repair)
    assert trimmed.user_prompt == local.user_prompt
    assert len(trimmed.omitted_modules) == 5


def test_shared_context_survives_repairs_and_invalidates_cached_children(tmp_path):
    @module
    def Producer(x: In[8]) -> Out[8]:
        """Pass through x using the Consumer encoding."""

    @module
    def Consumer(x: In[8]) -> Out[8]:
        """Encoding version 1."""

    @module
    def Top(a: In[8], b: In[8]) -> Out[8]:
        p = Producer(a)
        Consumer(b)
        return f"Forward {p}."

    @module
    def Separate(x: In[8]) -> Out[8]:
        """Independent root."""

    requests = []

    class Backend:
        def __init__(self, resolved):
            pass

        def generate(self, system_prompt, user_prompt, **kwargs):
            request = json.loads(user_prompt)
            if request["module"] == "Producer":
                requests.append(request)
                if len(requests) == 1:
                    return BackendResponse("invalid", 0)
            source = "producer_out" if request["module"] == "Top" else "x"
            return BackendResponse(json.dumps([{"op": "output", "args": {"out": source}}]), 0)

    settings = replace(config(tmp_path), cache_enabled=True, checkpoint_enabled=True)

    def compile_graph(options=settings):
        compiler = CompilationCoordinator(options, backend_factory=Backend, model_identity={"model": "fake"})
        report = compiler.compile([Producer, Consumer, Top, Separate])
        assert report.success, report.failures
        return report.module_reports

    first = compile_graph()
    assert [r["task"] for r in requests] == ["generate_module_body", "repair_module_body"]
    assert requests[0]["design_context"] == requests[1]["design_context"]
    assert all(r.resumed for r in compile_graph().values())
    Consumer.docstring = "Encoding version 2."
    second = compile_graph()
    assert not second["Producer"].cache_hit and second["Separate"].cache_hit
    assert requests[-1]["design_context"]["siblings"][0]["requirements"] == Consumer.docstring
    Top.instances[1].input_map["x"] = "a"
    third = compile_graph()
    assert not third["Producer"].cache_hit
    fourth = compile_graph(replace(settings, context_window_tokens=8191))
    keys = {reports["Producer"].cache_key for reports in (first, second, third, fourth)}
    assert len(keys) == 4
    Consumer.docstring = "large " * 5000
    last = compile_graph()
    assert last["Producer"].compression_events == ["design_context_omitted:Consumer"]
    assert requests[-1]["design_context"]["parents"]
    assert not requests[-1]["design_context"]["siblings"]


def test_ready_siblings_compile_in_parallel_and_parent_waits(tmp_path):
    @module
    def A(x: In[8]) -> Out[8]:
        """out equals x."""
        pass

    @module
    def B(x: In[8]) -> Out[8]:
        """out equals x."""
        pass

    @module
    def Top(x: In[8]) -> Out[8]:
        a = A(x)
        B(x)
        return f"out equals {a}."

    class Backend:
        lock = threading.Lock()
        active = 0
        max_active = 0
        leaf_finished = 0

        def __init__(self, resolved):
            pass

        def generate(self, system_prompt, user_prompt, *, output_tokens=None):
            request = json.loads(user_prompt)
            module_name = request["module"]
            if module_name in {"A", "B"}:
                sibling, = request["design_context"]["siblings"]
                assert sibling["module"] == ("B" if module_name == "A" else "A")
                assert not request["instances"]
            else:
                assert "design_context" not in request
            with self.__class__.lock:
                self.__class__.active += 1
                self.__class__.max_active = max(
                    self.__class__.max_active, self.__class__.active
                )
                if module_name == "Top":
                    assert self.__class__.leaf_finished == 2
            if module_name in {"A", "B"}:
                time.sleep(0.08)
                body = [{"op": "output", "args": {"out": "x"}}]
            else:
                body = [{"op": "output", "args": {"out": "a_out"}}]
            with self.__class__.lock:
                self.__class__.active -= 1
                if module_name in {"A", "B"}:
                    self.__class__.leaf_finished += 1
            return BackendResponse(json.dumps(body), 0)

    report = CompilationCoordinator(
        config(tmp_path, parallelism=2),
        backend_factory=Backend,
        model_identity={"model": "fake"},
    ).compile([A, B, Top])

    assert report.success
    assert Backend.max_active == 2
    assert report.module_reports["A"].hierarchy_depth == 0
    assert report.module_reports["Top"].hierarchy_depth == 1
    assert report.module_reports["Top"].direct_dependencies == ["A", "B"]


def test_artifact_hash_propagates_descendant_changes(tmp_path):
    cache = ModuleCache(config(tmp_path).resolve(), {"model": "fake"})
    leaf_v1 = cache.artifact_for(
        {"name": "Leaf", "ports": {}, "body": [{"op": "output", "args": {}}]}
    )
    leaf_v2 = cache.artifact_for(
        {
            "name": "Leaf",
            "ports": {},
            "body": [
                {"id": "x", "op": "constant", "value": 1, "width": 1},
                {"op": "output", "args": {}},
            ],
        }
    )
    middle_dict = {
        "name": "Middle",
        "ports": {},
        "body": [{"op": "output", "args": {}}],
    }
    middle_v1 = cache.artifact_for(middle_dict, [leaf_v1])
    middle_v2 = cache.artifact_for(middle_dict, [leaf_v2])
    assert middle_v1.semantic_hash != middle_v2.semantic_hash


def test_dependency_cycle_fails_before_llm(tmp_path):
    @module
    def A(x: In[8]) -> Out[8]:
        """out equals x."""
        pass

    @module
    def B(x: In[8]) -> Out[8]:
        """out equals x."""
        pass

    from cppl.frontend.module import InstanceCall

    A.instances.append(
        InstanceCall(None, "B", list(B.ports), {"x": "x"}, ["b_out"], B)
    )
    B.instances.append(
        InstanceCall(None, "A", list(A.ports), {"x": "x"}, ["a_out"], A)
    )

    class Backend:
        calls = 0

        def __init__(self, resolved):
            pass

        def generate(self, system_prompt, user_prompt, *, output_tokens=None):
            self.__class__.calls += 1
            raise AssertionError("LLM must not be called for an invalid hierarchy")

    report = CompilationCoordinator(
        config(tmp_path),
        backend_factory=Backend,
        model_identity={"model": "fake"},
    ).compile([A, B])

    assert not report.success
    assert "cycle" in report.design_error.lower()
    assert Backend.calls == 0


def test_failed_branch_blocks_only_its_ancestors_when_fail_fast_is_disabled(tmp_path):
    @module
    def Bad(x: In[8]) -> Out[8]:
        """out equals x."""
        pass

    @module
    def Good(x: In[8]) -> Out[8]:
        """out equals x."""
        pass

    @module
    def BadParent(x: In[8]) -> Out[8]:
        bad = Bad(x)
        return f"out equals {bad}."

    class Backend:
        bad_calls = 0

        def __init__(self, resolved):
            pass

        def generate(self, system_prompt, user_prompt, *, output_tokens=None):
            module_name = json.loads(user_prompt)["module"]
            if module_name == "Bad":
                self.__class__.bad_calls += 1
                if self.__class__.bad_calls == 1:
                    return BackendResponse("not-json", 0)
                raise RuntimeError("provider stopped after syntax repair")
            return BackendResponse(
                json.dumps([{"op": "output", "args": {"out": "x"}}]), 0
            )

    report = CompilationCoordinator(
        config(tmp_path, parallelism=2, fail_fast=False),
        backend_factory=Backend,
        model_identity={"model": "fake"},
    ).compile([Bad, Good, BadParent], max_retries=1)

    assert not report.success
    assert report.module_reports["Bad"].status == "failed"
    assert report.module_reports["Bad"].attempts == 2
    assert report.module_reports["Bad"].simulation_attempts == 0
    assert report.module_reports["Bad"].static_repairs == 1
    assert report.module_reports["Good"].status == "success"
    assert report.module_reports["BadParent"].status == "blocked"
    assert report.module_reports["BadParent"].failure_origin == "dependency"
