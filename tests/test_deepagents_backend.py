"""Deep Agents backend and compiler integration tests."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier, Thread

import pytest
from deepagents.middleware import SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from cppl import In, Out, module
from cppl.agents import backend as backend_module
from cppl.agents.backend import DeepAgentsBackend, LLMBackendError
from cppl.agents.context import COMPACT_SYSTEM_PROMPT, GENERATION_SYSTEM_PROMPT
from cppl.agents.models import AgentConfig, ContextBudgetError
from cppl.tools import IRToolSession, ToolSessionError, ToolSessionLimits
from cppl.agents.worker import invoke_generation_backend
from cppl.harness.schema import IRSchemaError, validate_ir_body
from cppl.agents.runtime import CompilationCoordinator


def config(tmp_path, *, retries=0, tool_mode="auto"):
    return AgentConfig(
        cache_enabled=False,
        cache_dir=tmp_path / "cache",
        max_parallelism=2,
        context_window_tokens=8192,
        output_tokens=2048,
        safety_margin_tokens=512,
        transport_retries=retries,
        tool_mode=tool_mode,
    ).resolve()


def test_deepagents_runs_prompt_model_parser_pipeline(tmp_path, monkeypatch):
    calls = []
    original = SummarizationMiddleware.wrap_model_call

    def record_context_tools(self, request, handler):
        calls.append(request.tools)
        return original(self, request, handler)

    monkeypatch.setattr(SummarizationMiddleware, "wrap_model_call", record_context_tools)
    model = FakeListChatModel(responses=['[{"op":"output","args":{"out":"a"}}]'])
    backend = DeepAgentsBackend(config(tmp_path), chat_model=model)

    response = backend.generate("system instructions", '{"module":"M"}')

    assert response.text.startswith("[")
    assert response.transport_retries == 0
    assert calls == [[]]


@pytest.fixture
def agent_builds(monkeypatch):
    builds = []
    create = backend_module.create_deep_agent

    def record_build(**kwargs):
        builds.append(kwargs["system_prompt"])
        return create(**kwargs)

    monkeypatch.setattr(backend_module, "create_deep_agent", record_build)
    return builds


def test_graph_reuse_keeps_model_settings_and_messages_local(tmp_path, agent_builds):
    calls = []

    class RecordingModel(FakeListChatModel):
        def _call(self, messages, **kwargs):
            calls.append(([message.text for message in messages], kwargs["max_tokens"]))
            return super()._call(messages, **kwargs)

    backend = DeepAgentsBackend(config(tmp_path), chat_model=RecordingModel(responses=["ok"]))
    for system, user, limit in [("A", "first", 90), ("A", "next", 100), ("B", "last", 120)]:
        result = backend.generate(system, user, output_tokens=limit)
        assert result.model_turns == 1
        assert result.extra_input_tokens_estimate == 0
        assert result.transport_retries == 0
    assert agent_builds == ["A", "B"]
    assert calls == [(["A", "first"], 90), (["A", "next"], 100), (["B", "last"], 120)]


def test_model_retry_middleware_reports_retry_count(tmp_path):
    class FlakyModel(FakeListChatModel):
        failures: int = 1

        def _call(self, *args, **kwargs):
            if self.failures:
                self.failures -= 1
                raise RuntimeError("temporary")
            return super()._call(*args, **kwargs)

    backend = DeepAgentsBackend(
        config(tmp_path, retries=1),
        chat_model=FlakyModel(responses=["ok"]),
    )

    response = backend.generate("system", "user")

    assert response.text == "ok"
    assert response.transport_retries == 1


def test_model_retry_middleware_retries_empty_text(tmp_path):
    backend = DeepAgentsBackend(
        config(tmp_path, retries=1),
        chat_model=FakeListChatModel(responses=["", "usable"]),
    )

    response = backend.generate("system", "user")

    assert response.text == "usable"
    assert response.transport_retries == 1


def test_coordinator_accepts_real_langchain_chat_model(tmp_path):
    @module
    def M(a: In[8]) -> Out[8]:
        """out equals a."""
        pass

    model = FakeListChatModel(
        responses=[json.dumps([{"op": "output", "args": {"out": "a"}}])]
    )

    def factory(resolved):
        return DeepAgentsBackend(resolved, chat_model=model)

    report = CompilationCoordinator(
        AgentConfig(
            cache_enabled=False,
            cache_dir=tmp_path / "cache",
            max_parallelism=1,
            context_window_tokens=8192,
            output_tokens=2048,
            safety_margin_tokens=512,
        ),
        backend_factory=factory,
        model_identity={"provider": "fake", "model": "fake"},
    ).compile([M])

    assert report.success
    assert report.module_reports["M"].attempts == 1
    assert report.module_reports["M"].simulation_attempts == 0
    assert report.module_reports["M"].static_repairs == 0


def test_model_failure_ends_module_compilation_with_report(tmp_path):
    @module
    def M(a: In[8]) -> Out[8]:
        """out equals a."""
        pass

    class FailingBackend:
        def __init__(self, resolved):
            pass

        def generate(self, system_prompt, user_prompt, *, output_tokens=None):
            raise LLMBackendError("provider unavailable")

    report = CompilationCoordinator(
        AgentConfig(
            cache_enabled=False,
            cache_dir=tmp_path / "cache",
            max_parallelism=1,
            context_window_tokens=8192,
            output_tokens=2048,
            safety_margin_tokens=512,
        ),
        backend_factory=FailingBackend,
        model_identity={"provider": "fake", "model": "fake"},
    ).compile([M])

    assert not report.success
    assert report.module_reports["M"].error_category == "LLMBackendError"
    assert "provider unavailable" in report.module_reports["M"].error


def test_ir_schema_rejects_unknown_operation_and_invalid_id():
    with pytest.raises(IRSchemaError, match="Input tag 'binary'"):
        validate_ir_body([{"id": "x", "op": "binary", "args": ["a", "b"]}])
    with pytest.raises(IRSchemaError, match="pattern"):
        validate_ir_body([{"id": "", "op": "constant", "value": 0, "width": 1}])
    with pytest.raises(IRSchemaError, match="pattern"):
        validate_ir_body([{"id": "300", "op": "constant", "value": 0, "width": 1}])
    with pytest.raises(IRSchemaError, match="pattern"):
        validate_ir_body(
            [
                {
                    "id": ["1"],
                    "op": "mem",
                    "width": 8,
                    "depth": 1,
                    "clock": "clk",
                    "reads": [{"addr": "addr", "enable": "enable"}],
                    "writes": [],
                }
            ]
        )


def test_deepagents_runs_native_tool_loop(tmp_path):
    body = [{"op": "output", "args": {"out": "a"}}]

    class ToolModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "replace_ir",
                        "args": {"body": body},
                        "id": "replace-1",
                        "type": "tool_call",
                    },
                    {
                        "name": "submit_ir",
                        "args": {},
                        "id": "submit-1",
                        "type": "tool_call",
                    },
                ],
            )
        ]
    )
    backend = DeepAgentsBackend(config(tmp_path), chat_model=model)
    session = IRToolSession(
        initial_candidate=None,
        task_context="module M",
        validate_candidate=lambda candidate, patterns: ({"body": candidate}, 0),
        has_patterns=False,
        remaining_pattern_attempts=1,
        limits=ToolSessionLimits(),
    )
    try:
        response = backend.generate_with_tools("system", "user", session)
    finally:
        session.close()

    assert json.loads(response.text) == body
    assert response.used_tools
    assert response.model_turns == 1
    assert session.stats.counts == {"replace_ir": 1, "submit_ir": 1}


def test_tool_calling_auto_mode_falls_back_to_existing_generation(tmp_path):
    bindings = []

    class NoToolModel(FakeListChatModel):
        def bind_tools(self, tools, **kwargs):
            bindings.append(tools)
            raise NotImplementedError("tools unsupported")

        def _call(self, messages, **kwargs):
            assert messages[0].text == COMPACT_SYSTEM_PROMPT
            return super()._call(messages, **kwargs)

    backend = DeepAgentsBackend(
        config(tmp_path),
        chat_model=NoToolModel(responses=['[{"op":"output","args":{"out":"a"}}]']),
    )
    session = IRToolSession(
        initial_candidate=None,
        task_context="module M",
        validate_candidate=lambda candidate, patterns: ({"body": candidate}, 0),
        has_patterns=False,
        remaining_pattern_attempts=1,
        limits=ToolSessionLimits(),
    )
    try:
        response = backend.generate_with_tools(GENERATION_SYSTEM_PROMPT, "user", session)
        again = backend.generate_with_tools(GENERATION_SYSTEM_PROMPT, "another request", session)
    finally:
        session.close()

    assert response.text.startswith("[")
    assert response.tool_fallback_reason == again.tool_fallback_reason != ""
    assert response.extra_input_tokens_estimate == again.extra_input_tokens_estimate == 0
    assert len(bindings) == 1


def test_empty_tool_turn_falls_back_immediately_in_auto_mode(tmp_path):
    bindings = []

    class EmptyThenDirectModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            bindings.append(tools)
            return self

    model = EmptyThenDirectModel(
        responses=[
            AIMessage(content=""),
            AIMessage(content='[{"op":"output","args":{"out":"a"}}]'),
        ]
    )
    backend = DeepAgentsBackend(config(tmp_path), chat_model=model)
    session = IRToolSession(
        initial_candidate=None,
        task_context="module M",
        validate_candidate=lambda candidate, patterns: ({"body": candidate}, 0),
        has_patterns=False,
        remaining_pattern_attempts=1,
        limits=ToolSessionLimits(),
    )
    try:
        response = backend.generate_with_tools("system", "user", session)
        again = backend.generate_with_tools("system", "next", session)
    finally:
        session.close()

    assert response.text.startswith("[")
    assert response.model_turns == again.model_turns == 2
    assert len(bindings) == 2
    assert "no candidate" in response.tool_fallback_reason


def test_tool_calling_required_mode_rejects_unsupported_model(tmp_path):
    class NoToolModel(FakeListChatModel):
        def bind_tools(self, tools, **kwargs):
            raise NotImplementedError("tools unsupported")

    backend = DeepAgentsBackend(
        config(tmp_path, tool_mode="required"),
        chat_model=NoToolModel(responses=["unused"]),
    )
    session = IRToolSession(
        initial_candidate=None,
        task_context="module M",
        validate_candidate=lambda candidate, patterns: ({"body": candidate}, 0),
        has_patterns=False,
        remaining_pattern_attempts=1,
        limits=ToolSessionLimits(),
    )
    try:
        with pytest.raises(LLMBackendError, match="does not support tool calling"):
            backend.generate_with_tools("system", "user", session)
    finally:
        session.close()


def test_tool_calling_off_mode_skips_tool_binding(tmp_path):
    class ToolBindingMustNotRun(FakeListChatModel):
        def bind_tools(self, tools, **kwargs):
            raise AssertionError("Tool mode off should not bind tools")

    backend = DeepAgentsBackend(
        config(tmp_path, tool_mode="off"),
        chat_model=ToolBindingMustNotRun(
            responses=['[{"op":"output","args":{"out":"a"}}]']
        ),
    )
    session = IRToolSession(
        initial_candidate=None,
        task_context="module M",
        validate_candidate=lambda candidate, patterns: ({"body": candidate}, 0),
        has_patterns=False,
        remaining_pattern_attempts=1,
        limits=ToolSessionLimits(),
    )
    try:
        response = backend.generate_with_tools("system", "user", session)
    finally:
        session.close()

    assert response.text.startswith("[")
    assert not response.used_tools


def test_agent_tool_configuration_resolves_from_environment(monkeypatch):
    monkeypatch.setenv("CPPL_AGENT_TOOL_MODE", "required")
    monkeypatch.setenv("CPPL_AGENT_MAX_TOOL_ROUNDS", "7")
    monkeypatch.setenv("CPPL_AGENT_TOOL_TIMEOUT", "1.5")
    monkeypatch.setenv("CPPL_AGENT_MAX_TOOL_OUTPUT_CHARS", "2048")

    resolved = AgentConfig().resolve()

    assert resolved.tool_mode == "required"
    assert resolved.max_tool_rounds == 7
    assert resolved.tool_timeout_seconds == 1.5
    assert resolved.max_tool_output_chars == 2048


def test_agent_tool_configuration_rejects_invalid_values():
    with pytest.raises(ValueError, match="tool_mode"):
        AgentConfig(tool_mode="shell").resolve()
    with pytest.raises(ValueError, match="max_tool_rounds"):
        AgentConfig(max_tool_rounds=0).resolve()


def test_provider_environment_and_cache_identity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "key-from-process")
    monkeypatch.setenv("CPPL_AGENT_MODEL", "openai:gpt-4.1")
    (tmp_path / ".env").write_text(
        "CPPL_AGENT_MODEL=anthropic:ignored\n"
        "OPENAI_API_KEY=ignore-dotenv-key\n"
        "OPENAI_BASE_URL=https://example.invalid/v1?secret=hidden\n",
        encoding="utf-8",
    )
    backend = DeepAgentsBackend(config(tmp_path))
    identity = backend.peek_model_identity()
    assert identity["model"] == "openai:gpt-4.1"
    assert backend.chat_model.openai_api_key.get_secret_value() == "key-from-process"
    assert "hidden" not in json.dumps(identity)
    assert "key-from-process" not in json.dumps(identity)
    assert identity["endpoint"]
    assert "OPENAI_BASE_URL" not in os.environ


def test_project_credentials_are_isolated_between_model_instances(tmp_path, monkeypatch):
    for name in ("CPPL_AGENT_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    instances = []
    identities = []
    for name in ("first", "second"):
        project = tmp_path / name
        project.mkdir()
        (project / ".env").write_text(
            f"CPPL_AGENT_MODEL=openai:gpt-4.1\n"
            f"OPENAI_API_KEY=local-key-{name}\n"
            f"OPENAI_BASE_URL=https://{name}.invalid/v1\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(project)
        instances.append(DeepAgentsBackend(config(tmp_path)).chat_model)
        identities.append(DeepAgentsBackend.peek_model_identity())

    assert [model.openai_api_key.get_secret_value() for model in instances] == [
        "local-key-first", "local-key-second",
    ]
    assert [model.openai_api_base for model in instances] == [
        "https://first.invalid/v1", "https://second.invalid/v1",
    ]
    assert identities[0]["endpoint"] != identities[1]["endpoint"]
    assert all("local-key-" not in json.dumps(identity) for identity in identities)
    assert all(name not in os.environ for name in (
        "CPPL_AGENT_MODEL", "OPENAI_API_KEY", "OPENAI_BASE_URL",
    ))


def test_project_credential_is_redacted_from_provider_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CPPL_AGENT_MODEL", "openai:gpt-4.1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=local-secret-key\n", encoding="utf-8")

    def reject_model(model, *, api_key, **options):
        raise ValueError(f"invalid credential {api_key}")

    monkeypatch.setattr("cppl.agents.backend.init_chat_model", reject_model)
    with pytest.raises(LLMBackendError, match=r"invalid credential \[redacted\]") as exc:
        DeepAgentsBackend(config(tmp_path))
    assert "local-secret-key" not in str(exc.value)


def test_deepagents_reads_oversized_contract_from_virtual_file(tmp_path):
    body = [{"op": "output", "args": {"out": "a"}}]

    class ContractReader(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            names = {tool.name for tool in tools}
            assert {"replace_ir", "read_file"} <= names
            assert not names.intersection({"task", "execute", "write_file"})
            return self

        def _generate(self, messages, *args, **kwargs):
            results = [message for message in messages if isinstance(message, ToolMessage)]
            if results:
                assert "check tie-off bit 22" in results[-1].text
            else:
                assert "/cppl/contract.txt" in messages[-1].text
                assert "check tie-off bit 22" not in messages[-1].text
            return super()._generate(messages, *args, **kwargs)

    model = ContractReader(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "read_file", "args": {"file_path": "/cppl/contract.txt", "limit": 6},
            "id": "contract", "type": "tool_call",
        }]),
        AIMessage(content=json.dumps(body)),
    ])
    backend = DeepAgentsBackend(config(tmp_path), chat_model=model)
    with IRToolSession(
        initial_candidate=None, task_context="contract",
        validate_candidate=lambda candidate, patterns: ({}, 0),
        has_patterns=False, remaining_pattern_attempts=0, limits=ToolSessionLimits(),
    ) as session:
        result = backend.generate_with_tools(
            "system", json.dumps({"check": "check tie-off bit 22", "details": "width " * 6000}), session,
        )
    assert json.loads(result.text) == body
    assert result.context_events == ("contract_stored_in_deepagents",)
    assert result.input_tokens_estimate < 500


def test_repeated_repairs_keep_read_access_to_oversized_contract(tmp_path):
    tool_sets = []
    body = [{"op": "output", "args": {"out": "a"}}]
    wrong = AIMessage(content='[{"op":"output","args":{"wrong":"a"}}]')

    class RepairModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            tool_sets.append({tool.name for tool in tools})
            return self

        def _generate(self, messages, *args, **kwargs):
            if self.i == 4:
                tool_result = next(message for message in messages if isinstance(message, ToolMessage))
                assert "preserve this exact requirement" in tool_result.text
            return super()._generate(messages, *args, **kwargs)

    def PassThrough(a: In[8]) -> Out[8]:
        pass

    PassThrough.__doc__ = "preserve this exact requirement\n" + "out equals a.\n" * 6000
    model = RepairModel(responses=[
        wrong, wrong.model_copy(), wrong.model_copy(),
        AIMessage(content="", tool_calls=[{
            "name": "read_file", "args": {"file_path": "/cppl/requirements.txt", "limit": 3},
            "id": "repair-contract", "type": "tool_call",
        }]),
        AIMessage(content=json.dumps(body)),
    ])
    report = CompilationCoordinator(
        AgentConfig(
            cache_enabled=False, cache_dir=tmp_path / "cache", checkpoint_enabled=False,
            max_parallelism=1, max_module_tokens=100000, transport_retries=0, tool_mode="auto",
        ),
        backend_factory=lambda resolved: DeepAgentsBackend(resolved, chat_model=model),
    ).compile([module(PassThrough)])
    assert report.success, report.failures
    assert report.modules[0]["body"] == body
    assert all({"replace_ir", "read_file"} <= names for names in tool_sets[:3])
    assert tool_sets[3:] == [{"read_file"}, {"read_file"}]


def test_tool_mode_off_does_not_enable_contract_reads(tmp_path):
    backend = DeepAgentsBackend(
        config(tmp_path, tool_mode="off"),
        chat_model=FakeListChatModel(responses=["never used"]),
    )
    with IRToolSession(
        initial_candidate=None, task_context="oversized contract",
        validate_candidate=lambda candidate, patterns: ({}, 0),
        has_patterns=False, remaining_pattern_attempts=0, limits=ToolSessionLimits(),
    ) as session:
        with pytest.raises(ContextBudgetError, match="exceeds the input budget"):
            invoke_generation_backend(
                backend, "system", "requirement " * 6000, tool_session=session,
                tool_mode="off", repair_read_only=True,
            )


@pytest.mark.parametrize("tool_mode", ["auto", "off"])
def test_deepagents_checks_deadline_before_model(tmp_path, tool_mode):
    backend = DeepAgentsBackend(
        config(tmp_path), chat_model=FakeListChatModel(responses=["never used"]),
    )
    with IRToolSession(
        initial_candidate=None, task_context="deadline",
        validate_candidate=lambda candidate, patterns: ({}, 0),
        has_patterns=False, remaining_pattern_attempts=0,
        limits=ToolSessionLimits(deadline_monotonic=0),
    ) as session:
        with pytest.raises(ToolSessionError, match="deadline"):
            invoke_generation_backend(
                backend, "system", "user", tool_session=session, tool_mode=tool_mode,
            )
    assert not session.stats.calls


def test_deepagents_offloads_large_tool_results(tmp_path):
    body = [{"op": "output", "args": {"out": "a"}, "notes": "proof " * 500}]

    class ToolReader(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, *args, **kwargs):
            for message in messages:
                if isinstance(message, ToolMessage):
                    assert "/large_tool_results/" in message.text
                    assert body[0]["notes"] not in message.text
            return super()._generate(messages, *args, **kwargs)

    model = ToolReader(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "query_ir", "args": {"pointer": "/0/notes"},
            "id": "query", "type": "tool_call",
        }]),
        AIMessage(content='[{"op":"output","args":{"out":"a"}}]'),
    ])
    backend = DeepAgentsBackend(AgentConfig(
        max_tool_output_chars=400, transport_retries=0,
    ).resolve(), chat_model=model)
    with IRToolSession(
        initial_candidate=body, task_context="offload",
        validate_candidate=lambda candidate, patterns: ({}, 0),
        has_patterns=False, remaining_pattern_attempts=0, limits=ToolSessionLimits(),
    ) as session:
        result = backend.generate_with_tools("system", "user", session)
    assert result.model_turns == 2
    assert session.stats.counts == {"query_ir": 1}


def test_deepagents_summarizes_tool_history(tmp_path):
    class SummarizingModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, *args, **kwargs):
            if any("Messages to summarize:" in message.text for message in messages):
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="IR inspection summary."))])
            return super()._generate(messages, *args, **kwargs)

    body = [{"op": "output", "args": {"out": "a"}}]
    model = SummarizingModel(responses=[
        *[
            AIMessage(content="inspection " * 1100, tool_calls=[{
                "name": "query_ir", "args": {"pointer": "/0/op"},
                "id": f"query-{index}", "type": "tool_call",
            }])
            for index in range(4)
        ],
        AIMessage(content=json.dumps(body)),
    ])
    backend = DeepAgentsBackend(AgentConfig(
        context_window_tokens=8192, output_tokens=2048, safety_margin_tokens=512,
        max_tool_rounds=6, transport_retries=0,
    ).resolve(), chat_model=model)
    with IRToolSession(
        initial_candidate=body, task_context="summary",
        validate_candidate=lambda candidate, patterns: ({}, 0),
        has_patterns=False, remaining_pattern_attempts=0, limits=ToolSessionLimits(),
    ) as session:
        result = backend.generate_with_tools("system", "user", session)
    assert json.loads(result.text) == body
    assert result.compression_calls > 0
    assert result.model_turns == 5 + result.compression_calls
    assert "deepagents_history_summarized" in result.context_events


def test_parallel_modules_keep_separate_tool_candidates(tmp_path, agent_builds):
    start = Barrier(2)

    class ParallelModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, *args, **kwargs):
            source = json.loads(messages[-1].text)
            input_port = next(port["name"] for port in source["ports"] if port["direction"] == "input")
            start.wait(timeout=5)
            message = AIMessage(content="", tool_calls=[
                {
                    "name": "replace_ir",
                    "args": {"body": [{"op": "output", "args": {"out": input_port}}]},
                    "id": "replace", "type": "tool_call",
                },
                {"name": "submit_ir", "args": {}, "id": "submit", "type": "tool_call"},
            ])
            return ChatResult(generations=[ChatGeneration(message=message)])

    @module
    def First(a: In[8]) -> Out[8]:
        """out equals a."""
        pass

    @module
    def Second(b: In[8]) -> Out[8]:
        """out equals b."""
        pass

    model = ParallelModel(responses=[AIMessage(content="unused")])
    report = CompilationCoordinator(
        AgentConfig(cache_enabled=False, checkpoint_enabled=False, max_parallelism=2, transport_retries=0),
        backend_factory=lambda resolved: DeepAgentsBackend(resolved, chat_model=model),
        model_identity={"model": "parallel-test"},
    ).compile([First, Second])
    assert report.success, report.failures
    assert {item["name"]: item["body"][-1]["args"]["out"] for item in report.modules} == {
        "First": "a", "Second": "b",
    }
    assert agent_builds == [GENERATION_SYSTEM_PROMPT]
    assert all(item.tool_calls == 2 and item.model_turns == 1 for item in report.module_reports.values())


def test_installed_cli_compiles_python_dsl(tmp_path, monkeypatch):
    pytest.importorskip("pycde")
    requests = []

    class ModelEndpoint(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), payload))
            completion = {
                "id": "local-model", "object": "chat.completion", "created": 0,
                "model": "gpt-4.1", "choices": [{
                    "index": 0, "finish_reason": "stop", "message": {
                        "role": "assistant",
                        "content": json.dumps([{"op": "output", "args": {"out": "a"}}]),
                    },
                }],
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(completion).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelEndpoint)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "local-test-credential")
    monkeypatch.setenv("CPPL_AGENT_MODEL", "openai:gpt-4.1")
    monkeypatch.setenv("CPPL_AGENT_TOOL_MODE", "off")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    design = tmp_path / "design.py"
    design.write_text(
        'from cppl import Design, In, Out, module\n'
        'print("DSL import message")\n'
        '@module\n'
        'def PassThrough(a: In[8]) -> Out[8]:\n'
        '    """out equals a."""\n'
        '    pass\n'
        'custom = Design().add(PassThrough)\n',
        encoding="utf-8",
    )
    executable = Path(sys.executable).with_name("circuitppl.exe" if os.name == "nt" else "circuitppl")
    try:
        result = subprocess.run(
            [str(executable), str(design), "--design", "custom", "--verilog"],
            cwd=tmp_path, capture_output=True, text=True, timeout=25,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert result.returncode == 0, result.stderr
    assert "module PassThrough" in result.stdout
    assert "DSL import message" in result.stderr
    assert "DSL import message" not in result.stdout
    assert len(requests) == 1
    path, auth, body = requests[0]
    assert path == "/v1/chat/completions"
    assert auth == "Bearer local-test-credential"
    assert not body.get("tools")
