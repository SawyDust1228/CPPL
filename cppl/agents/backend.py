"""Deep Agents model transport for CPPL compilation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import os
import re
from threading import Lock
import time
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.backends.utils import create_file_data
from deepagents.middleware import FilesystemMiddleware, SummarizationMiddleware
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    before_model,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from .context import direct_system_prompt, estimate_tokens
from .models import AgentRuntimeError, ContextBudgetError, ResolvedAgentConfig
from ..tools import IRToolSession, ToolSessionError
from ..env import read_project_environment, resolve_env_value


class LLMBackendError(AgentRuntimeError):
    """The model or provider could not complete a CPPL request."""


@dataclass(frozen=True)
class BackendResponse:
    text: str
    transport_retries: int
    model_turns: int = 1
    extra_input_tokens_estimate: int = 0
    output_tokens_estimate: int = 0
    used_tools: bool = False
    tool_fallback_reason: str = ""
    input_tokens_estimate: int | None = None
    compression_calls: int = 0
    context_events: tuple[str, ...] = ()


@runtime_checkable
class LLMBackend(Protocol):
    def generate(
        self, system_prompt: str, user_prompt: str, *, output_tokens: int | None = None
    ) -> BackendResponse: ...


def unsupported_tools(error: Exception) -> bool:
    return isinstance(error, NotImplementedError) or getattr(
        error, "status_code", None
    ) in {None, 400, 422} and bool(re.search(
        r"does not support (?:tools?|function calling)|tools? (?:are |is )?not supported|"
        r"unsupported (?:tool|function)|(?:unknown|invalid) (?:parameter|field).{0,12}tools",
        str(error), re.IGNORECASE,
    ))


def safe_error(error: Exception, model_secrets: tuple[str, ...] = ()) -> str:
    message = str(error)
    secrets = set(model_secrets)
    for name, value in os.environ.items():
        if name.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET")) and value:
            secrets.add(value)
    for value in sorted(secrets, key=len, reverse=True):
        message = message.replace(value, "[redacted]")
    return message[:500]


PROVIDER_OPTIONS = {
    "openai": {
        "api_key": ("OPENAI_API_KEY",),
        "base_url": ("OPENAI_API_BASE", "OPENAI_BASE_URL"),
        "organization": ("OPENAI_ORG_ID", "OPENAI_ORGANIZATION"),
        "openai_proxy": ("OPENAI_PROXY",),
    },
    "anthropic": {
        "api_key": ("ANTHROPIC_API_KEY",),
        "auth_token": ("ANTHROPIC_AUTH_TOKEN",),
        "base_url": ("ANTHROPIC_API_URL", "ANTHROPIC_BASE_URL"),
    },
    "google_genai": {
        "api_key": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        "project": ("GOOGLE_CLOUD_PROJECT",),
        "location": ("GOOGLE_CLOUD_LOCATION",),
    },
    "azure_openai": {
        "api_key": ("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY"),
        "azure_ad_token": ("AZURE_OPENAI_AD_TOKEN",),
        "azure_endpoint": ("AZURE_OPENAI_ENDPOINT",),
        "azure_deployment": ("AZURE_OPENAI_DEPLOYMENT_NAME",),
        "api_version": ("OPENAI_API_VERSION",),
    },
}


def resolve_provider_options() -> tuple[str | None, dict]:
    project = read_project_environment()
    model = resolve_env_value("CPPL_AGENT_MODEL", project=project)
    provider = model.partition(":")[0] if model else ""
    options = {}
    for option, names in PROVIDER_OPTIONS.get(provider, {}).items():
        value = resolve_env_value(*names, project=project)
        if value is not None:
            options[option] = value
    if provider == "google_genai":
        vertex = resolve_env_value("GOOGLE_GENAI_USE_VERTEXAI", project=project)
        if vertex and vertex.lower() in {"true", "1", "false", "0"}:
            options["vertexai"] = vertex.lower() in {"true", "1"}
    return model, options


def endpoint_fingerprint(endpoint: str | None) -> str | None:
    if not endpoint:
        return None
    try:
        parsed = urlsplit(endpoint)
        address = (parsed.scheme, parsed.hostname, parsed.port, parsed.path)
    except ValueError:
        return None
    return hashlib.sha256(repr(address).encode("utf-8")).hexdigest()


def message_tokens(message) -> int:
    payload = {"content": message.content, "calls": getattr(message, "tool_calls", [])}
    return estimate_tokens(json.dumps(payload, ensure_ascii=False, default=str))


class SummaryUsage(BaseCallbackHandler):
    """Account for Deep Agents' internal model calls in the compiler report."""

    raise_error = True

    def __init__(self, session: IRToolSession | None) -> None:
        self.session = session
        self.calls = self.input_tokens = self.output_tokens = 0
        self.generation_tokens = 0
        self.runs = set()

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        if not metadata or metadata.get("lc_source") != "summarization":
            return
        tokens = sum(message_tokens(message) for batch in messages for message in batch)
        if self.session is not None:
            self.session.check_runtime_budget(
                self.generation_tokens + self.input_tokens + self.output_tokens + tokens
            )
        self.calls += 1
        self.input_tokens += tokens
        self.runs.add(run_id)

    def on_llm_end(self, response, *, run_id, **kwargs):
        if run_id not in self.runs:
            return
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                self.output_tokens += usage["output_tokens"] if usage else estimate_tokens(generation.text)


class CompilerSummarization(SummarizationMiddleware):
    """Give Deep Agents the same tool set that the provider will receive."""

    def __init__(self, model, *, allowed_tools: set[str], **options):
        super().__init__(model, **options)
        self.allowed_tools = allowed_tools

    @property
    def name(self) -> str:
        return "SummarizationMiddleware"

    def wrap_model_call(self, request, handler):
        tools = [tool for tool in request.tools if getattr(tool, "name", None) in self.allowed_tools]
        return super().wrap_model_call(request.override(tools=tools), handler)


@dataclass
class _RunContext:
    """Invocation-local state. Shared graphs must never capture a module session."""

    session: IRToolSession | None
    output_tokens: int
    summary: SummaryUsage = field(init=False)
    attempts: int = 0
    turns: int = 0
    first_input: int = 0
    input_tokens: int = 0
    generated_tokens: int = 0
    read_virtual_file: bool = False
    last: AIMessage | None = None

    def __post_init__(self):
        self.summary = SummaryUsage(self.session)

    def check_budget(self) -> None:
        if self.session:
            self.session.check_runtime_budget(
                self.summary.generation_tokens + self.summary.input_tokens + self.summary.output_tokens
            )


def ir_tool(definition: dict) -> StructuredTool:
    name = definition["name"]

    def execute(runtime: ToolRuntime[_RunContext], **arguments):
        session = runtime.context.session
        if session is None:
            raise ToolSessionError("IR tools require a compilation session.")
        if session.submitted:
            return json.dumps({"ok": False, "message": "The candidate is already submitted."})
        return json.dumps(session.execute(name, arguments, limit_output=False), ensure_ascii=False)

    return StructuredTool.from_function(
        execute, name=name, description=definition["description"],
        args_schema=definition["parameters"], infer_schema=False,
    )


class DeepAgentsBackend:
    def __init__(
        self, config: ResolvedAgentConfig, *, chat_model: BaseChatModel | None = None
    ) -> None:
        self.config = config
        self.model_secrets: tuple[str, ...] = ()
        if chat_model is None:
            model, options = resolve_provider_options()
            if not model or not all(part.strip() for part in model.partition(":")[::2]):
                raise LLMBackendError("Set CPPL_AGENT_MODEL to a provider:model value.")
            self.model_secrets = tuple(
                value for name, value in options.items() if name.endswith(("_key", "_token"))
            )
            try:
                chat_model = init_chat_model(
                    model, max_retries=0, timeout=config.request_timeout, max_tokens=config.output_tokens,
                    **options,
                )
            except Exception as exc:
                raise LLMBackendError(
                    f"Could not initialize {model!r}. Check provider configuration and credentials: "
                    f"{safe_error(exc, self.model_secrets)}"
                ) from None
        self.chat_model = chat_model
        self._agents = {}
        self._agent_lock = Lock()
        self._tool_fallback_reason = ""

    @staticmethod
    def peek_model_identity() -> dict[str, str | None]:
        model, options = resolve_provider_options()
        provider = model.partition(":")[0] if model else None
        return {
            "backend": "deepagents",
            "model": model,
            "provider": provider,
            "endpoint": endpoint_fingerprint(options.get("base_url") or options.get("azure_endpoint")),
        }

    def generate(
        self, system_prompt: str, user_prompt: str, *, output_tokens: int | None = None
    ) -> BackendResponse:
        return self.run(system_prompt, user_prompt, output_tokens)

    def generate_direct(
        self, system_prompt: str, user_prompt: str, session: IRToolSession,
        *, output_tokens: int | None = None, allow_contract_reads: bool = False,
    ) -> BackendResponse:
        return self.run(
            system_prompt, user_prompt, output_tokens,
            session=session, allow_contract_reads=allow_contract_reads,
        )

    def generate_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        session: IRToolSession,
        *,
        output_tokens: int | None = None,
    ) -> BackendResponse:
        reason = self._tool_fallback_reason
        result = None
        if self.config.tool_mode != "off" and not reason:
            try:
                result = self.run(
                    system_prompt, user_prompt, output_tokens, session=session, with_tools=True,
                )
            except UnsupportedToolCalling:
                reason = "The configured model does not support tool calling."
                if session.stats.calls or self.config.tool_mode == "required":
                    raise LLMBackendError(reason) from None
                # Remember binding failures for this model. Empty replies only
                # warrant falling back for the current request.
                self._tool_fallback_reason = reason
            else:
                if result.text.strip():
                    return result
                reason = "The tool session produced no candidate."
                if session.stats.calls or result.used_tools or self.config.tool_mode == "required":
                    raise ToolSessionError(reason)

        fallback = self.generate_direct(
            direct_system_prompt(system_prompt), user_prompt, session, output_tokens=output_tokens,
        )
        if result is None:
            # A rejected tool binding produced no model response or token usage.
            return replace(fallback, tool_fallback_reason=reason)
        return replace(
            fallback,
            tool_fallback_reason=reason,
            model_turns=fallback.model_turns + result.model_turns,
            transport_retries=fallback.transport_retries + result.transport_retries,
            extra_input_tokens_estimate=(
                fallback.extra_input_tokens_estimate
                + (result.input_tokens_estimate or 0)
                + result.extra_input_tokens_estimate
            ),
            output_tokens_estimate=fallback.output_tokens_estimate + result.output_tokens_estimate,
            compression_calls=fallback.compression_calls + result.compression_calls,
            context_events=(*result.context_events, *fallback.context_events),
        )

    def _agent_for(self, system_prompt: str, definitions: list[dict], can_read_files: bool):
        # Each backend has a fixed model/config. Keep one graph per tool set,
        # replacing it if a caller supplies a different system prompt.
        key = (can_read_files, tuple(item["name"] for item in definitions))
        with self._agent_lock:
            cached = self._agents.get(key)
            if cached is None or cached[0] != system_prompt:
                agent = self._build_agent(system_prompt, definitions, can_read_files)
                self._agents[key] = (system_prompt, agent)
                return agent
            return cached[1]

    def _build_agent(self, system_prompt: str, definitions: list[dict], can_read_files: bool):
        limits = self.config
        tools = [ir_tool(definition) for definition in definitions]
        allowed = {tool.name for tool in tools}
        if can_read_files:
            allowed.add("read_file")
        rounds = limits.max_tool_rounds if can_read_files else 1
        backend = StateBackend()

        @before_model(can_jump_to=["end"])
        def stop_after_submit(state, runtime):
            session = runtime.context.session
            if tools and session and session.submitted:
                return {"jump_to": "end"}
            return None

        @wrap_tool_call
        def dispatch_ir_tools(request, handler):
            name = request.tool_call["name"]
            if name not in allowed:
                return ToolMessage(
                    content="Tool unavailable for this compilation.",
                    tool_call_id=request.tool_call["id"], status="error",
                )
            if name == "read_file":
                run = request.runtime.context
                run.check_budget()
                run.read_virtual_file = True
            return handler(request)

        @wrap_model_call
        def request_model(request, handler):
            run = request.runtime.context
            run.check_budget()
            session = run.session
            timeout = limits.request_timeout
            if session and session.limits.deadline_monotonic is not None:
                timeout = min(timeout, max(0.001, session.limits.deadline_monotonic - time.monotonic()))
            settings = {
                **request.model_settings, **limits.generation_kwargs,
                "max_tokens": run.output_tokens, "timeout": timeout,
            }
            run.attempts += 1
            response = handler(request.override(model_settings=settings))
            run.last = next((message for message in reversed(response.result) if isinstance(message, AIMessage)), None)
            if not tools and (run.last is None or not (run.last.text.strip() or run.last.tool_calls)):
                raise ValueError("The model returned an empty text response.")
            run.turns += 1
            usage = run.last.usage_metadata if run.last else None
            consumed = usage["input_tokens"] if usage else (
                estimate_tokens(system_prompt) + sum(map(message_tokens, request.messages))
            )
            if run.turns == 1:
                run.first_input = consumed
            run.input_tokens += consumed
            run.generated_tokens += usage["output_tokens"] if usage else message_tokens(run.last) if run.last else 0
            run.summary.generation_tokens = run.input_tokens - run.first_input + run.generated_tokens
            return response

        return create_deep_agent(
            model=self.chat_model, tools=tools, system_prompt=system_prompt,
            backend=backend, checkpointer=False, context_schema=_RunContext,
            middleware=[
                FilesystemMiddleware(
                    backend=backend, tools=["read_file"],
                    tool_token_limit_before_evict=max(1, limits.max_tool_output_chars // 4),
                ),
                CompilerSummarization(
                    self.chat_model, backend=backend, allowed_tools=allowed,
                    trigger=("tokens", limits.input_budget_tokens) if can_read_files else None,
                    keep=("messages", 4),
                    trim_tokens_to_summarize=limits.input_budget_tokens,
                ),
                stop_after_submit,
                ModelCallLimitMiddleware(run_limit=rounds, exit_behavior="error"),
                ModelRetryMiddleware(
                    max_retries=limits.transport_retries, on_failure="error",
                    retry_on=lambda exc: not isinstance(exc, ToolSessionError)
                    and not unsupported_tools(exc)
                    and getattr(exc, "status_code", None) not in {400, 401, 403, 404, 422},
                ),
                request_model,
                dispatch_ir_tools,
            ],
        )

    def run(
        self,
        system_prompt: str,
        user_prompt: str,
        output_tokens: int | None,
        *,
        session: IRToolSession | None = None,
        with_tools: bool = False,
        allow_contract_reads: bool = False,
    ) -> BackendResponse:
        limits = self.config
        files = {}
        context_events = []
        if estimate_tokens(system_prompt) + estimate_tokens(user_prompt) > limits.input_budget_tokens:
            if not (with_tools or allow_contract_reads):
                raise ContextBudgetError("The request exceeds the input budget. Increase the context window or enable IR tools.")
            try:
                contract = json.loads(user_prompt)
            except json.JSONDecodeError:
                content = user_prompt
            else:
                if isinstance(contract, dict) and isinstance(contract.get("requirements"), str):
                    files["/cppl/requirements.txt"] = create_file_data(contract["requirements"])
                    contract["requirements"] = "Read the full requirements from /cppl/requirements.txt."
                content = json.dumps(contract, indent=2, ensure_ascii=False)
            files["/cppl/contract.txt"] = create_file_data(content)
            user_prompt = (
                "Read the full module contract in /cppl/contract.txt with read_file, using offset and limit "
                "to read at most 80 lines at a time. Implement the exact ports, requirements, patterns, "
                "and repair instructions in that file."
            )
            context_events.append("contract_stored_in_deepagents")
        can_read_files = with_tools or bool(files)
        rounds = limits.max_tool_rounds if can_read_files else 1
        definitions = session.tool_definitions if with_tools and session else []
        run = _RunContext(session, output_tokens or limits.output_tokens)
        summary = run.summary
        try:
            agent = self._agent_for(system_prompt, definitions, can_read_files)
            agent.invoke(
                {"messages": [{"role": "user", "content": user_prompt}], "files": files},
                context=run,
                config={"max_concurrency": 1, "recursion_limit": 10 * rounds + 10, "callbacks": [summary]},
            )
        except (ModelCallLimitExceededError, ToolSessionError) as exc:
            if not with_tools or not session or not session.candidate:
                raise ToolSessionError(safe_error(exc, self.model_secrets)) from None
            run.last = None
        except Exception as exc:
            if with_tools and run.attempts and not run.turns and unsupported_tools(exc):
                raise UnsupportedToolCalling from None
            raise LLMBackendError(
                f"Model request failed ({type(exc).__name__}): {safe_error(exc, self.model_secrets)}"
            ) from None

        last = run.last
        used_tools = bool(with_tools and session and session.stats.calls)
        text = last.text if last and not last.tool_calls else ""
        if not with_tools and not text.strip():
            raise ToolSessionError("The model did not return a complete IR response.")
        if with_tools and session and (session.submitted or (used_tools and not text) or last is None) and session.candidate:
            text = json.dumps(session.candidate, ensure_ascii=False, separators=(",", ":"))
        if summary.calls:
            context_events.append("deepagents_history_summarized")
        return BackendResponse(
            text=text, transport_retries=run.attempts - run.turns, model_turns=run.turns + summary.calls,
            extra_input_tokens_estimate=run.input_tokens - run.first_input + summary.input_tokens,
            output_tokens_estimate=run.generated_tokens + summary.output_tokens,
            used_tools=used_tools or run.read_virtual_file,
            input_tokens_estimate=run.first_input if run.turns else None,
            compression_calls=summary.calls, context_events=tuple(context_events),
        )


class UnsupportedToolCalling(Exception):
    """A provider rejected the tool schema before producing a candidate."""
