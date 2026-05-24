"""Shared agent invocation logic — ReAct tool-calling loop."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from dataclasses import replace

from agents.config import ModelConfig, PipelineConfig
from agents.events import (
    AgentEndEvent,
    AgentStartEvent,
    LLMCallCompletedEvent,
    LLMRequestEvent,
    LLMResponseEvent,
    ToolCallEvent,
    ToolResultEvent,
    current_agent_iteration,
    current_agent_name,
    current_cluster_id,
    emit_event,
)
from agents.token_ledger import TokenUsage, get_ledger
from isatools.models import AgentLogEntry

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"
MAX_TOOL_STEPS = 20  # safety limit on tool-calling iterations
TRUNCATE_TOOL_RESULT_CHARS = 500  # max chars per tool result after truncation


def _is_token_limit_error(exc: Exception) -> bool:
    """Check if an exception is due to input token limits (not transient rate limit)."""
    msg = str(exc).lower()
    return "rate_limit" in msg and "input token" in msg


def _truncate_messages(messages: list, max_chars: int = TRUNCATE_TOOL_RESULT_CHARS) -> list:
    """Rebuild messages with truncated tool results to reduce context size.

    Keeps the last tool result full (the LLM needs it for its next response).
    Older tool results are trimmed to max_chars.
    """
    # Find indices of tool messages (skip the last one)
    tool_indices = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    if len(tool_indices) <= 1:
        return messages  # nothing to truncate

    truncatable = tool_indices[:-1]  # keep last tool result intact
    truncated_count = 0
    new_messages = []

    for i, msg in enumerate(messages):
        if i in truncatable and len(msg.content) > max_chars:
            new_msg = ToolMessage(
                content=msg.content[:max_chars] + f"\n... [truncated from {len(msg.content)} chars]",
                tool_call_id=msg.tool_call_id,
            )
            new_messages.append(new_msg)
            truncated_count += 1
        else:
            new_messages.append(msg)

    if truncated_count:
        logger.info("Truncated %d tool results to reduce context size", truncated_count)

    return new_messages


def load_prompt(agent_name: str, **substitutions: str) -> str:
    """Load agent prompt from markdown file. Apply {{KEY}} substitutions."""
    path = PROMPTS_DIR / f"{agent_name}.md"
    content = path.read_text()
    for key, value in substitutions.items():
        content = content.replace(f"{{{{{key}}}}}", value)
    return content


def invoke_agent_loop(
    system_prompt: str,
    context_message: str,
    tools: list,
    config: PipelineConfig,
    max_steps: int = MAX_TOOL_STEPS,
) -> tuple[str, list[dict]]:
    """Run a ReAct tool-calling loop. Returns (final_text, tool_call_log).

    The loop:
    1. Invoke LLM with system + context messages
    2. If response has tool_calls, execute them and feed results back
    3. Repeat until no more tool_calls or max_steps reached
    4. Return the LLM's final text response and a log of all tool calls

    Args:
        system_prompt: the agent's system prompt
        context_message: the human message with current state context
        tools: list of LangChain tools
        config: pipeline config (for model settings)
        max_steps: max tool-calling iterations

    Returns:
        (final_response_text, tool_call_log)
    """
    model = ChatAnthropic(
        model=config.model.name,
        temperature=config.model.temperature,
    )
    model_with_tools = model.bind_tools(tools) if tools else model

    tool_map = {t.name: t for t in tools}
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=context_message),
    ]
    tool_call_log: list[dict] = []

    for step in range(max_steps):
        emit_event(LLMRequestEvent(
            step=step,
            message_count=len(messages),
            context_preview=str(messages[-1].content) if messages else "",
        ))
        try:
            response: AIMessage = model_with_tools.invoke(messages)
            get_ledger().record_from_response(response)
            get_ledger().record_llm_call()
        except Exception as exc:
            if _is_token_limit_error(exc) and len(messages) > 3:
                logger.warning(
                    "Context too large (%d messages). "
                    "Truncating tool results and retrying.",
                    len(messages),
                )
                messages = _truncate_messages(messages)
                try:
                    response = model_with_tools.invoke(messages)
                    get_ledger().record_from_response(response)
                    get_ledger().record_llm_call()
                except Exception:
                    logger.error(
                        "Still too large after truncation. "
                        "Returning partial results from %d tool calls.",
                        len(tool_call_log),
                    )
                    for msg in reversed(messages):
                        if isinstance(msg, AIMessage) and isinstance(msg.content, str) and msg.content:
                            return msg.content, tool_call_log
                    return "", tool_call_log
            else:
                raise

        messages.append(response)

        response_text = response.content if isinstance(response.content, str) else ""
        has_tools = bool(response.tool_calls)
        emit_event(LLMResponseEvent(
            text_preview=response_text,
            tool_call_count=len(response.tool_calls) if has_tools else 0,
            is_final=not has_tools,
        ))

        if not response.tool_calls:
            break

        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            logger.debug("Tool call: %s(%s)", tool_name, list(tool_args.keys()))

            get_ledger().record_tool_call()
            args_preview = json.dumps(tool_args, default=str)
            emit_event(ToolCallEvent(tool_name=tool_name, args_preview=args_preview))

            is_error = False
            if tool_name not in tool_map:
                result = json.dumps({"error": f"Unknown tool: {tool_name}"})
                is_error = True
            else:
                try:
                    result = tool_map[tool_name].invoke(tool_args)
                except Exception as e:
                    result = json.dumps({"error": str(e)})
                    is_error = True
                    logger.warning("Tool %s raised: %s", tool_name, e)

            result_str = str(result)
            emit_event(ToolResultEvent(
                tool_name=tool_name,
                result_preview=result_str,
                is_error=is_error,
            ))

            tool_call_log.append({
                "tool": tool_name,
                "args": tool_args,
                "result_preview": result_str[:200],
                "result": result_str,  # full result for post-run audit
                "is_error": is_error,
            })

            messages.append(ToolMessage(
                content=str(result),
                tool_call_id=tc["id"],
            ))

    final_text = response.content if isinstance(response.content, str) else ""
    return final_text, tool_call_log


def invoke_with_retries(
    system_prompt: str,
    context_message: str,
    tools: list,
    config: PipelineConfig,
    agent: str,
    iteration: int,
    error_type: str = "tool_exception",
    cluster_id: str | None = None,
) -> tuple[str, list[dict]]:
    """invoke_agent_loop wrapped with try_with_retries.

    On retry, bumps temperature by 0.1 per attempt to vary LLM behaviour.
    Emits LLMCallCompletedEvent with full prompt/context/response/tools for auditing.

    ``cluster_id`` is optional — when provided, the TokenLedger attributes
    this call's tokens to that cluster in addition to the per-iteration bucket.
    """
    from agents.error_handler import try_with_retries

    current_agent_name.set(agent)
    current_agent_iteration.set(iteration)
    current_cluster_id.set(cluster_id or "")
    emit_event(AgentStartEvent(agent=agent, iteration=iteration))

    # Resolve per-agent model override (falls back to global model)
    config = replace(config, model=config.model_for_agent(agent))
    base_temp = config.model.temperature

    def _vary(attempt: int) -> dict:
        new_temp = min(base_temp + 0.1 * attempt, 1.0)
        varied_config = replace(config, model=replace(config.model, temperature=new_temp))
        return {"config": varied_config}

    def _call(config: PipelineConfig = config) -> tuple[str, list[dict]]:
        return invoke_agent_loop(system_prompt, context_message, tools, config)

    ledger = get_ledger()
    before = ledger.snapshot_for(agent, iteration)
    t0 = time.time()
    try:
        result, _attempts = try_with_retries(
            fn=_call,
            error_type=error_type,
            agent=agent,
            iteration=iteration,
            context={"prompt_len": len(system_prompt), "context_len": len(context_message)},
            vary_fn=_vary,
        )
        latency = time.time() - t0
        # Emit full audit event
        final_text, tool_log = result
        after = ledger.snapshot_for(agent, iteration)
        delta = TokenUsage(
            input_tokens=after.input_tokens - before.input_tokens,
            output_tokens=after.output_tokens - before.output_tokens,
            cache_creation_tokens=after.cache_creation_tokens - before.cache_creation_tokens,
            cache_read_tokens=after.cache_read_tokens - before.cache_read_tokens,
        )
        emit_event(LLMCallCompletedEvent(
            agent=agent,
            iteration=iteration,
            model=config.model.name,
            system_prompt=system_prompt,
            context=context_message,
            response=final_text,
            tool_calls=tool_log,
            latency_s=round(latency, 2),
            step_count=len(tool_log),
            input_tokens=delta.input_tokens,
            output_tokens=delta.output_tokens,
            cache_creation_tokens=delta.cache_creation_tokens,
            cache_read_tokens=delta.cache_read_tokens,
        ))
        return result
    finally:
        emit_event(AgentEndEvent(agent=agent, iteration=iteration))


def make_log_entry(
    agent: str,
    iteration: int,
    tools_called: list[dict],
    reasoning: str,
    knowledge_changes: list[str],
    output_summary: str,
) -> AgentLogEntry:
    """Create a standardized agent log entry."""
    return AgentLogEntry(
        agent=agent,
        iteration=iteration,
        timestamp=datetime.now(timezone.utc).isoformat(),
        tools_called=tools_called,
        reasoning=reasoning,
        knowledge_changes=knowledge_changes,
        output_summary=output_summary,
    )


def parse_json_from_response(text: str) -> dict | None:
    """Try to extract JSON object from LLM response text.

    Looks for ```json ... ``` blocks first, then tries the whole text.
    Returns None if no valid JSON found.
    """
    # Try fenced JSON block
    import re
    match = re.search(r"```json\s*\n(.*?)\n\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try whole text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    return None
