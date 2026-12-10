"""AWS Bedrock-specific utilities for the wrap_bedrock instrumentation."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from pandaprobe.client import get_client
from pandaprobe.schemas import SpanKind
from pandaprobe.tracing.context import get_current_trace
from pandaprobe.tracing.session import get_current_session_id, get_current_user_id
from pandaprobe.validation import extract_last_user_message
from pandaprobe.wrappers._base import safe_serialize

logger = logging.getLogger("pandaprobe")


# ``inferenceConfig`` keys live nested under that dict in the Converse API,
# but we promote them to span model_parameters as flat keys.  The remaining
# keys live at the top level of the call.
SAFE_BEDROCK_PARAMS: set[str] = {
    "temperature",
    "topP",
    "maxTokens",
    "stopSequences",
    "guardrailConfig",
    "additionalModelRequestFields",
    "toolConfig",
}


# ---------------------------------------------------------------------------
# Role + message normalisation
# ---------------------------------------------------------------------------


def _normalize_role(role: str) -> str:
    """Map Bedrock-Converse roles onto the canonical PandaProbe role set."""
    if role == "model":
        return "assistant"
    return role


def _flatten_content_blocks(content: Any) -> Any:
    """Reduce a list of Converse content blocks into a single string when possible.

    Converse messages have ``content`` as a list of typed blocks
    (``{"text": "..."}``, ``{"image": {...}}``, ``{"toolUse": {...}}``,
    ``{"toolResult": {...}}``, ``{"reasoningContent": {...}}``).  When every
    block is a ``{"text": ...}`` block we collapse them into a single string
    for readability; otherwise the structured list is preserved via
    :func:`safe_serialize`.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return safe_serialize(content)

    text_only: list[str] = []
    all_text = True
    for block in content:
        if isinstance(block, dict) and set(block.keys()) == {"text"} and isinstance(block["text"], str):
            text_only.append(block["text"])
        else:
            all_text = False
            break

    if all_text:
        return "".join(text_only)
    return safe_serialize(content)


def _flatten_system_blocks(system: Any) -> str | Any:
    """Flatten Converse ``system`` blocks (a list of ``{"text": "..."}`` dicts)."""
    if isinstance(system, str):
        return system
    if not isinstance(system, list):
        return safe_serialize(system)

    text_only: list[str] = []
    all_text = True
    for block in system:
        if isinstance(block, dict) and "text" in block and isinstance(block["text"], str):
            text_only.append(block["text"])
        else:
            all_text = False
            break

    if all_text:
        return "\n".join(text_only)
    return safe_serialize(system)


# Converse uses single-key blocks. Retain the AWS payload under that key.
_CONVERSE_TYPES = {
    "document": "input_file",
    "toolUse": "function_call",
    "toolResult": "function_call_output",
    "reasoningContent": "reasoning",
}


def normalize_converse_content(content: Any, direction: Literal["input", "output"]) -> Any:
    """Tag Converse blocks for traces while preserving native fields."""
    data = safe_serialize(content)
    if isinstance(data, str):
        return [{"type": "text", "text": data}]
    if not isinstance(data, list):
        return data

    parts = []
    for block in data:
        if not isinstance(block, dict) or len(block) != 1:
            parts.append(block)
            continue

        key = next(iter(block))
        if key == "text":
            parts.append({"type": "text", **block})
        elif key == "image":
            parts.append({"type": "input_image" if direction == "input" else "image", **block})
        elif key == "citationsContent":
            cited = block[key]
            generated = cited.get("content") if isinstance(cited, dict) else None
            texts = (
                [part["text"] for part in generated if isinstance(part, dict) and isinstance(part.get("text"), str)]
                if isinstance(generated, list)
                else []
            )
            if texts:
                parts.append({"type": "text", "text": "".join(texts), **block})
            else:
                parts.append({"type": key, **block})
        else:
            parts.append({"type": _CONVERSE_TYPES.get(key, key), **block})
    return parts


def _assemble_tool_use(chunks: list[Any]) -> dict[str, Any]:
    tool_use = {key: value for chunk in chunks for key, value in chunk.items()}
    arguments = [chunk["input"] for chunk in chunks if isinstance(chunk.get("input"), str)]
    if arguments:
        raw = "".join(arguments)
        try:
            tool_use["input"] = json.loads(raw)
        except ValueError:
            tool_use["input"] = raw
    return tool_use


def _assemble_image(chunks: list[Any]) -> dict[str, Any]:
    image = {key: value for chunk in chunks for key, value in chunk.items()}
    sources = [source for chunk in chunks if isinstance(source := chunk.get("source"), dict)]
    if sources:
        source = {key: value for item in sources for key, value in item.items()}
        binary = [data for item in sources if isinstance(data := item.get("bytes"), bytes)]
        if binary:
            source["bytes"] = b"".join(binary)
        image["source"] = source
    return image


def _join_adjacent_text(parts: list[Any]) -> list[Any]:
    result: list[Any] = []
    text: list[str] = []
    for part in parts:
        if isinstance(part, dict) and len(part) == 1 and isinstance(value := part.get("text"), str):
            text.append(value)
            continue
        if text:
            result.append({"text": "".join(text)})
            text.clear()
        result.append(part)
    if text:
        result.append({"text": "".join(text)})
    return result


def _merge_citation_location(previous: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any] | None:
    if not previous or not delta:
        return previous or delta
    if previous.keys() != delta.keys():
        return None
    kind = next(iter(delta))  # AWS locations are a union.
    current, fields = previous[kind], delta[kind]
    if not isinstance(current, dict) or not isinstance(fields, dict):
        return previous if previous == delta else None
    if any(key in current and current[key] != value for key, value in fields.items()):
        return None
    return {kind: {**current, **fields}}


def _assemble_citations(chunks: list[Any]) -> list[dict[str, Any]]:
    """Merge a block's citation fragments until their source or location changes."""
    citations: list[dict[str, Any]] = []
    citation: dict[str, Any] = {}
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        fields = {key: value for key, value in chunk.items() if key != "sourceContent"}
        previous_location, location = citation.get("location"), fields.get("location")
        merged_location = (
            _merge_citation_location(previous_location, location)
            if isinstance(previous_location, dict) and isinstance(location, dict)
            else location
        )
        location_changed = location is not None and merged_location is None
        source_changed = any(
            key in citation and key in fields and citation[key] != fields[key] for key in ("title", "source")
        )
        if location_changed or source_changed:
            citations.append(citation)
            citation = {}
        elif merged_location is not None:
            fields["location"] = merged_location
        citation.update(fields)
        source_content = chunk.get("sourceContent")
        if isinstance(source_content, list):
            citation.setdefault("sourceContent", []).extend(source_content)

    if citation:
        citations.append(citation)
    for citation in citations:
        if "sourceContent" in citation:
            citation["sourceContent"] = _join_adjacent_text(citation["sourceContent"])
    return citations


def assemble_converse_stream_content(content_parts: dict[int, dict[str, list[Any]]]) -> list[dict[str, Any]]:
    """Reassemble AWS start and delta events into Converse message blocks."""
    content: list[dict[str, Any]] = []
    for _, parts in sorted(content_parts.items()):
        for key, chunks in parts.items():
            if key == "text":
                if "citation" not in parts:
                    content.append({"text": "".join(chunks)})
            elif key == "citation":
                cited: dict[str, Any] = {"citations": _assemble_citations(chunks)}
                if "text" in parts:
                    cited["content"] = [{"text": "".join(parts["text"])}]
                content.append({"citationsContent": cited})
            elif key == "reasoningContent":
                reasoning = {
                    field: "".join(values)
                    for field in ("text", "signature")
                    if (values := [chunk[field] for chunk in chunks if isinstance(chunk.get(field), str)])
                }
                if reasoning:
                    content.append({"reasoningContent": {"reasoningText": reasoning}})
                redacted = [data for chunk in chunks if isinstance(data := chunk.get("redactedContent"), bytes)]
                if redacted:
                    content.append({"reasoningContent": {"redactedContent": b"".join(redacted)}})
            elif key == "toolUse":
                content.append({"toolUse": _assemble_tool_use(chunks)})
            elif key == "toolResult":
                result = {key: value for chunk in chunks if isinstance(chunk, dict) for key, value in chunk.items()}
                results = [item for chunk in chunks if isinstance(chunk, list) for item in chunk]
                if results:
                    result["content"] = _join_adjacent_text(results)
                content.append({"toolResult": result})
            elif key == "image":
                content.append({"image": _assemble_image(chunks)})
            else:
                content.extend({key: chunk} for chunk in chunks)
    return content


def normalize_converse_input(cleaned_kwargs: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Convert Converse messages and system blocks to tagged arrays."""
    messages: list[dict[str, Any]] = []

    system = cleaned_kwargs.get("system")
    if system is not None:
        messages.append({"role": "system", "content": normalize_converse_content(system, "input")})

    raw_messages = cleaned_kwargs.get("messages") or []
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = _normalize_role(msg.get("role", "user"))
            content = normalize_converse_content(msg.get("content"), "input")
            messages.append({"role": role, "content": content})

    return {"messages": messages}


def normalize_invoke_model_input(cleaned_kwargs: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Best-effort universal-schema normalisation for InvokeModel calls.

    The body shape varies per provider — Anthropic/Mistral on Bedrock use
    ``{"messages": [...]}`` (and Anthropic adds a separate ``system``), while
    Llama / Titan models use ``{"prompt": "..."}`` or ``{"inputText": "..."}``.
    This helper does a best-effort translation; unknown shapes fall through
    as a single user message holding the serialized body.
    """
    body = cleaned_kwargs.get("body")
    if body is None:
        return {"messages": []}

    parsed: Any
    if isinstance(body, (bytes, bytearray)):
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception:
            parsed = body.decode("utf-8", errors="replace")
    elif isinstance(body, str):
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = body
    else:
        parsed = body

    if isinstance(parsed, str):
        return {"messages": [{"role": "user", "content": parsed}]}

    if isinstance(parsed, dict):
        messages: list[dict[str, Any]] = []

        system = parsed.get("system")
        if system:
            messages.append({"role": "system", "content": _flatten_system_blocks(system)})

        if isinstance(parsed.get("messages"), list):
            for msg in parsed["messages"]:
                if not isinstance(msg, dict):
                    continue
                role = _normalize_role(msg.get("role", "user"))
                content = _flatten_content_blocks(msg.get("content"))
                messages.append({"role": role, "content": content})
            return {"messages": messages}

        for key in ("prompt", "inputText", "input"):
            value = parsed.get(key)
            if isinstance(value, str):
                messages.append({"role": "user", "content": value})
                return {"messages": messages}

        messages.append({"role": "user", "content": safe_serialize(parsed)})
        return {"messages": messages}

    return {"messages": [{"role": "user", "content": safe_serialize(parsed)}]}


# ---------------------------------------------------------------------------
# Parameter extraction
# ---------------------------------------------------------------------------


def extract_bedrock_params(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pull safe Converse parameters from kwargs and the nested ``inferenceConfig`` dict."""
    params: dict[str, Any] = {}

    inference_config = kwargs.get("inferenceConfig")
    if isinstance(inference_config, dict):
        for k, v in inference_config.items():
            if k in SAFE_BEDROCK_PARAMS:
                params[k] = safe_serialize(v)

    for k, v in kwargs.items():
        if k in SAFE_BEDROCK_PARAMS:
            params[k] = safe_serialize(v)

    return params


# ---------------------------------------------------------------------------
# Span entry — supports Converse and InvokeModel call shapes
# ---------------------------------------------------------------------------


def enter_bedrock_span(
    cleaned_kwargs: dict[str, Any],
    method_name: str = "bedrock-converse",
    *,
    api: str = "converse",
):
    """Open an LLM span for an AWS Bedrock API call.

    ``api`` selects the input-normalisation strategy:

    * ``"converse"`` — Converse / ConverseStream API (system + messages).
    * ``"invoke_model"`` — legacy InvokeModel API (provider-specific JSON body).
    """
    if api == "invoke_model":
        input_data = normalize_invoke_model_input(cleaned_kwargs)
    else:
        input_data = normalize_converse_input(cleaned_kwargs)

    model_params = extract_bedrock_params(cleaned_kwargs)
    model_id = cleaned_kwargs.get("modelId")
    trace_ctx = get_current_trace()

    if trace_ctx is not None:
        span_ctx = trace_ctx.span(method_name, kind=SpanKind.LLM, model=model_id)
        span_ctx.__enter__()
        span_ctx.set_input(input_data)
        if model_params:
            span_ctx.set_model_parameters(model_params)
        return span_ctx

    client = get_client()
    if client is None or not client.enabled:
        return None

    standalone = client.trace(
        method_name,
        input=extract_last_user_message(input_data),
        session_id=get_current_session_id(),
        user_id=get_current_user_id(),
    )
    standalone.__enter__()

    span_ctx = standalone.span(method_name, kind=SpanKind.LLM, model=model_id)
    span_ctx.__enter__()
    span_ctx.set_input(input_data)
    if model_params:
        span_ctx.set_model_parameters(model_params)
    span_ctx._standalone_trace = standalone  # type: ignore[attr-defined]
    return span_ctx


# ---------------------------------------------------------------------------
# Token usage mapping (Converse + InvokeModel responses)
# ---------------------------------------------------------------------------


def map_converse_usage(usage: Any) -> dict[str, int]:
    """Map Converse usage (``inputTokens`` / ``outputTokens`` / ``totalTokens``)
    onto canonical PandaProbe names.
    """
    if not isinstance(usage, dict):
        return {}
    out: dict[str, int] = {}
    prompt = usage.get("inputTokens") or 0
    completion = usage.get("outputTokens") or 0
    total = usage.get("totalTokens") or 0
    if isinstance(prompt, int) and prompt > 0:
        out["prompt_tokens"] = prompt
    if isinstance(completion, int) and completion > 0:
        out["completion_tokens"] = completion
    if isinstance(total, int) and total > 0:
        out["total_tokens"] = total
    cached = usage.get("cacheReadInputTokens") or 0
    if isinstance(cached, int) and cached > 0:
        out["cache_read_tokens"] = cached
    cache_write = usage.get("cacheWriteInputTokens") or 0
    if isinstance(cache_write, int) and cache_write > 0:
        out["cache_creation_tokens"] = cache_write
    return out


def map_invoke_model_usage(parsed_body: Any) -> dict[str, int]:
    """Best-effort token-usage extraction from an InvokeModel response body.

    Handles the most common shapes:

    * Anthropic-on-Bedrock: ``{"usage": {"input_tokens": .., "output_tokens": ..}}``
    * Mistral-on-Bedrock: ``{"usage": {"prompt_tokens": .., "completion_tokens": ..}}``
    * Amazon Titan: ``{"inputTextTokenCount": .., "results": [{"tokenCount": ..}]}``
    * Cohere: ``{"meta": {"billed_units": {"input_tokens": .., "output_tokens": ..}}}``
    """
    if not isinstance(parsed_body, dict):
        return {}

    out: dict[str, int] = {}
    usage = parsed_body.get("usage")
    if isinstance(usage, dict):
        for src, dst in (
            ("input_tokens", "prompt_tokens"),
            ("prompt_tokens", "prompt_tokens"),
            ("output_tokens", "completion_tokens"),
            ("completion_tokens", "completion_tokens"),
            ("total_tokens", "total_tokens"),
        ):
            v = usage.get(src)
            if isinstance(v, int) and v > 0:
                out.setdefault(dst, v)
        for src, dst in (
            ("cache_read_input_tokens", "cache_read_tokens"),
            ("cache_creation_input_tokens", "cache_creation_tokens"),
        ):
            v = usage.get(src)
            if isinstance(v, int) and v > 0:
                out[dst] = v
        if out:
            return out

    titan_input = parsed_body.get("inputTextTokenCount")
    if isinstance(titan_input, int) and titan_input > 0:
        out["prompt_tokens"] = titan_input
        results = parsed_body.get("results")
        if isinstance(results, list) and results:
            tc = results[0].get("tokenCount") if isinstance(results[0], dict) else None
            if isinstance(tc, int) and tc > 0:
                out["completion_tokens"] = tc
        return out

    meta = parsed_body.get("meta")
    if isinstance(meta, dict):
        billed = meta.get("billed_units")
        if isinstance(billed, dict):
            inp = billed.get("input_tokens")
            outp = billed.get("output_tokens")
            if isinstance(inp, int) and inp > 0:
                out["prompt_tokens"] = inp
            if isinstance(outp, int) and outp > 0:
                out["completion_tokens"] = outp
    return out
