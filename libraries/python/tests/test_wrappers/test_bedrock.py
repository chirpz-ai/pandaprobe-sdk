"""Tests for pandaprobe.wrappers.bedrock."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx

import pandaprobe
import pandaprobe.client as client_module
from pandaprobe.wrappers.bedrock import wrap_bedrock
from pandaprobe.wrappers.bedrock.utils import (
    extract_bedrock_params,
    map_converse_usage,
    map_invoke_model_usage,
    normalize_converse_input,
    normalize_invoke_model_input,
)


@pytest.fixture(autouse=True)
def _setup_client():
    original = client_module._global_client
    pandaprobe.init(
        api_key="sk_pp_test",
        project_name="proj",
        endpoint="http://testserver",
        flush_interval=60.0,
    )
    yield
    if client_module._global_client is not None:
        client_module._global_client.shutdown()
    client_module._global_client = original


# ---------------------------------------------------------------------------
# Utility tests
# ---------------------------------------------------------------------------


class TestBedrockUtilities:
    def test_normalize_converse_with_system_list(self):
        result = normalize_converse_input(
            {
                "system": [{"text": "Be helpful."}, {"text": "Be concise."}],
                "messages": [
                    {"role": "user", "content": [{"text": "Hello"}]},
                    {"role": "assistant", "content": [{"text": "Hi!"}]},
                ],
            }
        )
        assert result == {
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Be helpful."},
                        {"type": "text", "text": "Be concise."},
                    ],
                },
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hi!"}]},
            ]
        }

    def test_normalize_converse_no_system(self):
        result = normalize_converse_input({"messages": [{"role": "user", "content": [{"text": "Hi"}]}]})
        assert result == {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]}

    def test_normalize_converse_role_mapping(self):
        """The Converse 'model' role (rare) must be normalized to 'assistant'."""
        result = normalize_converse_input(
            {
                "messages": [
                    {"role": "user", "content": [{"text": "Hi"}]},
                    {"role": "model", "content": [{"text": "Hello"}]},
                ]
            }
        )
        assert result["messages"][1]["role"] == "assistant"

    def test_normalize_converse_multi_block_content(self):
        """Non-text-only content blocks must round-trip through safe_serialize."""
        result = normalize_converse_input(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"text": "Look at this image:"},
                            {"image": {"format": "png", "source": {"bytes": b"..."}}},
                        ],
                    }
                ]
            }
        )
        assert result["messages"][0]["content"] == [
            {"type": "text", "text": "Look at this image:"},
            {"type": "input_image", "image": {"format": "png", "source": {"bytes": "b'...'"}}},
        ]

    def test_extract_bedrock_params_flattens_inference_config(self):
        params = extract_bedrock_params(
            {
                "modelId": "anthropic.claude-3-5-haiku-20241022-v1:0",
                "messages": [{"role": "user", "content": [{"text": "Hi"}]}],
                "inferenceConfig": {
                    "temperature": 0.5,
                    "topP": 0.9,
                    "maxTokens": 200,
                    "stopSequences": ["\nHuman:"],
                },
                "toolConfig": {"tools": []},
                "secret_value": "should-not-leak",
            }
        )
        assert params == {
            "temperature": 0.5,
            "topP": 0.9,
            "maxTokens": 200,
            "stopSequences": ["\nHuman:"],
            "toolConfig": {"tools": []},
        }
        assert "modelId" not in params
        assert "messages" not in params
        assert "secret_value" not in params

    def test_map_converse_usage(self):
        assert map_converse_usage({"inputTokens": 10, "outputTokens": 20, "totalTokens": 30}) == {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        }
        assert map_converse_usage(
            {
                "inputTokens": 10,
                "outputTokens": 20,
                "totalTokens": 30,
                "cacheReadInputTokens": 5,
                "cacheWriteInputTokens": 7,
            }
        ) == {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
            "cache_read_tokens": 5,
            "cache_creation_tokens": 7,
        }

    def test_normalize_invoke_model_anthropic_body(self):
        body = json.dumps(
            {
                "system": "Be helpful.",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 100,
            }
        ).encode("utf-8")
        result = normalize_invoke_model_input({"body": body})
        assert result == {
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Hi"},
            ]
        }

    def test_normalize_invoke_model_titan_body(self):
        body = json.dumps({"inputText": "Hi", "textGenerationConfig": {"maxTokenCount": 100}}).encode()
        result = normalize_invoke_model_input({"body": body})
        assert result == {"messages": [{"role": "user", "content": "Hi"}]}

    def test_normalize_invoke_model_string_body(self):
        result = normalize_invoke_model_input({"body": "raw prompt"})
        assert result == {"messages": [{"role": "user", "content": "raw prompt"}]}

    def test_map_invoke_model_usage_anthropic(self):
        assert map_invoke_model_usage({"usage": {"input_tokens": 10, "output_tokens": 20}}) == {
            "prompt_tokens": 10,
            "completion_tokens": 20,
        }

    def test_map_invoke_model_usage_titan(self):
        assert map_invoke_model_usage({"inputTextTokenCount": 5, "results": [{"tokenCount": 7}]}) == {
            "prompt_tokens": 5,
            "completion_tokens": 7,
        }


# ---------------------------------------------------------------------------
# Mock client helpers
# ---------------------------------------------------------------------------


def _make_converse_response(text: str = "Hello from Claude!") -> dict:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": text}],
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 12, "outputTokens": 18, "totalTokens": 30},
        "metrics": {"latencyMs": 123},
    }


def _make_mock_bedrock_client(*, converse_return: dict | None = None):
    converse_fn = MagicMock(return_value=converse_return or _make_converse_response())
    converse_stream_fn = MagicMock()
    invoke_model_fn = MagicMock()
    invoke_model_stream_fn = MagicMock()
    client = SimpleNamespace(
        converse=converse_fn,
        converse_stream=converse_stream_fn,
        invoke_model=invoke_model_fn,
        invoke_model_with_response_stream=invoke_model_stream_fn,
    )
    return client, converse_fn, converse_stream_fn, invoke_model_fn, invoke_model_stream_fn


# ---------------------------------------------------------------------------
# Sync Converse blocking
# ---------------------------------------------------------------------------


class TestConverseBlocking:
    @respx.mock
    def test_sync_converse(self):
        route = respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))
        native = _make_converse_response()
        image = {"format": "png", "source": {"s3Location": {"uri": "s3://example/image.png"}}}
        reasoning = {"reasoningText": {"text": "Consider the image.", "signature": "proof"}}
        cited = {"content": [{"text": "The source agrees."}], "citations": [{"title": "Source"}]}
        native["output"]["message"]["content"].extend(
            [{"image": image}, {"reasoningContent": reasoning}, {"citationsContent": cited}]
        )
        client, converse_fn, *_ = _make_mock_bedrock_client(converse_return=native)
        wrap_bedrock(client)

        with pandaprobe.start_trace("converse-normalization"):
            response = client.converse(
                modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
                system=[{"text": "Be helpful."}],
                messages=[{"role": "user", "content": [{"text": "Hi"}]}],
                inferenceConfig={"temperature": 0.5, "maxTokens": 100},
            )

        converse_fn.assert_called_once()
        assert response is native
        assert response["output"]["message"]["content"][0] == {"text": "Hello from Claude!"}
        pandaprobe.flush()
        trace = json.loads(route.calls.last.request.content)
        assert trace["spans"][0]["output"]["messages"][0]["content"] == [
            {"type": "text", "text": "Hello from Claude!"},
            {"type": "image", "image": image},
            {"type": "reasoning", "reasoningContent": reasoning},
            {"type": "text", "text": "The source agrees.", "citationsContent": cited},
        ]

    @respx.mock
    def test_returns_same_instance(self):
        client, *_ = _make_mock_bedrock_client()
        assert wrap_bedrock(client) is client

    @respx.mock
    def test_error_propagates(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))
        client, converse_fn, *_ = _make_mock_bedrock_client()
        converse_fn.side_effect = RuntimeError("AWS error")
        wrap_bedrock(client)

        with pytest.raises(RuntimeError, match="AWS error"):
            client.converse(
                modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
                messages=[{"role": "user", "content": [{"text": "Hi"}]}],
            )


# ---------------------------------------------------------------------------
# Sync Converse streaming
# ---------------------------------------------------------------------------


class TestConverseStreaming:
    @respx.mock
    def test_sync_streaming_reduction_and_dict_passthrough(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        events = [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"delta": {"text": "Hel"}, "contentBlockIndex": 0}},
            {"contentBlockDelta": {"delta": {"text": "lo!"}, "contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}}},
        ]

        stream_response = {
            "stream": iter(events),
            "ResponseMetadata": {"RequestId": "abc"},
        }

        client, _, converse_stream_fn, *_ = _make_mock_bedrock_client()
        converse_stream_fn.return_value = stream_response
        wrap_bedrock(client)

        response = client.converse_stream(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        )

        assert isinstance(response, dict)
        assert "stream" in response
        assert "ResponseMetadata" in response

        collected = list(response["stream"])
        assert len(collected) == 5


class TestConverseBlockingFinalizeDefensiveness:
    @respx.mock
    def test_close_failure_does_not_steal_user_response(self, monkeypatch):
        """Regression: ``close_llm_span`` raising during blocking finalize
        must not propagate into the wrapper's outer ``except`` block — the
        user's successful API response must still be returned.

        Pre-fix: a close-failure would propagate, the outer
        ``except Exception`` would catch it, call ``error_llm_span`` on an
        already-partially-closed span, and then re-raise — so the caller
        would see a tracing exception instead of their valid Bedrock
        response.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        from pandaprobe.wrappers.bedrock import wrapper as bedrock_wrapper

        error_calls: list[BaseException] = []
        monkeypatch.setattr(
            bedrock_wrapper,
            "close_llm_span",
            lambda ctx: (_ for _ in ()).throw(RuntimeError("close-blew-up")),
        )
        monkeypatch.setattr(bedrock_wrapper, "error_llm_span", lambda ctx, exc: error_calls.append(exc))

        expected = _make_converse_response()
        client, _, _, _, _ = _make_mock_bedrock_client(converse_return=expected)
        wrap_bedrock(client)

        # Must not raise — the caller's success path must survive a tracing
        # close failure intact.
        result = client.converse(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        )
        assert result is expected
        assert error_calls == [], (
            "tracing close-failure was incorrectly routed to error_llm_span — "
            "the wrapper's outer except clause caught a telemetry exception"
        )


# ---------------------------------------------------------------------------
# InvokeModel (Anthropic-on-Bedrock and Titan body shapes)
# ---------------------------------------------------------------------------


class _FakeStreamingBody:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, *args, **kwargs) -> bytes:
        return self._buf.read(*args, **kwargs)


class TestInvokeModelBlocking:
    @respx.mock
    def test_anthropic_on_bedrock_body(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        body = json.dumps(
            {
                "id": "msg_abc",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello!"}],
                "model": "claude-3-5-haiku-20241022",
                "usage": {"input_tokens": 12, "output_tokens": 18},
            }
        ).encode()

        response = {
            "body": _FakeStreamingBody(body),
            "contentType": "application/json",
        }

        client, _, _, invoke_fn, _ = _make_mock_bedrock_client()
        invoke_fn.return_value = response
        wrap_bedrock(client)

        result = client.invoke_model(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            body=json.dumps(
                {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 100,
                    "messages": [{"role": "user", "content": "Hi"}],
                }
            ).encode(),
        )
        assert result is response
        invoke_fn.assert_called_once()

    @respx.mock
    def test_response_body_remains_readable_by_user_code(self):
        """Regression: wrapper must not exhaust the StreamingBody.

        Botocore's StreamingBody is a one-shot stream. The wrapper reads it to
        populate the LLM span; if it doesn't restore a re-readable body, user
        code calling ``response["body"].read()`` (the documented pattern) gets
        empty bytes and silently loses the entire response.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        body = json.dumps(
            {
                "id": "msg_xyz",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Bytes preserved"}],
                "model": "claude-3-5-haiku-20241022",
                "usage": {"input_tokens": 1, "output_tokens": 2},
            }
        ).encode()

        response = {"body": _FakeStreamingBody(body), "contentType": "application/json"}

        client, _, _, invoke_fn, _ = _make_mock_bedrock_client()
        invoke_fn.return_value = response
        wrap_bedrock(client)

        result = client.invoke_model(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            body=json.dumps(
                {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 50,
                    "messages": [{"role": "user", "content": "Hi"}],
                }
            ).encode(),
        )

        # User code should still be able to read the body in full — the wrapper
        # must have rewound / replaced it after consuming the stream internally.
        raw = result["body"].read()
        assert raw == body, "wrapper consumed the response body — user code would lose the response"
        parsed = json.loads(raw)
        assert parsed["content"][0]["text"] == "Bytes preserved"

    @respx.mock
    def test_titan_body(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        body = json.dumps(
            {
                "inputTextTokenCount": 7,
                "results": [
                    {
                        "tokenCount": 12,
                        "outputText": "Hello from Titan",
                        "completionReason": "FINISH",
                    }
                ],
            }
        ).encode()

        response = {
            "body": _FakeStreamingBody(body),
            "contentType": "application/json",
        }

        client, _, _, invoke_fn, _ = _make_mock_bedrock_client()
        invoke_fn.return_value = response
        wrap_bedrock(client)

        result = client.invoke_model(
            modelId="amazon.titan-text-express-v1",
            body=json.dumps({"inputText": "Hi", "textGenerationConfig": {"maxTokenCount": 100}}).encode(),
        )
        assert result is response


class TestInvokeModelBlockingFinalizeDefensiveness:
    @respx.mock
    def test_close_failure_does_not_steal_user_response(self, monkeypatch):
        """Regression: same close-failure-must-not-steal-response contract as
        the Converse blocking path, applied to InvokeModel.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        from pandaprobe.wrappers.bedrock import wrapper as bedrock_wrapper

        error_calls: list[BaseException] = []
        monkeypatch.setattr(
            bedrock_wrapper,
            "close_llm_span",
            lambda ctx: (_ for _ in ()).throw(RuntimeError("close-blew-up")),
        )
        monkeypatch.setattr(bedrock_wrapper, "error_llm_span", lambda ctx, exc: error_calls.append(exc))

        body = json.dumps({"content": [{"type": "text", "text": "ok"}]}).encode()
        invoke_resp = {"body": _FakeStreamingBody(body), "contentType": "application/json"}

        client, _, _, invoke_fn, _ = _make_mock_bedrock_client()
        invoke_fn.return_value = invoke_resp
        wrap_bedrock(client)

        result = client.invoke_model(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            body=b'{"messages":[]}',
        )
        assert result is invoke_resp
        assert error_calls == []


# ---------------------------------------------------------------------------
# Streaming reasoning + error paths
# ---------------------------------------------------------------------------


class TestConverseExtraEvents:
    @respx.mock
    def test_streaming_reasoning_extracted_to_metadata(self):
        route = respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        events = [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"delta": {"reasoningContent": {"text": "Thinking..."}}}},
            {"contentBlockDelta": {"delta": {"text": "Answer"}}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7}}},
        ]
        client, _, converse_stream_fn, *_ = _make_mock_bedrock_client()
        converse_stream_fn.return_value = {"stream": iter(events)}
        wrap_bedrock(client)

        with pandaprobe.start_trace("converse-stream-normalization"):
            resp = client.converse_stream(
                modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
                messages=[{"role": "user", "content": [{"text": "Hi"}]}],
            )
            assert list(resp["stream"]) == events
        pandaprobe.flush()
        trace = json.loads(route.calls.last.request.content)
        assert trace["spans"][0]["output"]["messages"][0]["content"] == [
            {"type": "reasoning", "reasoningContent": {"reasoningText": {"text": "Thinking..."}}},
            {"type": "text", "text": "Answer"},
        ]
        assert trace["spans"][0]["metadata"]["reasoning_summary"] == "Thinking..."

    @respx.mock
    def test_streaming_preserves_content_blocks(self):
        route = respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        def start(index, **block):
            return {"contentBlockStart": {"contentBlockIndex": index, "start": block}}

        def delta(index, **block):
            return {"contentBlockDelta": {"contentBlockIndex": index, "delta": block}}

        image_bytes = b"\x89PNG"
        redacted_bytes = b"\x00\xff"
        citation = {
            "title": "Source",
            "source": "source-1",
            "location": {"documentChar": {"documentIndex": 0, "start": 10, "end": 24}},
            "sourceContent": [{"text": "Evidence here."}],
        }
        second_citation = {
            "title": "Source",
            "source": "source-1",
            "location": {"documentChar": {"documentIndex": 0, "start": 30, "end": 36}},
            "sourceContent": [{"text": "More."}],
        }
        third_citation = {"title": "Another source", "source": "source-2", "sourceContent": [{"text": "Other."}]}
        events = [
            {"messageStart": {"role": "assistant"}},
            delta(0, reasoningContent={"text": "Think"}),
            delta(0, reasoningContent={"text": " it through."}),
            delta(0, reasoningContent={"signature": "signed"}),
            delta(1, reasoningContent={"redactedContent": redacted_bytes[:1]}),
            delta(1, reasoningContent={"redactedContent": redacted_bytes[1:]}),
            delta(2, text="The "),
            delta(2, citation={"title": "Source", "location": {"documentChar": {"documentIndex": 0, "start": 10}}}),
            delta(2, citation={"sourceContent": [{"text": "Evidence "}]}),
            delta(
                2,
                citation={
                    "source": "source-1",
                    "location": {"documentChar": {"end": 24}},
                    "sourceContent": [{"text": "here."}],
                },
            ),
            delta(2, citation=second_citation),
            delta(2, citation=third_citation),
            delta(2, text="answer."),
            start(3, toolUse={"toolUseId": "call-1", "name": "lookup"}),
            delta(3, toolUse={"input": '{"id":'}),
            delta(3, toolUse={"input": "7}"}),
            start(4, toolResult={"toolUseId": "call-1", "status": "error", "type": "server_tool_result"}),
            delta(4, toolResult=[{"text": "Fai"}, {"text": "led"}]),
            delta(4, toolResult=[{"text": "."}, {"json": {"detail": "not found"}}, {"text": "Check"}]),
            delta(4, toolResult=[{"text": " ID."}]),
            start(5, image={"format": "png"}),
            delta(5, image={"source": {"bytes": image_bytes[:2]}}),
            delta(5, image={"source": {"bytes": image_bytes[2:]}}),
            start(6, toolUse={"toolUseId": "call-2", "name": "lookup"}),
            delta(6, toolUse={"input": '{"id":'}),
        ]
        client, _, converse_stream_fn, *_ = _make_mock_bedrock_client()
        converse_stream_fn.return_value = {"stream": iter(events)}
        wrap_bedrock(client)

        with pandaprobe.start_trace("converse-stream-blocks"):
            output = client.converse_stream(
                modelId="test-model", messages=[{"role": "user", "content": [{"text": "Hi"}]}]
            )
            assert all(actual is original for actual, original in zip(output["stream"], events, strict=True))
        pandaprobe.flush()
        trace = json.loads(route.calls.last.request.content)
        content = trace["spans"][0]["output"]["messages"][0]["content"]
        assert content == [
            {
                "type": "reasoning",
                "reasoningContent": {"reasoningText": {"text": "Think it through.", "signature": "signed"}},
            },
            {"type": "reasoning", "reasoningContent": {"redactedContent": repr(redacted_bytes)}},
            {
                "type": "text",
                "text": "The answer.",
                "citationsContent": {
                    "content": [{"text": "The answer."}],
                    "citations": [citation, second_citation, third_citation],
                },
            },
            {"type": "function_call", "toolUse": {"toolUseId": "call-1", "name": "lookup", "input": {"id": 7}}},
            {
                "type": "function_call_output",
                "toolResult": {
                    "toolUseId": "call-1",
                    "status": "error",
                    "type": "server_tool_result",
                    "content": [{"text": "Failed."}, {"json": {"detail": "not found"}}, {"text": "Check ID."}],
                },
            },
            {"type": "image", "image": {"format": "png", "source": {"bytes": repr(image_bytes)}}},
            {"type": "function_call", "toolUse": {"toolUseId": "call-2", "name": "lookup", "input": '{"id":'}},
        ]
        assert trace["spans"][0]["metadata"]["reasoning_summary"] == "Think it through."

    @respx.mock
    def test_converse_stream_error_propagates(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))
        client, _, converse_stream_fn, *_ = _make_mock_bedrock_client()
        converse_stream_fn.side_effect = RuntimeError("aws-stream-down")
        wrap_bedrock(client)

        with pytest.raises(RuntimeError, match="aws-stream-down"):
            client.converse_stream(
                modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
                messages=[{"role": "user", "content": [{"text": "Hi"}]}],
            )

    @respx.mock
    def test_sync_converse_stream_finalizes_on_mid_iteration_error(self, monkeypatch):
        """Regression: a non-StopIteration error mid-stream must finalize the
        span as an error, not leak it.

        Without the fix, the wrapper's ``__next__`` only finalized on
        ``StopIteration`` — any other exception propagated past the wrapper
        without ever closing the LLM span.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        from pandaprobe.wrappers.bedrock import wrapper as bedrock_wrapper

        error_calls: list[BaseException] = []

        def _capture_error(span_ctx, exc):
            error_calls.append(exc)

        monkeypatch.setattr(bedrock_wrapper, "error_llm_span", _capture_error)

        def _exploding_stream():
            yield {"contentBlockDelta": {"delta": {"text": "partial"}}}
            raise RuntimeError("network-blip")

        client, _, converse_stream_fn, *_ = _make_mock_bedrock_client()
        converse_stream_fn.return_value = {"stream": _exploding_stream()}
        wrap_bedrock(client)

        resp = client.converse_stream(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        )

        with pytest.raises(RuntimeError, match="network-blip"):
            list(resp["stream"])

        assert len(error_calls) == 1, "span was not finalized as error on mid-stream failure"
        assert isinstance(error_calls[0], RuntimeError)
        assert "network-blip" in str(error_calls[0])

    @respx.mock
    def test_sync_converse_stream_finalizes_on_with_block_exit(self, monkeypatch):
        """Regression: ``with`` block exit must finalize the span — covers the
        new ``__enter__`` / ``__exit__`` safety net mirroring the base
        ``SyncStreamReducer`` API.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        from pandaprobe.wrappers.bedrock import wrapper as bedrock_wrapper

        close_calls: list[Any] = []
        monkeypatch.setattr(bedrock_wrapper, "close_llm_span", lambda ctx: close_calls.append(ctx))

        events = [
            {"contentBlockDelta": {"delta": {"text": "Hi"}}},
            {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}},
        ]

        client, _, converse_stream_fn, *_ = _make_mock_bedrock_client()
        converse_stream_fn.return_value = {"stream": iter(events)}
        wrap_bedrock(client)

        resp = client.converse_stream(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        )

        with resp["stream"] as stream:
            collected = [event for event in stream]

        assert len(collected) == 2
        assert len(close_calls) == 1, "span was not closed on with-block exit"

    @respx.mock
    def test_sync_converse_stream_swallows_telemetry_failures(self, monkeypatch):
        """Regression: telemetry failures inside ``_finalize`` must be swallowed.

        A bad ``error_llm_span`` (e.g. corrupted span context, transport
        failure during ``span.__exit__``) would otherwise propagate through
        ``__next__`` and replace the user's real exception with a confusing
        internal error.  The base ``SyncStreamReducer`` contract guards
        against this; the Bedrock mixin must too.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        from pandaprobe.wrappers.bedrock import wrapper as bedrock_wrapper

        def _broken_error_llm_span(span_ctx, exc):
            raise RuntimeError("tracing-internal-fail")

        monkeypatch.setattr(bedrock_wrapper, "error_llm_span", _broken_error_llm_span)

        def _exploding_stream():
            yield {"contentBlockDelta": {"delta": {"text": "partial"}}}
            raise RuntimeError("user-facing-error")

        client, _, converse_stream_fn, *_ = _make_mock_bedrock_client()
        converse_stream_fn.return_value = {"stream": _exploding_stream()}
        wrap_bedrock(client)

        resp = client.converse_stream(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        )

        # The user must see their original RuntimeError, NOT the internal one.
        with pytest.raises(RuntimeError, match="user-facing-error"):
            list(resp["stream"])

    @respx.mock
    def test_sync_converse_stream_swallows_close_failures(self, monkeypatch):
        """Regression: ``close_llm_span`` failures on the success path must
        also be swallowed — a transport teardown error during normal stream
        completion shouldn't surface as an iteration exception.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        from pandaprobe.wrappers.bedrock import wrapper as bedrock_wrapper

        def _broken_close(span_ctx):
            raise RuntimeError("close-blew-up")

        monkeypatch.setattr(bedrock_wrapper, "close_llm_span", _broken_close)

        events = [
            {"contentBlockDelta": {"delta": {"text": "Hi"}}},
            {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}},
        ]

        client, _, converse_stream_fn, *_ = _make_mock_bedrock_client()
        converse_stream_fn.return_value = {"stream": iter(events)}
        wrap_bedrock(client)

        resp = client.converse_stream(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        )

        # Normal iteration must complete cleanly even though close_llm_span raises.
        collected = list(resp["stream"])
        assert len(collected) == 2

    @respx.mock
    def test_sync_invoke_model_stream_finalizes_on_mid_iteration_error(self, monkeypatch):
        """Regression: same span-leak fix for the InvokeModel streaming path."""
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        from pandaprobe.wrappers.bedrock import wrapper as bedrock_wrapper

        error_calls: list[BaseException] = []
        monkeypatch.setattr(
            bedrock_wrapper,
            "error_llm_span",
            lambda span_ctx, exc: error_calls.append(exc),
        )

        def _exploding_stream():
            yield {"chunk": {"bytes": b'{"completion":"partial"}'}}
            raise RuntimeError("invoke-stream-down")

        client, _, _, _, invoke_stream_fn = _make_mock_bedrock_client()
        invoke_stream_fn.return_value = {"body": _exploding_stream(), "contentType": "application/json"}
        wrap_bedrock(client)

        resp = client.invoke_model_with_response_stream(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            body=b'{"messages":[]}',
        )

        with pytest.raises(RuntimeError, match="invoke-stream-down"):
            list(resp["body"])

        assert len(error_calls) == 1
        assert isinstance(error_calls[0], RuntimeError)

    @respx.mock
    def test_invoke_model_error_propagates(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))
        client, _, _, invoke_fn, _ = _make_mock_bedrock_client()
        invoke_fn.side_effect = RuntimeError("invoke-down")
        wrap_bedrock(client)

        with pytest.raises(RuntimeError, match="invoke-down"):
            client.invoke_model(
                modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
                body=b"{}",
            )


class TestInvokeModelStreaming:
    @respx.mock
    def test_invoke_model_stream_sync_passthrough(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        events = [{"chunk": {"bytes": b"Hel"}}, {"chunk": {"bytes": b"lo!"}}]
        response = {"body": iter(events), "contentType": "application/json"}

        client, _, _, _, invoke_stream_fn = _make_mock_bedrock_client()
        invoke_stream_fn.return_value = response
        wrap_bedrock(client)

        result = client.invoke_model_with_response_stream(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            body=b'{"messages":[{"role":"user","content":"Hi"}]}',
        )
        assert isinstance(result, dict)
        collected = list(result["body"])
        assert len(collected) == 2


# ---------------------------------------------------------------------------
# Async Converse / async streaming via aioboto3-shaped mock
# ---------------------------------------------------------------------------


class TestAsyncBedrock:
    @respx.mock
    async def test_async_converse(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        client = SimpleNamespace(
            converse=AsyncMock(return_value=_make_converse_response()),
            converse_stream=AsyncMock(),
            invoke_model=AsyncMock(),
            invoke_model_with_response_stream=AsyncMock(),
        )
        wrap_bedrock(client)

        response = await client.converse(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hi"}]}],
            inferenceConfig={"temperature": 0.5, "maxTokens": 100},
        )
        assert response["output"]["message"]["content"][0]["text"] == "Hello from Claude!"

    @respx.mock
    async def test_async_invoke_model(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        body = json.dumps({"content": [{"type": "text", "text": "Hi!"}]}).encode()
        invoke_resp = {"body": _FakeStreamingBody(body), "contentType": "application/json"}

        client = SimpleNamespace(
            converse=AsyncMock(),
            converse_stream=AsyncMock(),
            invoke_model=AsyncMock(return_value=invoke_resp),
            invoke_model_with_response_stream=AsyncMock(),
        )
        wrap_bedrock(client)

        result = await client.invoke_model(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            body=b'{"messages":[]}',
        )
        assert result is invoke_resp

    @respx.mock
    async def test_async_converse_stream_finalizes_on_mid_iteration_error(self, monkeypatch):
        """Regression: async Converse streaming must finalize the span on a
        mid-iteration exception, not just on StopAsyncIteration.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        from pandaprobe.wrappers.bedrock import wrapper as bedrock_wrapper

        error_calls: list[BaseException] = []
        monkeypatch.setattr(
            bedrock_wrapper,
            "error_llm_span",
            lambda span_ctx, exc: error_calls.append(exc),
        )

        async def _exploding_aiter():
            yield {"contentBlockDelta": {"delta": {"text": "partial"}}}
            raise RuntimeError("async-stream-down")

        stream_resp = {"stream": _exploding_aiter(), "ResponseMetadata": {}}
        client = SimpleNamespace(
            converse=AsyncMock(),
            converse_stream=AsyncMock(return_value=stream_resp),
            invoke_model=AsyncMock(),
            invoke_model_with_response_stream=AsyncMock(),
        )
        wrap_bedrock(client)

        resp = await client.converse_stream(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        )

        with pytest.raises(RuntimeError, match="async-stream-down"):
            async for _ in resp["stream"]:
                pass

        assert len(error_calls) == 1
        assert isinstance(error_calls[0], RuntimeError)

    @respx.mock
    async def test_async_invoke_model_aioboto3_body_remains_readable(self):
        """Regression: the async InvokeModel wrapper must await aioboto3's
        coroutine ``StreamingBody.read`` (not call it sync) and must rewind
        the body so user code can still consume it.

        Modeled after aioboto3's real shape, where ``read`` is an ``async def``
        method on the StreamingBody.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        class _AsyncStreamingBody:
            def __init__(self, payload: bytes) -> None:
                self._buf = io.BytesIO(payload)

            async def read(self, *args, **kwargs) -> bytes:
                return self._buf.read(*args, **kwargs)

        body = json.dumps(
            {
                "id": "msg_async",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Async bytes preserved"}],
                "model": "claude-3-5-haiku-20241022",
                "usage": {"input_tokens": 3, "output_tokens": 5},
            }
        ).encode()

        invoke_resp = {"body": _AsyncStreamingBody(body), "contentType": "application/json"}

        client = SimpleNamespace(
            converse=AsyncMock(),
            converse_stream=AsyncMock(),
            invoke_model=AsyncMock(return_value=invoke_resp),
            invoke_model_with_response_stream=AsyncMock(),
        )
        wrap_bedrock(client)

        result = await client.invoke_model(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            body=b'{"messages":[]}',
        )

        # Real aioboto3 user code does ``await response["body"].read()``.
        # Replacing the body with a sync wrapper would make this raise
        # ``TypeError: object bytes can't be used in 'await' expression``
        # because awaiting plain bytes is illegal — so the rewound body
        # MUST expose an awaitable ``read``.
        raw = await result["body"].read()
        assert isinstance(raw, bytes)
        assert raw == body, "async wrapper consumed the body — user code would lose the response"
        parsed = json.loads(raw)
        assert parsed["content"][0]["text"] == "Async bytes preserved"

    @respx.mock
    async def test_async_invoke_model_rewound_body_supports_async_iter_and_cm(self):
        """Regression: the rewound aioboto3 body must support the full async
        surface (``async with``, ``async for``), not just ``await read()``.
        """
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        class _AsyncStreamingBody:
            def __init__(self, payload: bytes) -> None:
                self._buf = io.BytesIO(payload)

            async def read(self, *args, **kwargs) -> bytes:
                return self._buf.read(*args, **kwargs)

        body = json.dumps({"content": [{"type": "text", "text": "iter ok"}]}).encode()
        invoke_resp = {"body": _AsyncStreamingBody(body), "contentType": "application/json"}

        client = SimpleNamespace(
            converse=AsyncMock(),
            converse_stream=AsyncMock(),
            invoke_model=AsyncMock(return_value=invoke_resp),
            invoke_model_with_response_stream=AsyncMock(),
        )
        wrap_bedrock(client)

        result = await client.invoke_model(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            body=b'{"messages":[]}',
        )

        async with result["body"] as stream:
            collected = bytearray()
            async for chunk in stream:
                assert isinstance(chunk, bytes)
                collected.extend(chunk)

        assert bytes(collected) == body

    @respx.mock
    async def test_async_converse_stream(self):
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        async def _aiter(items):
            for it in items:
                yield it

        events = [
            {"contentBlockDelta": {"delta": {"text": "Hel"}}},
            {"contentBlockDelta": {"delta": {"text": "lo"}}},
            {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 2, "totalTokens": 3}}},
        ]
        stream_resp = {"stream": _aiter(events), "ResponseMetadata": {}}

        client = SimpleNamespace(
            converse=AsyncMock(),
            converse_stream=AsyncMock(return_value=stream_resp),
            invoke_model=AsyncMock(),
            invoke_model_with_response_stream=AsyncMock(),
        )
        wrap_bedrock(client)

        result = await client.converse_stream(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hi"}]}],
        )
        collected = []
        async for ev in result["stream"]:
            collected.append(ev)
        assert len(collected) == 3


# ---------------------------------------------------------------------------
# Schema compliance — gates the universal-trace contract
# ---------------------------------------------------------------------------


class TestSchemaCompliance:
    @respx.mock
    def test_universal_schema_input_and_output(self, monkeypatch):
        """span.set_input / set_output must use the universal {messages: [...]} shape."""
        respx.post("http://testserver/traces").mock(return_value=httpx.Response(202, json={}))

        from pandaprobe.tracing.span import SpanContext

        calls: dict[str, object] = {}
        original_set_input = SpanContext.set_input
        original_set_output = SpanContext.set_output
        original_set_model = SpanContext.set_model
        original_set_token_usage = SpanContext.set_token_usage

        def _set_input(self, data):
            calls["input"] = data
            return original_set_input(self, data)

        def _set_output(self, data):
            calls["output"] = data
            return original_set_output(self, data)

        def _set_model(self, model):
            calls["model"] = model
            return original_set_model(self, model)

        def _set_token_usage(self, **kwargs):
            calls["usage"] = kwargs
            return original_set_token_usage(self, **kwargs)

        monkeypatch.setattr(SpanContext, "set_input", _set_input)
        monkeypatch.setattr(SpanContext, "set_output", _set_output)
        monkeypatch.setattr(SpanContext, "set_model", _set_model)
        monkeypatch.setattr(SpanContext, "set_token_usage", _set_token_usage)

        client, *_ = _make_mock_bedrock_client()
        wrap_bedrock(client)
        client.converse(
            modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
            system=[{"text": "Be terse."}],
            messages=[{"role": "user", "content": [{"text": "Bonjour"}]}],
            inferenceConfig={"temperature": 0.5, "maxTokens": 50},
        )

        assert calls["input"] == {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "Be terse."}]},
                {"role": "user", "content": [{"type": "text", "text": "Bonjour"}]},
            ]
        }
        assert calls["output"] == {
            "messages": [{"role": "assistant", "content": [{"type": "text", "text": "Hello from Claude!"}]}]
        }
        assert calls["model"] == "anthropic.claude-3-5-haiku-20241022-v1:0"
        assert calls["usage"] == {
            "prompt_tokens": 12,
            "completion_tokens": 18,
            "total_tokens": 30,
        }
