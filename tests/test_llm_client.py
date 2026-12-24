"""Message translation in the LLM client (no network)."""

import pytest

from dag_agent.config import Settings
from dag_agent.llm_client import (
    LLMError,
    from_openai_response,
    make_llm_client,
    to_anthropic_messages,
    to_openai_messages,
)


def conversation():
    raw = [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}},
           {"type": "tool_use", "id": "t2", "name": "read_file", "input": {"path": "b"}}]
    return [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "raw": raw,
         "tool_calls": [{"id": "t1", "name": "read_file", "arguments": {"path": "a"}},
                        {"id": "t2", "name": "read_file", "arguments": {"path": "b"}}]},
        {"role": "tool", "tool_call_id": "t1", "name": "read_file", "content": "A", "is_error": False},
        {"role": "tool", "tool_call_id": "t2", "name": "read_file", "content": "ERROR", "is_error": True},
    ]


def test_anthropic_groups_tool_results_into_one_user_message_and_keeps_raw_blocks():
    converted = to_anthropic_messages(conversation())
    assert len(converted) == 3
    assert converted[1]["content"][0]["type"] == "tool_use"
    results = converted[2]
    assert results["role"] == "user"
    assert [block["tool_use_id"] for block in results["content"]] == ["t1", "t2"]
    assert results["content"][1]["is_error"] is True


def test_openai_uses_system_message_and_function_calls():
    converted = to_openai_messages("sys", conversation())
    assert converted[0] == {"role": "system", "content": "sys"}
    assert converted[2]["tool_calls"][0]["function"]["arguments"] == '{"path": "a"}'
    assert converted[3] == {"role": "tool", "tool_call_id": "t1", "content": "A"}


def openrouter_response(body):
    from openai.types.chat import ChatCompletion

    return ChatCompletion.construct(**body)


def test_openrouter_client_uses_openrouter_address():
    client = make_llm_client(Settings(provider="openrouter", api_key="test-key"))
    assert str(client.client.base_url) == "https://openrouter.ai/api/v1/"


def test_error_inside_a_200_response_is_raised():
    top_level = openrouter_response({"error": {"code": 429, "message": "slow down"}, "choices": None})
    with pytest.raises(LLMError, match="slow down"):
        from_openai_response(top_level)
    on_choice = openrouter_response({"choices": [{"error": {"code": 502, "message": "bad gateway"}, "message": {}}]})
    with pytest.raises(LLMError, match="bad gateway"):
        from_openai_response(on_choice)


def test_openrouter_reasoning_is_sent_back_unchanged():
    details = [{"type": "reasoning.text", "text": "thinking"}]
    message = {"role": "assistant", "content": "hi", "reasoning_details": details}
    body = {"choices": [{"message": message}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
    response = from_openai_response(openrouter_response(body))
    assert response.usage.input_tokens == 3
    sent = to_openai_messages("sys", [{"role": "assistant", "content": "hi", "tool_calls": [], "raw": response.raw}])
    assert sent[1]["reasoning_details"] == details


def test_openrouter_sends_requested_model_first_then_fallbacks():
    client = make_llm_client(Settings(provider="openrouter", api_key="test-key", model_fallbacks="b, c, d"))
    assert client.extra_request_fields("a") == {"extra_body": {"models": ["a", "b", "c"]}}
    assert client.extra_request_fields("b") == {"extra_body": {"models": ["b", "c", "d"]}}


def test_no_fallbacks_sends_no_extra_fields():
    client = make_llm_client(Settings(provider="openrouter", api_key="test-key"))
    assert client.extra_request_fields("a") == {}
