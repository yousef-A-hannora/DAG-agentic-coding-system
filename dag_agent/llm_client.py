"""One small LLM wrapper: `await client.complete(model, system, messages, tools)`.

Messages use a provider-neutral shape:
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [ToolCall dicts], "raw": <provider blocks>}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str, "is_error": bool}

Tools use a neutral shape: {"name", "description", "parameters": <JSON schema>}.
The provider is chosen by LLM_PROVIDER in .env: "anthropic" (default), "openai"
or "openrouter" (OpenAI-compatible API, has free models).
"""

import json

from dag_agent.config import Settings
from dag_agent.models import LLMResponse, ToolCall, TokenUsage

MAX_OUTPUT_TOKENS = 32000
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Free models are rate limited per minute, so wait and retry more often than the SDK default (2).
OPENROUTER_MAX_RETRIES = 6
OPENROUTER_MAX_MODELS = 3  # the requested model plus fallbacks


class LLMError(Exception):
    pass


def make_llm_client(settings: Settings):
    if not settings.has_api_key():
        raise LLMError("LLM_API_KEY is empty. Copy .env.example to .env and set your key.")
    if settings.provider == "anthropic":
        return AnthropicClient(settings.api_key.get_secret_value())
    if settings.provider == "openai":
        return OpenAIClient(settings.api_key.get_secret_value())
    if settings.provider == "openrouter":
        return OpenRouterClient(settings.api_key.get_secret_value(), settings.fallback_models())
    raise LLMError(f"unknown LLM_PROVIDER {settings.provider!r} (use 'anthropic', 'openai' or 'openrouter')")


# ---------------------------------------------------------------- Anthropic


class AnthropicClient:
    def __init__(self, api_key: str):
        import anthropic

        self.client = anthropic.AsyncAnthropic(api_key=api_key)

    async def complete(self, model: str, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        request = {
            "model": model,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "system": system,
            "messages": to_anthropic_messages(messages),
        }
        if len(tools) > 0:
            request["tools"] = to_anthropic_tools(tools)
        # Streaming avoids HTTP timeouts on long outputs (whole files in tool inputs).
        async with self.client.messages.stream(**request) as stream:
            message = await stream.get_final_message()
        return from_anthropic_message(message)


def to_anthropic_tools(tools: list[dict]) -> list[dict]:
    converted = []
    for tool in tools:
        converted.append({
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["parameters"],
        })
    return converted


def to_anthropic_messages(messages: list[dict]) -> list[dict]:
    converted = []
    pending_results = []
    for message in messages:
        if message["role"] == "tool":
            pending_results.append({
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": message["content"],
                "is_error": message.get("is_error", False),
            })
            continue
        if len(pending_results) > 0:
            # All results of one assistant turn go back in a single user message.
            converted.append({"role": "user", "content": pending_results})
            pending_results = []
        if message["role"] == "assistant" and message.get("raw") is not None:
            # Pass content blocks back unchanged (keeps thinking and tool_use blocks intact).
            converted.append({"role": "assistant", "content": message["raw"]})
        else:
            converted.append({"role": message["role"], "content": message["content"]})
    if len(pending_results) > 0:
        converted.append({"role": "user", "content": pending_results})
    return converted


def from_anthropic_message(message) -> LLMResponse:
    if message.stop_reason == "refusal":
        raise LLMError("the model declined this request (stop_reason=refusal)")
    text_parts = []
    tool_calls = []
    raw_blocks = []
    for block in message.content:
        raw_blocks.append(block.model_dump(exclude_none=True))
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
    if message.stop_reason == "max_tokens" and len(tool_calls) == 0:
        text_parts.append("\n[output cut off at max_tokens]")
    usage = TokenUsage(input_tokens=message.usage.input_tokens, output_tokens=message.usage.output_tokens)
    return LLMResponse(text="".join(text_parts), tool_calls=tool_calls, usage=usage, raw=raw_blocks)


# ---------------------------------------------------------------- OpenAI


class OpenAIClient:
    def __init__(self, api_key: str):
        import openai

        self.client = openai.AsyncOpenAI(api_key=api_key)

    async def complete(self, model: str, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        request = {"model": model, "messages": to_openai_messages(system, messages)}
        request.update(self.extra_request_fields(model))
        if len(tools) > 0:
            request["tools"] = to_openai_tools(tools)
        response = await self.client.chat.completions.create(**request)
        return from_openai_response(response)

    def extra_request_fields(self, model: str) -> dict:
        return {}


class OpenRouterClient(OpenAIClient):
    """Same request format as OpenAI, at a different address.

    If the requested model is overloaded or gone, OpenRouter tries the fallback models in order.
    """

    def __init__(self, api_key: str, fallbacks: list[str]):
        import openai

        self.fallbacks = fallbacks
        self.client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            max_retries=OPENROUTER_MAX_RETRIES,
        )

    def extra_request_fields(self, model: str) -> dict:
        models = [model]
        for fallback in self.fallbacks:
            if fallback not in models:
                models.append(fallback)
        if len(models) == 1:
            return {}
        return {"extra_body": {"models": models[:OPENROUTER_MAX_MODELS]}}


def to_openai_tools(tools: list[dict]) -> list[dict]:
    converted = []
    for tool in tools:
        converted.append({"type": "function", "function": tool})
    return converted


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    converted = [{"role": "system", "content": system}]
    for message in messages:
        if message["role"] == "tool":
            converted.append({"role": "tool", "tool_call_id": message["tool_call_id"], "content": message["content"]})
        elif message["role"] == "assistant":
            converted.append(openai_assistant_message(message))
        else:
            converted.append({"role": "user", "content": message["content"]})
    return converted


def openai_assistant_message(message: dict) -> dict:
    result = {"role": "assistant", "content": message.get("content") or None}
    calls = []
    for call in message.get("tool_calls", []):
        calls.append({
            "id": call["id"],
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
        })
    if len(calls) > 0:
        result["tool_calls"] = calls
    if message.get("raw") is not None:
        # OpenRouter reasoning blocks go back unchanged so the model can continue its reasoning.
        result["reasoning_details"] = message["raw"]
    return result


def from_openai_response(response) -> LLMResponse:
    raise_if_error_in_body(response)
    choice = response.choices[0].message
    tool_calls = []
    for call in choice.tool_calls or []:
        try:
            arguments = json.loads(call.function.arguments)
        except json.JSONDecodeError:
            arguments = {"_invalid_json": call.function.arguments}
        tool_calls.append(ToolCall(id=call.id, name=call.function.name, arguments=arguments))
    usage = TokenUsage()
    if response.usage is not None:
        usage = TokenUsage(input_tokens=response.usage.prompt_tokens, output_tokens=response.usage.completion_tokens)
    reasoning = getattr(choice, "reasoning_details", None)
    answered_by = getattr(response, "model", None) or ""
    return LLMResponse(text=choice.content or "", tool_calls=tool_calls, usage=usage, model=answered_by, raw=reasoning)


def raise_if_error_in_body(response) -> None:
    """OpenRouter can return HTTP 200 with an error in the body instead of an answer."""
    error = getattr(response, "error", None)
    if error is None and response.choices:
        error = getattr(response.choices[0], "error", None)
    if error is not None:
        raise LLMError(f"the provider returned an error: {error}")
    if not response.choices:
        raise LLMError("the provider returned no answer")
