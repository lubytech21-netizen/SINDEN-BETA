"""Groq Chat Completions adapter using the provider-neutral SINDEN contract."""

import json
import os
from typing import Any

import httpx

from ..errors import ModelUnavailable
from ..interface import ModelRequest, ModelResponse, ToolCall


class GroqAdapter:
    """Synchronous adapter for Groq's Chat Completions API."""

    PROVIDER = "groq"
    DEFAULT_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        model_id: str,
        *,
        api_key: str | None = None,
        api_key_env: str = "GROQ_API_KEY",
        endpoint: str = DEFAULT_ENDPOINT,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not isinstance(api_key_env, str) or not api_key_env.strip():
            raise ValueError("api_key_env must be a non-empty string.")
        if api_key is not None and (
            not isinstance(api_key, str) or not api_key.strip()
        ):
            raise ValueError("api_key must be a non-empty string or None.")
        if not isinstance(endpoint, str) or not endpoint.startswith("https://"):
            raise ValueError("endpoint must be an HTTPS URL.")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive number.")
        if client is not None and not isinstance(client, httpx.Client):
            raise TypeError("client must be an httpx.Client.")

        self._model_id = model_id.strip()
        self._api_key = api_key.strip() if api_key is not None else None
        self._api_key_env = api_key_env.strip()
        self._endpoint = endpoint
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(float(timeout)),
            follow_redirects=False,
        )
        self._owns_client = client is None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def provider(self) -> str:
        return self.PROVIDER

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _serialize_messages(
        self,
        messages: tuple[dict[str, Any], ...],
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("Each message must be a dictionary.")
            role = message.get("role")
            content = message.get("content")
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Unsupported message role: {role!r}")
            entry: dict[str, Any] = {"role": role}
            if content is not None:
                if isinstance(content, str):
                    entry["content"] = content
                else:
                    entry["content"] = json.dumps(
                        content, ensure_ascii=False, separators=(",", ":")
                    )
            if role == "tool":
                call_id = message.get("tool_call_id")
                if isinstance(call_id, str) and call_id:
                    entry["tool_call_id"] = call_id
            if role == "assistant" and message.get("tool_calls"):
                entry["tool_calls"] = message["tool_calls"]
            result.append(entry)
        if not result:
            raise ValueError("No supported input messages were produced.")
        return result

    @staticmethod
    def _serialize_tools(request: ModelRequest) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.to_dict()["input_schema"],
                },
            }
            for tool in request.tools
        ]

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a ModelRequest.")

        api_key = self._api_key or os.getenv(self._api_key_env, "").strip()
        if not api_key:
            raise ModelUnavailable(
                f"Groq API key is not configured. Set {self._api_key_env}."
            )

        payload: dict[str, Any] = {
            "model": self._model_id,
            "messages": self._serialize_messages(request.messages),
            "max_tokens": request.max_tokens,
            "temperature": float(request.temperature),
        }
        if request.tools:
            payload["tools"] = self._serialize_tools(request)
            payload["tool_choice"] = "auto"

        try:
            response = self._client.post(
                self._endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise ModelUnavailable("Groq API request timed out.") from exc
        except httpx.RequestError as exc:
            raise ModelUnavailable("Groq API network request failed.") from exc

        if response.status_code < 200 or response.status_code >= 300:
            body_snippet = response.text[:300] if response.text else ""
            raise ModelUnavailable(
                f"Groq API returned HTTP {response.status_code}: {body_snippet}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ModelUnavailable("Groq API returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise ModelUnavailable("Groq API returned an invalid response object.")

        return self._parse_response(data)

    def _parse_response(self, data: dict[str, Any]) -> ModelResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ModelUnavailable("Groq API response has no choices.")

        choice = choices[0]
        if not isinstance(choice, dict):
            raise ModelUnavailable("Groq API choice is not an object.")

        message = choice.get("message")
        if not isinstance(message, dict):
            raise ModelUnavailable("Groq API message is not an object.")

        text_raw = message.get("content")
        if text_raw is None:
            text = ""
        elif isinstance(text_raw, str):
            text = text_raw
        else:
            text = json.dumps(text_raw, ensure_ascii=False)

        # Reasoning models (e.g. openai/gpt-oss-*) may return empty content
        # when the token budget is exhausted during chain-of-thought. Fall
        # back to the reasoning field so callers still get usable text.
        if not text.strip():
            reasoning = message.get("reasoning")
            if isinstance(reasoning, str) and reasoning.strip():
                text = reasoning

        tool_calls: list[ToolCall] = []
        raw_calls = message.get("tool_calls") or []
        if isinstance(raw_calls, list):
            for call in raw_calls:
                if not isinstance(call, dict):
                    continue
                func = call.get("function") or {}
                if not isinstance(func, dict):
                    continue
                args_raw = func.get("arguments")
                if isinstance(args_raw, str):
                    try:
                        arguments = json.loads(args_raw)
                    except json.JSONDecodeError:
                        arguments = {}
                elif isinstance(args_raw, dict):
                    arguments = args_raw
                else:
                    arguments = {}
                if not isinstance(arguments, dict):
                    arguments = {}
                tool_calls.append(
                    ToolCall(
                        id=str(call.get("id", "")),
                        name=str(func.get("name", "")),
                        arguments=arguments,
                    )
                )

        usage = data.get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")
        if isinstance(input_tokens, bool) or not isinstance(input_tokens, int):
            input_tokens = None
        if isinstance(output_tokens, bool) or not isinstance(output_tokens, int):
            output_tokens = None

        finish = choice.get("finish_reason")

        return ModelResponse(
            text=text,
            model_id=self._model_id,
            provider=self.PROVIDER,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish,
            metadata={"actual_model": data.get("model")},
            tool_calls=tuple(tool_calls),
        )
