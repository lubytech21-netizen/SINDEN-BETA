"""OpenAI Responses API adapter using the provider-neutral SINDEN contract."""

import json
import os
from typing import Any

import httpx

from ..errors import ModelUnavailable
from ..interface import ModelRequest, ModelResponse, ToolCall


class OpenAIResponsesAdapter:
    """Synchronous adapter for OpenAI's Responses API.

    The adapter translates requests and responses only. It never executes tools.
    """

    PROVIDER = "openai"
    DEFAULT_ENDPOINT = "https://api.openai.com/v1/responses"

    def __init__(
        self,
        model_id: str,
        *,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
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
        self._base_url = base_url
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
        """Close the HTTP client only when this adapter owns it."""
        if self._owns_client:
            self._client.close()

    def _serialize_messages(
        self,
        messages: tuple[dict[str, Any], ...],
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []

        for message in messages:
            role = message.get("role")
            content = message.get("content")

            if role == "tool":
                call_id = message.get("tool_call_id")
                if not isinstance(call_id, str) or not call_id.strip():
                    raise ValueError(
                        "Tool result is missing a valid tool_call_id."
                    )

                result.append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": self._serialize_output(content),
                })
                continue

            if role not in ("system", "developer", "user", "assistant"):
                raise ValueError(f"Unsupported message role: {role!r}")

            if content is not None and content != "":
                if isinstance(content, (str, list)):
                    serialized_content = content
                else:
                    serialized_content = self._serialize_output(content)

                result.append({
                    "type": "message",
                    "role": role,
                    "content": serialized_content,
                })

            if role == "assistant":
                calls = message.get("tool_calls", [])
                if not isinstance(calls, list):
                    raise ValueError("Assistant tool_calls must be a list.")

                for call in calls:
                    if not isinstance(call, dict):
                        raise ValueError("Each assistant tool call must be an object.")

                    call_id = call.get("id")
                    name = call.get("name")
                    arguments = call.get("arguments")

                    if not isinstance(call_id, str) or not call_id.strip():
                        raise ValueError("Assistant tool call is missing its ID.")
                    if not isinstance(name, str) or not name.strip():
                        raise ValueError("Assistant tool call is missing its name.")
                    if not isinstance(arguments, dict):
                        raise ValueError("Assistant tool call arguments must be an object.")

                    result.append({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": json.dumps(
                            arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    })

        if not result:
            raise ValueError("No supported input messages were produced.")

        return result

    @staticmethod
    def _serialize_output(value: Any) -> str:
        if isinstance(value, str):
            return value

        try:
            return json.dumps(
                value,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Message content must be JSON serializable.") from exc

    @staticmethod
    def _serialize_tools(request: ModelRequest) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.to_dict()["input_schema"],
                "strict": False,
            }
            for tool in request.tools
        ]

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a ModelRequest.")

        # Responses API currently requires at least 16 output tokens.
        if request.max_tokens < 16:
            raise ValueError(
                "OpenAI Responses API requires max_tokens to be at least 16."
            )

        api_key = self._api_key or os.getenv(self._api_key_env, "").strip()
        if not api_key:
            raise ModelUnavailable(
                f"OpenAI API key is not configured. Set {self._api_key_env}."
            )

        payload: dict[str, Any] = {
            "model": self._model_id,
            "input": self._serialize_messages(request.messages),
            "max_output_tokens": request.max_tokens,
            "temperature": float(request.temperature),
            "store": False,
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
            raise ModelUnavailable(
                "OpenAI Responses API request timed out."
            ) from exc
        except httpx.RequestError as exc:
            raise ModelUnavailable(
                "OpenAI Responses API network request failed."
            ) from exc

        if response.status_code < 200 or response.status_code >= 300:
            raise ModelUnavailable(
                f"OpenAI Responses API returned HTTP {response.status_code}."
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ModelUnavailable(
                "OpenAI Responses API returned invalid JSON."
            ) from exc

        if not isinstance(data, dict):
            raise ModelUnavailable(
                "OpenAI Responses API returned an invalid response object."
            )

        return self._parse_response(data)

    def _parse_response(self, data: dict[str, Any]) -> ModelResponse:
        status = data.get("status")

        if status != "completed":
            # Do not execute potentially incomplete function calls.
            raise ModelUnavailable(
                f"OpenAI Responses API did not complete the response "
                f"(status={status!r})."
            )

        output = data.get("output")
        if not isinstance(output, list):
            raise ModelUnavailable(
                "OpenAI Responses API response has no valid output list."
            )

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        try:
            for item in output:
                if not isinstance(item, dict):
                    continue

                item_type = item.get("type")

                if item_type == "message":
                    content_items = item.get("content", [])
                    if not isinstance(content_items, list):
                        continue

                    for content in content_items:
                        if not isinstance(content, dict):
                            continue

                        if content.get("type") == "output_text":
                            text_value = content.get("text")
                            if isinstance(text_value, str):
                                text_parts.append(text_value)

                        elif content.get("type") == "refusal":
                            refusal = content.get("refusal")
                            if isinstance(refusal, str):
                                text_parts.append(refusal)

                elif item_type == "function_call":
                    call_id = item.get("call_id")
                    name = item.get("name")
                    raw_arguments = item.get("arguments")

                    if not isinstance(raw_arguments, str):
                        raise ValueError("Function call arguments must be JSON text.")

                    arguments = json.loads(raw_arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("Function call arguments must be an object.")

                    tool_calls.append(
                        ToolCall(
                            id=call_id,
                            name=name,
                            arguments=arguments,
                        )
                    )

        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise ModelUnavailable(
                "OpenAI Responses API returned malformed output."
            ) from exc

        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = {}

        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")

        if isinstance(input_tokens, bool) or not isinstance(input_tokens, int):
            input_tokens = None
        if isinstance(output_tokens, bool) or not isinstance(output_tokens, int):
            output_tokens = None

        return ModelResponse(
            text="".join(text_parts),
            model_id=self._model_id,
            provider=self.PROVIDER,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason="tool_calls" if tool_calls else "stop",
            metadata={
                "response_id": data.get("id"),
                "status": status,
                "actual_model": data.get("model"),
            },
            tool_calls=tuple(tool_calls),
        )
