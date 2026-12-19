"""The local `spaces` package: what the Space's app.py uses from Hugging Face's ZeroGPU runtime, as no-ops."""

import asyncio
import base64
import json
from typing import Any

import spaces
from spaces.zero import ZeroGPUMiddleware
from spaces.zero import context as zero_context
from spaces.zero.utils import jwt_payload


def test_gpu_decorator_with_arguments_returns_the_function_unchanged() -> None:
    def render(x: int) -> int:
        return x + 1

    decorated = spaces.GPU(duration=lambda x: 5, size="xlarge")(render)
    assert decorated is render
    assert decorated(1) == 2


def test_gpu_decorator_without_arguments_returns_the_function_unchanged() -> None:
    def lift() -> str:
        return "lifted"

    assert spaces.GPU(lift) is lift


def test_middleware_passes_every_request_to_the_app() -> None:
    seen: list[str] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        seen.append(scope["path"])

    asyncio.run(ZeroGPUMiddleware(app)({"type": "http", "path": "/v1/generate"}, None, None))
    assert seen == ["/v1/generate"]


def test_context_var_is_a_context_manager_that_does_nothing() -> None:
    with zero_context.set_context_var(zero_context.ZeroGPUContext(headers={"x-ip-token": "t"})):
        value = 3
    assert value == 3


def test_jwt_payload_decodes_the_claims_without_verification() -> None:
    claims = {"user": None, "exp": 1796428058}
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    token = f"eyJhbGciOiJIUzI1NiJ9.{body}.signature"
    assert jwt_payload(token) == claims
