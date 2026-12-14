"""`spaces.zero`: the ASGI middleware app.py adds, as a pass-through."""

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
ASGIApp = Callable[[Scope, Any, Any], Awaitable[None]]


class ZeroGPUMiddleware:
    """Pass-through ASGI middleware (ZeroGPU reads the visitor's X-IP-Token here; nothing to do locally)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app: ASGIApp = app

    async def __call__(self, scope: Scope, receive: Any, send: Any) -> None:
        await self.app(scope, receive, send)
