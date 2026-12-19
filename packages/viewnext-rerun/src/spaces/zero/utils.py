"""`spaces.zero.utils`: decode a ZeroGPU token's claims (the studio's corner badge)."""

import base64
import json
from typing import Any


def jwt_payload(token: str) -> dict[str, Any]:
    """The claims of a JWT, decoded without verifying the signature (as ZeroGPU's helper does)."""
    body: str = token.split(".")[1]
    padded: str = body + "=" * (-len(body) % 4)
    return json.loads(base64.urlsafe_b64decode(padded))
