"""An in-memory S3 bucket with R2's answers to the calls ``dataforge.gsi.bucket.BucketWriter`` makes: conditional put (412 when
``IfNoneMatch="*"`` meets an object), the stored sha256 on HEAD with ``ChecksumMode``, and a put whose checksum does not match
its body refused as R2 refuses it. Every call is logged; a delete is a failure of the test."""

import base64
import hashlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from botocore.exceptions import ClientError


def client_error(code: str, operation: str, status: int) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, operation)


@dataclass
class Events:
    """``client.meta.events``: handlers by event name, called as botocore calls them."""

    handlers: dict[str, list[Callable[..., Any]]] = field(default_factory=dict)

    def register(self, name: str, handler: Callable[..., Any]) -> None:
        self.handlers.setdefault(name, []).append(handler)

    def emit(self, operation: str) -> None:
        for handler in self.handlers.get(f"before-call.s3.{operation}", []):
            handler(model=operation, params={})


@dataclass
class Meta:
    events: Events = field(default_factory=Events)


@dataclass
class Paginator:
    bucket: "FakeR2"

    def paginate(self, *, Bucket: str, Prefix: str) -> Iterator[dict[str, Any]]:
        self.bucket.calls.append(("ListObjectsV2", Prefix))
        keys: list[str] = sorted(key for key in self.bucket.objects if key.startswith(Prefix))
        yield {"Contents": [{"Key": key} for key in keys]} if keys else {}


@dataclass
class FakeR2:
    """One bucket's objects (key -> bytes and sha256), and every call made."""

    objects: dict[str, tuple[bytes, str]] = field(default_factory=dict)
    calls: list[tuple[str, str]] = field(default_factory=list)
    fail_puts: set[str] = field(default_factory=set)
    """Keys whose put answers 500, as a broken connection would end."""
    meta: Meta = field(default_factory=Meta)

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentLength: int, ChecksumSHA256: str, IfNoneMatch: str | None = None
    ) -> dict[str, Any]:
        self.meta.events.emit("PutObject")
        self.calls.append(("PutObject", Key))
        if Key in self.fail_puts:
            raise client_error("InternalError", "PutObject", 500)
        if base64.b64decode(ChecksumSHA256) != hashlib.sha256(Body).digest() or ContentLength != len(Body):
            raise client_error("BadDigest", "PutObject", 400)
        if IfNoneMatch == "*" and Key in self.objects:
            raise client_error("PreconditionFailed", "PutObject", 412)
        self.objects[Key] = (Body, ChecksumSHA256)
        return {}

    def head_object(self, *, Bucket: str, Key: str, ChecksumMode: str | None = None) -> dict[str, Any]:
        self.calls.append(("HeadObject", Key))
        if Key not in self.objects:
            raise client_error("404", "HeadObject", 404)
        body, checksum = self.objects[Key]
        return {"ContentLength": len(body), **({"ChecksumSHA256": checksum} if ChecksumMode == "ENABLED" else {})}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.calls.append(("GetObject", Key))
        if Key not in self.objects:
            raise client_error("NoSuchKey", "GetObject", 404)
        return {"Body": BytesIO(self.objects[Key][0])}

    def get_paginator(self, name: str) -> Paginator:
        assert name == "list_objects_v2"
        return Paginator(self)

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.meta.events.emit("DeleteObject")
        raise AssertionError(f"a delete of {Key} reached the bucket")
