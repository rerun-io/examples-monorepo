"""The RoboCap-10k release in the public R2 bucket: where our layers go beside GSI's ``episodes/``, and the one writer that puts
them there.

Layout (one prefix per layer, file = recording id = GSI's episode id, so each folder registers as one layer by prefix)::

    <root>/episodes/ep_<id>.rrd       GSI's, never written (registered as the "gsi" layer)
    <root>/rig/ep_<id>.rrd            our base layer (BASE_LAYER inside the converter; "rig" in the bucket)
    <root>/{pose,projections,actions,hand_mesh,preview}/ep_<id>.rrd
    <root>/blueprints/{default,table}.rbl
    <root>/_run/units.parquet, _run/units/unit_<n>.parquet     the run's bookkeeping, outside every layer folder

``BucketWriter`` only puts objects: each with ``If-None-Match: *`` (the first writer wins; a 412 means the object is there)
unless asked to replace, each with its sha256 (``x-amz-checksum-sha256``), and only under ``WRITABLE``. It has no delete,
and its client refuses one before it is sent. The credentials come from the environment only (``client_from_environment``), so
no config, run record or repr ever holds them.
"""

import base64
import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

from botocore.client import BaseClient
from botocore.config import Config as BotocoreConfig
from botocore.exceptions import ClientError
from botocore.session import get_session

from dataforge import paths, preview
from dataforge.gsi.layers import POSE_LAYER

RELEASE_ROOT: str = "RoboCap-10k"
"""The release's prefix in the public bucket."""
LAYER_FOLDERS: dict[str, str] = {
    paths.BASE_LAYER: "rig",
    POSE_LAYER: POSE_LAYER,
    paths.PROJECTIONS_LAYER: paths.PROJECTIONS_LAYER,
    paths.ACTIONS_LAYER: paths.ACTIONS_LAYER,
    paths.HAND_MESH_LAYER: paths.HAND_MESH_LAYER,
    preview.PREVIEW_LAYER: preview.PREVIEW_LAYER,
}
"""Each layer's folder: its name, but ``base`` is ``rig`` (the episode's own file in ``episodes/`` is what opens alone, and
``base`` is the catalog's default layer name)."""
BLUEPRINTS: str = "blueprints"
RUN: str = "_run"
WRITABLE: frozenset[str] = frozenset({*LAYER_FOLDERS.values(), BLUEPRINTS, RUN})
"""The only folders under the root a writer may put to."""
ENVIRONMENT: tuple[str, ...] = ("R2_PUBLIC_ENDPOINT", "R2_PUBLIC_ACCESS_KEY_ID", "R2_PUBLIC_SECRET_ACCESS_KEY")
"""Where ``client_from_environment`` reads the bucket's endpoint and keys: ``~/.secrets.env`` on the launcher, a per-run Modal
secret on the workers."""


@runtime_checkable
class ObjectStore(Protocol):
    """The S3 calls the writer makes (a botocore S3 client; the tests' ``r2_fake.FakeR2``)."""

    meta: Any
    """``meta.events``, where the writer refuses deletes."""

    def put_object(self, **params: Any) -> dict[str, Any]: ...
    def head_object(self, **params: Any) -> dict[str, Any]: ...
    def get_object(self, **params: Any) -> dict[str, Any]: ...
    def get_paginator(self, name: str) -> Any: ...


class Refused(PermissionError):
    """A write outside ``WRITABLE``, or a delete."""


def layer_key(root: str, layer: str, episode_id: str) -> str:
    """The object key of one episode's layer."""
    return f"{root}/{LAYER_FOLDERS[layer]}/{episode_id}.rrd"


def client_from_environment() -> ObjectStore:
    """An S3 client for R2 from ``ENVIRONMENT``, with botocore's standard retries (backoff with jitter on 429, 503 and timeouts,
    8 attempts) and checksums only when asked: R2 takes the sha256 header, not botocore's default streaming CRC.

    Raises:
        KeyError: A variable of ``ENVIRONMENT`` is not set.
    """
    endpoint, key_id, secret = (os.environ[name] for name in ENVIRONMENT)
    config: BotocoreConfig = BotocoreConfig(
        retries={"mode": "standard", "max_attempts": 8},
        connect_timeout=10,
        read_timeout=60,
        max_pool_connections=64,
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    )
    client: BaseClient = get_session().create_client(
        "s3", endpoint_url=endpoint, region_name="auto", aws_access_key_id=key_id, aws_secret_access_key=secret, config=config
    )
    return cast(ObjectStore, client)  # botocore builds its S3 operations at run time


def refuse_delete(**_: Any) -> None:
    raise Refused("the release writer never deletes")


@dataclass(frozen=True, slots=True)
class Put:
    """One object as it is in the bucket after a put."""

    key: str
    size: int
    sha256: str
    """Hex digest of the object's bytes."""
    created: bool
    """False: the object was already there (a 412), and ``size`` and ``sha256`` are the bucket's."""


class BucketWriter:
    """Puts objects under ``<root>/<one of WRITABLE>/`` of one bucket, and nothing else."""

    def __init__(self, client: ObjectStore, bucket: str, root: str = RELEASE_ROOT) -> None:
        if not root or root.startswith("/") or root.endswith("/") or any(part in ("", ".", "..") for part in root.split("/")):
            raise ValueError(f"{root!r} is not a bucket prefix")
        for operation in ("DeleteObject", "DeleteObjects"):
            client.meta.events.register(f"before-call.s3.{operation}", refuse_delete)
        self.client: ObjectStore = client
        self.bucket: str = bucket
        self.root: str = root

    def __repr__(self) -> str:
        return f"BucketWriter(bucket={self.bucket!r}, root={self.root!r})"

    def check(self, key: str) -> None:
        """Raises ``Refused`` unless ``key`` is ``<root>/<folder of WRITABLE>/<name>`` with no empty, ``.`` or ``..`` part."""
        rest: str = key.removeprefix(f"{self.root}/")
        parts: list[str] = rest.split("/")
        if rest == key or len(parts) < 2 or parts[0] not in WRITABLE or any(part in ("", ".", "..") for part in parts):
            raise Refused(f"{key} is outside {self.root}/{{{','.join(sorted(WRITABLE))}}}/")

    def put(self, key: str, body: bytes, *, replace: bool = False) -> Put:
        """Put ``body`` at ``key`` with its sha256; only if absent unless ``replace``. An object already there is kept and
        described (one HEAD) instead.

        Raises:
            Refused: ``key`` is outside ``WRITABLE``.
            botocore.exceptions.ClientError: Any answer but success or (without ``replace``) 412.
        """
        self.check(key)
        digest: bytes = hashlib.sha256(body).digest()
        conditional: dict[str, str] = {} if replace else {"IfNoneMatch": "*"}
        try:
            self.client.put_object(
                Bucket=self.bucket, Key=key, Body=body, ContentLength=len(body), ChecksumSHA256=base64.b64encode(digest).decode(), **conditional
            )
        except ClientError as error:
            if replace or error.response.get("Error", {}).get("Code") not in ("PreconditionFailed", "412"):
                raise
            return self.describe(key)
        return Put(key, len(body), digest.hex(), created=True)

    def describe(self, key: str) -> Put:
        """An existing object's size and sha256, from one HEAD (its stored checksum).

        Raises:
            RuntimeError: The object carries no sha256 (it was not put by this writer).
        """
        head: dict[str, Any] = self.client.head_object(Bucket=self.bucket, Key=key, ChecksumMode="ENABLED")
        stored: str | None = head.get("ChecksumSHA256")
        if stored is None:
            raise RuntimeError(f"{key} exists without a sha256 checksum: it was not written by the release writer")
        return Put(key, int(head["ContentLength"]), base64.b64decode(stored).hex(), created=False)

    def exists(self, key: str) -> bool:
        """Whether ``key`` exists (any key under the root may be asked)."""
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True

    def get(self, key: str) -> bytes:
        """An object's bytes."""
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def list_keys(self, prefix: str) -> list[str]:
        """Every key under ``<root>/<prefix>``."""
        keys: list[str] = []
        pages: Callable[..., Any] = self.client.get_paginator("list_objects_v2").paginate
        for page in pages(Bucket=self.bucket, Prefix=f"{self.root}/{prefix}"):
            keys += [item["Key"] for item in page.get("Contents", [])]
        return keys
