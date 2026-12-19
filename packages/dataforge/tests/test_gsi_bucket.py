"""The release's bucket writer: only our folders, conditional puts with a sha256, never a delete, never a key in a repr."""

import base64
import hashlib

import pytest
from botocore.stub import Stubber
from r2_fake import FakeR2

from dataforge.gsi.bucket import ENVIRONMENT, BucketWriter, Refused, client_from_environment, layer_key

ROOT: str = "RoboCap-10k"


def writer(fake: FakeR2) -> BucketWriter:
    return BucketWriter(fake, "bucket", ROOT)


def test_layers_go_to_their_folders_and_base_is_rig() -> None:
    assert layer_key(ROOT, "base", "ep_a") == "RoboCap-10k/rig/ep_a.rrd"
    assert layer_key(ROOT, "hand_mesh", "ep_a") == "RoboCap-10k/hand_mesh/ep_a.rrd"
    assert layer_key(ROOT, "preview", "ep_a") == "RoboCap-10k/preview/ep_a.rrd"


@pytest.mark.parametrize(
    "key",
    [
        "RoboCap-10k/episodes/ep_a.rrd",  # GSI's own files
        "RoboCap-10k/manifest.parquet",
        "RoboCap-10k/README.md",
        "RoboCap-10k/rig",  # a folder, no name
        "RoboCap-10k/rig/../episodes/ep_a.rrd",
        "RoboCap-10k/rig//ep_a.rrd",
        "RoboCap-10k/base/ep_a.rrd",  # the converter's name, not the bucket's
        "Other/rig/ep_a.rrd",
        "RoboCap-10k-copy/rig/ep_a.rrd",
    ],
)
def test_a_key_outside_our_folders_is_refused_before_any_call(key: str) -> None:
    fake: FakeR2 = FakeR2()
    with pytest.raises(Refused):
        writer(fake).put(key, b"x")
    assert fake.calls == []


def test_every_folder_of_ours_is_writable() -> None:
    fake: FakeR2 = FakeR2()
    for folder in ("rig", "pose", "projections", "actions", "hand_mesh", "preview", "blueprints", "_run"):
        writer(fake).put(f"{ROOT}/{folder}/x", b"x")
    writer(fake).put(f"{ROOT}/_run/units/unit_00000.parquet", b"x")
    assert len(fake.objects) == 9


def test_a_put_is_conditional_and_a_second_one_keeps_the_first_object() -> None:
    fake: FakeR2 = FakeR2()
    first = writer(fake).put(f"{ROOT}/rig/ep_a.rrd", b"first")
    second = writer(fake).put(f"{ROOT}/rig/ep_a.rrd", b"second")
    assert first.created and first.sha256 == hashlib.sha256(b"first").hexdigest() and first.size == 5
    assert not second.created and second.sha256 == first.sha256 and second.size == 5, "the 412 is answered from the bucket's object"
    assert fake.objects[f"{ROOT}/rig/ep_a.rrd"][0] == b"first"


def test_replace_overwrites() -> None:
    fake: FakeR2 = FakeR2()
    writer(fake).put(f"{ROOT}/rig/ep_a.rrd", b"first")
    assert writer(fake).put(f"{ROOT}/rig/ep_a.rrd", b"second", replace=True).created
    assert fake.objects[f"{ROOT}/rig/ep_a.rrd"][0] == b"second"


def test_a_delete_is_refused_by_the_client_before_it_is_sent() -> None:
    fake: FakeR2 = FakeR2()
    writer(fake)
    with pytest.raises(Refused):
        fake.delete_object(Bucket="bucket", Key=f"{ROOT}/rig/ep_a.rrd")
    assert not hasattr(BucketWriter, "delete")


def test_botocore_takes_the_conditional_put_with_its_checksum(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in zip(ENVIRONMENT, ("https://r2.example", "KEYID", "SECRET"), strict=True):
        monkeypatch.setenv(name, value)
    client = client_from_environment()
    body: bytes = b"layer bytes"
    checksum: str = base64.b64encode(hashlib.sha256(body).digest()).decode()
    with Stubber(client) as stub:
        stub.add_response(
            "put_object",
            {},
            {
                "Bucket": "bucket",
                "Key": f"{ROOT}/pose/ep_a.rrd",
                "Body": body,
                "ContentLength": len(body),
                "ChecksumSHA256": checksum,
                "IfNoneMatch": "*",
            },
        )
        assert BucketWriter(client, "bucket", ROOT).put(f"{ROOT}/pose/ep_a.rrd", body).created
        stub.assert_no_pending_responses()


def test_a_real_client_refuses_a_delete_without_a_request(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in zip(ENVIRONMENT, ("http://127.0.0.1:9", "KEYID", "SECRET"), strict=True):
        monkeypatch.setenv(name, value)
    client = client_from_environment()
    BucketWriter(client, "bucket", ROOT)
    for call in (
        lambda: client.delete_object(Bucket="bucket", Key=f"{ROOT}/rig/ep_a.rrd"),
        lambda: client.delete_objects(Bucket="bucket", Delete={"Objects": []}),
    ):
        with pytest.raises(Refused):
            call()


def test_no_key_shows_in_the_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in zip(ENVIRONMENT, ("https://r2.example", "KEYID-SENTINEL", "SECRET-SENTINEL"), strict=True):
        monkeypatch.setenv(name, value)
    shown: str = repr(BucketWriter(client_from_environment(), "bucket", ROOT))
    assert "SENTINEL" not in shown and "r2.example" not in shown


def test_a_root_that_is_not_a_plain_prefix_is_refused() -> None:
    for root in ("", "/RoboCap-10k", "RoboCap-10k/", "a//b", "a/../b"):
        with pytest.raises(ValueError):
            BucketWriter(FakeR2(), "bucket", root)
