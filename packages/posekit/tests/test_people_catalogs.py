"""Catalogs for the people app: addresses, servers that do not answer, and segments that cannot be used."""

import socket
import time

import pytest
import rerun as rr
from simplecv.catalog_rig_layout import CatalogComponent

from posekit.multiview_people.catalogs import catalog_address, dataset_names, is_on_this_machine, segment_problem


def camera(name: str, *, video: bool = True, calibrated: bool = True) -> list[CatalogComponent]:
    """The columns one camera has in a catalog."""
    node: str = f"/world/{name}"
    columns: list[tuple[str, str]] = [(f"{node}/pinhole/video", "VideoStream:sample")] if video else []
    columns += [(node, "Transform3D:translation"), (f"{node}/pinhole", "Pinhole:image_from_camera")] if calibrated else []
    return [CatalogComponent.parse(entity, component, "video" not in entity) for entity, component in columns]


@pytest.mark.parametrize(
    ("typed", "address"),
    [("rerun+http://host:51235", "rerun+http://host:51235"), (" host:51235 ", "rerun+http://host:51235"), ("http://host:51235/", "rerun+http://host:51235")],
)
def test_a_short_address_is_completed(typed: str, address: str) -> None:
    assert catalog_address(typed) == address


@pytest.mark.parametrize("typed", ["", "host", "rerun+http://", "host:port"])
def test_an_address_without_host_or_port_is_refused(typed: str) -> None:
    with pytest.raises(ValueError, match="host:port"):
        catalog_address(typed)


def test_a_server_that_refuses_or_never_answers_is_named_in_time() -> None:
    """One port is closed; behind the other, a listener accepts and says nothing."""
    with socket.create_server(("127.0.0.1", 0)) as silent:
        closed: int = silent.getsockname()[1]
        began: float = time.monotonic()
        with pytest.raises(ConnectionError, match="did not answer"):
            dataset_names(f"rerun+http://127.0.0.1:{closed}", seconds=0.5)
        assert time.monotonic() - began < 3.0
    with pytest.raises(ConnectionError, match="Nothing answers"):
        dataset_names(f"rerun+http://127.0.0.1:{closed}", seconds=2.0)


def test_the_datasets_of_a_server_are_listed() -> None:
    with rr.server.Server(datasets={"b": [], "a": []}) as server:
        assert dataset_names(server.url(), seconds=10.0) == ["a", "b"]


def test_only_other_machines_are_remote() -> None:
    assert is_on_this_machine("rerun+http://127.0.0.1:51235") and is_on_this_machine(f"rerun+http://{socket.gethostname()}:51235")
    assert not is_on_this_machine("rerun+http://192.0.2.1:51235")  # reserved for documentation
    assert not is_on_this_machine("rerun+http://no-such-host.invalid:51235")


@pytest.mark.parametrize(
    ("columns", "problem"),
    [
        ([*camera("rig_01/cam_00"), *camera("rig_02/cam_00")], None),
        ([], "no camera"),
        (camera("rig_01/cam_00", video=False), "no video"),
        (camera("rig_01/cam_00", calibrated=False), "no calibration"),
        (camera("rig_01/cam_00"), "only one"),
        ([*camera("rig_01/cam_00"), *camera("rig_02/cam_00", calibrated=False)], "only one"),
    ],
)
def test_the_page_says_why_a_segment_cannot_be_used(columns: list[CatalogComponent], problem: str | None) -> None:
    found: str | None = segment_problem(columns)
    assert found is None if problem is None else found is not None and problem in found
