"""Rerun catalogs as the people app sees them: typed addresses, servers that may not answer, segments that may not fit."""

import re
import socket
import threading
from collections.abc import Iterable
from urllib.parse import SplitResult, urlsplit

from rerun.catalog import CatalogClient
from simplecv.catalog_rig_layout import CatalogCamera, CatalogComponent, parse_rig_layout

CONNECT_SECONDS: float = 3.0
"""Time a server has to accept a connection."""
ANSWER_SECONDS: float = 10.0
"""Time a server has to list its datasets."""


def catalog_address(typed: str) -> str:
    """``rerun+http://host:port`` from what somebody typed; ``host:port`` is enough.

    Raises:
        ValueError: Without a host or a port.
    """
    text: str = typed.strip().rstrip("/")
    scheme, host = text.split("://", 1) if "://" in text else ("rerun+http", text)
    try:
        parts: SplitResult = urlsplit(f"//{host}")
        complete: bool = bool(parts.hostname) and parts.port is not None
    except ValueError:
        complete = False
    if not complete:
        raise ValueError(f"{typed.strip() or 'An empty address'} is no catalog address: write host:port, for example 127.0.0.1:51235")
    return f"{scheme if scheme.startswith('rerun') else f'rerun+{scheme}'}://{host}"


def _host_and_port(address: str) -> tuple[str, int]:
    parts: SplitResult = urlsplit(address)
    assert parts.hostname is not None and parts.port is not None
    return parts.hostname, parts.port


def dataset_names(address: str, *, seconds: float = ANSWER_SECONDS) -> list[str]:
    """The datasets of a catalog, by name.

    The client waits without a limit for a server that is off or behind a firewall, so the wait happens in a thread that is
    left behind after ``seconds``.

    Raises:
        ConnectionError: With a line for the page when nothing answers in time.
    """
    try:
        socket.create_connection(_host_and_port(address), timeout=min(seconds, CONNECT_SECONDS)).close()
    except OSError as error:
        raise ConnectionError(f"Nothing answers at {address}: is the server running, and can this machine reach it?") from error
    names: list[str] = []
    errors: list[Exception] = []

    def ask() -> None:
        try:
            names.extend(sorted(CatalogClient(address).dataset_names()))
        except Exception as error:  # raised again below, in the caller's thread
            errors.append(error)

    worker: threading.Thread = threading.Thread(target=ask, name="catalog-names", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise ConnectionError(f"{address} accepts connections but did not answer in {seconds:.0f} s: is it a Rerun catalog?")
    if errors and not isinstance(errors[0], (ConnectionError, OSError, RuntimeError, ValueError)):
        raise errors[0]
    if errors:
        raise ConnectionError(f"{address} is no catalog that this app can read: {str(errors[0]).splitlines()[0]}") from errors[0]
    return names


def is_on_this_machine(address: str) -> bool:
    """Whether a catalog runs here, so that it can read the files we write."""
    try:
        found = socket.getaddrinfo(_host_and_port(address)[0], 0, type=socket.SOCK_STREAM)
    except OSError:
        return False
    for family, kind, _, _, target in found:
        with socket.socket(family, kind) as probe:
            try:
                probe.bind(target)  # works only for an address of this machine
            except OSError:
                continue
            return True
    return False


_CAMERA_NODE: re.Pattern[str] = re.compile(r"^/world/rig_\d+/cam_\d+(/|$)")


def segment_problem(components: Iterable[CatalogComponent]) -> str | None:
    """Why people cannot be matched between the cameras of a segment (or of a whole dataset); None when they can.

    Args:
        components: The columns of the segment's schema.
    """
    columns: list[CatalogComponent] = list(components)
    if not any(_CAMERA_NODE.match(c.entity_path) for c in columns):
        return "no camera under /world/rig_NN/cam_NN"
    videos: tuple[CatalogCamera, ...] = parse_rig_layout(columns).cameras
    if not videos:
        return "no video on any camera"
    usable: int = sum(camera.has_calibration for camera in videos)
    if usable == 0:
        return f"no calibration on any of its {len(videos)} cameras with video"
    if usable == 1:
        return "only one camera has a video and a calibration"
    return None
