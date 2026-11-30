"""Build machine-local artifacts once across processes."""

import fcntl
from collections.abc import Callable
from pathlib import Path


def build_once(artifact: Path, build: Callable[[], None], ready: Callable[[Path], bool] = Path.exists) -> Path:
    """Run ``build`` unless ``artifact`` is ready; processes that find it not ready take turns, so the first one's build serves them all.

    ``build`` must publish ``artifact`` last (stage it, then rename), because readiness means it is complete. The lock
    file ``<name>.lock`` sits beside the artifact; ``flock`` on it also holds across hosts on an NFS mount with
    ``local_lock=none``.

    Args:
        artifact: What ``build`` publishes.
        build: Stages and publishes ``artifact``.
        ready: Whether ``artifact`` needs no build, asked before and again under the lock (default: it exists).

    Returns:
        ``artifact``.
    """
    if ready(artifact):
        return artifact
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with artifact.with_name(f"{artifact.name}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not ready(artifact):
            build()
    return artifact
