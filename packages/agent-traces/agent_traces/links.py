"""Optional cross-session orchestrator lineage attached to root recordings."""

import hashlib
from dataclasses import astuple, dataclass, replace
from typing import Protocol, runtime_checkable

import orjson

from agent_traces.events import Scalar, Session


@dataclass(frozen=True, slots=True)
class SessionLink:
    """External cross-session lineage attached to a root recording (never folded)."""

    orchestrator: str
    """Orchestrator identifier."""
    orchestrator_agent_id: str
    """Orchestrator-assigned identifier for this session's agent or run."""
    parent_session_id: str = ""
    """Resolved provider session identifier of the parent session, when known."""
    parent_orchestrator_agent_id: str = ""
    """Orchestrator identifier of the spawning parent agent or run."""
    parent_orchestrator_host: str = ""
    """Remote host or server identifier of the parent when spawned cross-host."""


@runtime_checkable
class SessionLinkSource(Protocol):
    """Optional resolver that attaches external cross-session lineage."""

    def lookup(self, agent: str, session_id: str) -> SessionLink | None: ...


def fingerprint_with_link(base_hash: str, link: SessionLink | None) -> str:
    """Fold an optional cross-session link into the content fingerprint; unlinked hashes stay identical."""
    if link is None:
        return base_hash
    return hashlib.sha256(base_hash.encode() + b"\0" + orjson.dumps(astuple(link))).hexdigest()


def apply_session_link(session: Session, link: SessionLink | None) -> Session:
    """Attach optional cross-session orchestrator properties without altering unlinked recordings."""
    if link is None:
        return session
    extra: dict[str, Scalar | None] = {
        "orchestrator": link.orchestrator,
        "orchestrator_agent_id": link.orchestrator_agent_id,
    }
    if link.parent_session_id:
        extra["parent_session_id"] = link.parent_session_id
    if link.parent_orchestrator_agent_id:
        extra["parent_orchestrator_agent_id"] = link.parent_orchestrator_agent_id
    if link.parent_orchestrator_host:
        extra["parent_orchestrator_host"] = link.parent_orchestrator_host
    return replace(session, properties={**session.properties, **extra})
