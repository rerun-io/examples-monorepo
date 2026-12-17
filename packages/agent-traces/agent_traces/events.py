"""Provider-neutral events at the parser, turn, and recording boundaries."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

Scalar: TypeAlias = str | int | float | bool
ToolKind: TypeAlias = Literal["shell", "file_read", "file_edit", "web_search", "mcp", "subagent", "plan", "image", "other"]
AgentRelation: TypeAlias = Literal["subagent", "workflow", "swarm", "other"]


@dataclass(frozen=True, slots=True)
class Prompt:
    """One visible user text block."""

    text: str
    """Full text."""
    role: Literal["human", "injected", "compaction"] = "human"
    """Author role; only human text starts a turn."""


@dataclass(frozen=True, slots=True)
class AssistantText:
    """One visible assistant text block."""

    text: str
    """Full text."""


@dataclass(frozen=True, slots=True)
class Thinking:
    """Reasoning text or an encrypted-content placeholder."""

    text: str
    """Display text; encrypted content is never decoded."""


def redacted(n_bytes: int | None, *, kind: Literal["reasoning", "payload"] = "reasoning") -> str:
    """Show the kind and size of opaque content without decoding it."""
    size: str = f"{n_bytes} bytes" if n_bytes is not None else "size unknown"
    return f"<encrypted {kind}, {size}>"


def redacted_image(n_bytes: int) -> str:
    """Point to emitted media without repeating its encoded bytes."""
    return f"<image {n_bytes} bytes, stored as media/images>"


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One native tool invocation."""

    name: str
    """Native tool name, with MCP names mapped to mcp/server/tool."""
    call_id: str
    """Provider call identifier."""
    input_json: str
    """Uninterpreted arguments."""
    kind: ToolKind
    """Shared tool category."""
    display_name: str = ""
    """Original name for display when it differs from the entity name."""


@dataclass(frozen=True, slots=True)
class ToolResult:
    """One completed tool response."""

    name: str
    """Native tool entity suffix."""
    call_id: str
    """Provider call identifier."""
    text: str
    """Full result text."""
    raw_json: str
    """Uninterpreted provider result metadata."""
    kind: ToolKind
    """Shared tool category."""
    elapsed_ms: float | None
    """Elapsed execution time, absent when unknown."""
    is_error: bool = False
    """Whether execution failed."""
    agent_id: str = ""
    """Child agent identifier if present."""


@dataclass(frozen=True, slots=True)
class ContextText:
    """Instructions and environment context shown separately from conversation."""

    kind: str
    """Context category."""
    text: str
    """Full context text."""


@dataclass(frozen=True, slots=True)
class InterAgent:
    """A message between agents."""

    text: str
    """Full message text."""


@dataclass(frozen=True, slots=True)
class Execution:
    """A native execution detail, separate from a model tool call."""

    kind: str
    """Execution category."""
    item_id: str
    """Native item identity."""
    text: str
    """Full output text."""
    input_json: str
    """Native input fields."""
    raw_json: str
    """Native metadata without duplicated output."""
    call_id: str = ""
    """Model call identity only when explicitly present."""
    is_error: bool = False
    """Whether execution failed."""


@dataclass(frozen=True, slots=True)
class Image:
    """Encoded image bytes."""

    blob: bytes
    """Decoded file bytes."""
    media_type: str
    """Image MIME type."""
    call_id: str = ""
    """Originating tool call, if any."""
    source: Literal["tool_result", "user"] = "user"
    """Image origin."""


@dataclass(frozen=True, slots=True)
class Lifecycle:
    """A visible lifecycle row."""

    name: str
    """Entity suffix."""
    text: str = ""
    """Display text."""
    level: str = "INFO"
    """Severity."""


@dataclass(frozen=True, slots=True)
class Usage:
    """Provider token counters; None means the provider does not report a field."""

    input_tokens: int | None = None
    """Input tokens."""
    output_tokens: int | None = None
    """Output tokens."""
    cache_read_tokens: int | None = None
    """Tokens read from cache."""
    cache_creation_tokens: int | None = None
    """Tokens written to cache."""
    thinking_tokens: int | None = None
    """Reasoning output tokens."""
    cache_creation_5m_tokens: int | None = None
    """Tokens written to the five-minute cache."""
    cache_creation_1h_tokens: int | None = None
    """Tokens written to the one-hour cache."""

    def reported_items(self) -> tuple[tuple[str, int], ...]:
        """Return reported (non-None) counters in canonical schema order."""
        pairs: tuple[tuple[str, int | None], ...] = (
            ("input_tokens", self.input_tokens),
            ("output_tokens", self.output_tokens),
            ("cache_read_tokens", self.cache_read_tokens),
            ("cache_creation_tokens", self.cache_creation_tokens),
            ("thinking_tokens", self.thinking_tokens),
            ("cache_creation_5m_tokens", self.cache_creation_5m_tokens),
            ("cache_creation_1h_tokens", self.cache_creation_1h_tokens),
        )
        return tuple((name, value) for name, value in pairs if value is not None)

    def turn_totals(self) -> dict[str, int]:
        """Return the five turn-level token totals with absent counters as zero."""
        return {
            "input_tokens": self.input_tokens or 0,
            "output_tokens": self.output_tokens or 0,
            "cache_read_tokens": self.cache_read_tokens or 0,
            "cache_creation_tokens": self.cache_creation_tokens or 0,
            "thinking_tokens": self.thinking_tokens or 0,
        }

    def add(self, other: "Usage") -> "Usage":
        """Sum two usage records while keeping absent counters None when neither reports them."""
        def sum_opt(a: int | None, b: int | None) -> int | None:
            return None if a is None and b is None else (a or 0) + (b or 0)

        return Usage(
            input_tokens=sum_opt(self.input_tokens, other.input_tokens),
            output_tokens=sum_opt(self.output_tokens, other.output_tokens),
            cache_read_tokens=sum_opt(self.cache_read_tokens, other.cache_read_tokens),
            cache_creation_tokens=sum_opt(self.cache_creation_tokens, other.cache_creation_tokens),
            thinking_tokens=sum_opt(self.thinking_tokens, other.thinking_tokens),
            cache_creation_5m_tokens=sum_opt(self.cache_creation_5m_tokens, other.cache_creation_5m_tokens),
            cache_creation_1h_tokens=sum_opt(self.cache_creation_1h_tokens, other.cache_creation_1h_tokens),
        )


@dataclass(frozen=True, slots=True)
class UsageSample:
    """Per-response counters, deduplicated by the parser."""

    usage: Usage
    """Reported counters."""


@dataclass(frozen=True, slots=True)
class TurnBoundary:
    """Explicit task start or completion."""

    phase: Literal["start", "complete"]
    """Boundary side."""
    duration_ms: float | None = None
    """Provider-reported completion duration; derived turn elapsed uses activity timestamps."""


Payload: TypeAlias = ContextText | InterAgent | Execution | Prompt | AssistantText | Thinking | ToolCall | ToolResult | Image | Lifecycle | UsageSample | TurnBoundary


@dataclass(frozen=True, slots=True)
class TimedRecord:
    """A neutral payload with source position and flat provenance."""

    payload: Payload
    """Provider-independent event."""
    timestamp_ns: int
    """Unix nanoseconds."""
    file_index: int
    """Zero-based source line."""
    extras: dict[str, Scalar] = field(default_factory=dict)
    """Provider metadata, excluding typed provenance fields."""
    turn_id: str = ""
    """Explicit turn identifier, when supplied by the provider."""
    prompt_id: str = ""
    """Prompt identity carried by a turn start."""
    message_id: str = ""
    """Assistant message identity, independent of token usage."""
    model: str = ""
    """Model in force."""
    effort: str = ""
    """Reasoning effort in force."""
    agent_id: str = ""
    """Child identity assigned by the provider-neutral row builder."""


@dataclass(frozen=True, slots=True)
class AgentMetadata:
    """Lineage and optional provider labels for one folded child agent."""

    agent_type: str = ""
    """Provider role or agent type."""
    description: str = ""
    """Provider description, nickname or child title."""
    parent_agent_id: str = ""
    """Parent agent identifier; empty string means direct child of the main agent."""
    spawn_call_id: str = ""
    """Parent tool call identifier that spawned this child, when known."""
    relation: AgentRelation = "subagent"
    """How this child relates to its parent."""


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


@dataclass(frozen=True, slots=True)
class Session:
    """Shared recording metadata and neutral main and child events."""

    session_id: str
    """Provider session identifier."""
    profile: str
    """Home name without its leading dot."""
    source_path: Path
    """Main transcript path."""
    main: list[TimedRecord]
    """Main neutral events."""
    subagents: dict[str, list[TimedRecord]]
    """Child events keyed by thread identifier."""
    skipped: Counter[str]
    """Omitted records by reason."""
    agent: Literal["claude", "codex", "antigravity", "opencode"] = "claude"
    """Provider."""
    source_sha256: str = ""
    """Fingerprint of transcript inputs and consumed extra inputs."""
    extra_inputs: dict[str, str] = field(default_factory=dict)
    """Resolved local image paths and hashes of the bytes consumed (or missing)."""
    properties: dict[str, Scalar | None] = field(default_factory=dict)
    """Provider facts written as recording properties without interpretation."""
    agent_metadata: dict[str, AgentMetadata] = field(default_factory=dict)
    """Available child labels keyed by the original agent identifier."""


def mcp_tool_path(server: str, tool: str) -> str:
    """Build the canonical `mcp/<server>/<tool>` entity path."""
    return f"mcp/{server}/{tool}"


def tool_path(name: str) -> str:
    """Map a model MCP tool name to its shared server/tool entity path."""
    parts: list[str] = name.split("__", 2)
    return mcp_tool_path(parts[1], parts[2]) if len(parts) == 3 and parts[0] == "mcp" else name


def classify_tool(
    name: str,
    native_kinds: Mapping[str, ToolKind],
    *,
    mcp_prefixes: tuple[str, ...] = ("mcp/", "mcp__"),
    strip_namespace: bool = False,
) -> ToolKind:
    """Map a native or MCP tool name to the shared kind vocabulary."""
    if mcp_prefixes and name.startswith(mcp_prefixes):
        return "mcp"
    lookup: str = name.rsplit(".", 1)[-1] if strip_namespace else name
    return native_kinds.get(lookup, "other")
