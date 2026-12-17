"""opencode sessions from its SQLite store into provider-neutral recording events.

All sessions live in `opencode.db` under the data home (`~/.local/share/opencode`). The current schema keeps
`session_v2`, `session_message` (JSON `data` per message, ordered by `seq`) and `session_part` (parts of messages
whose inline `content` is empty). The legacy `session`/`message`/`part` tables were migrated into these on every
host checked, so only the current tables are read, always from a private copy.
"""

import hashlib
import sqlite3
from collections import Counter
from dataclasses import astuple, dataclass
from pathlib import Path

import orjson
from serde import SerdeError, field, from_dict, serde

from agent_traces import events as ev
from agent_traces.sources import Discovery, SessionSource, sqlite_snapshot
from agent_traces.timestamps import milliseconds_to_ns

DATABASE: str = "opencode.db"
V1_SCHEMA: str = "opencode_v1_schema"
"""A database from before the session_v2 tables."""

TOOL_KINDS: dict[str, ev.ToolKind] = {
    "bash": "shell",
    "shell": "shell",
    "read": "file_read",
    "grep": "file_read",
    "glob": "file_read",
    "list": "file_read",
    "edit": "file_edit",
    "write": "file_edit",
    "patch": "file_edit",
    "multiedit": "file_edit",
    "webfetch": "web_search",
    "websearch": "web_search",
    "codesearch": "web_search",
    "task": "subagent",
    "todowrite": "plan",
    "todoread": "plan",
}
"""Built-in tool names mapped to the shared kind vocabulary; MCP tools are named `<server>_<tool>`."""


def passthrough() -> object:
    """Keep a field uninterpreted at the decoding boundary."""
    return field(default=None, serializer=lambda value: value, deserializer=lambda value: value)


@serde
@dataclass(frozen=True, slots=True)
class Times:
    """Millisecond Unix times."""

    created: int | None = None
    """Start."""
    completed: int | None = None
    """End."""
    ran: int | None = None
    """Tool execution start."""


@serde
@dataclass(frozen=True, slots=True)
class ModelRef:
    """Model in force."""

    id: str = ""
    """Model name."""
    variant: str = ""
    """Reasoning variant, recorded as effort."""


@serde
@dataclass(frozen=True, slots=True)
class Cache:
    """Cache token counters."""

    read: int | None = None
    """Tokens read from cache."""
    write: int | None = None
    """Tokens written to cache."""


@serde
@dataclass(frozen=True, slots=True)
class Tokens:
    """Per-message token counters; input excludes cached tokens."""

    input: int | None = None
    """Uncached input."""
    output: int | None = None
    """Output."""
    reasoning: int | None = None
    """Reasoning output."""
    cache: Cache = field(default_factory=Cache)
    """Cache counters."""


@serde
@dataclass(frozen=True, slots=True)
class ErrorInfo:
    """A message or tool error."""

    type: str = ""
    """Error category."""
    message: str = ""
    """Error text."""


@serde
@dataclass(frozen=True, slots=True)
class OutputItem:
    """One tool output item: text, or a file reference that is not inlined."""

    type: str
    """text or file."""
    text: str = ""
    """Output text."""
    mime: str = ""
    """File MIME type."""
    name: str = ""
    """File name."""


@serde
@dataclass(frozen=True, slots=True)
class ToolState:
    """Tool execution state."""

    status: str = ""
    """completed, error, running or pending."""
    input: object = passthrough()
    """Arguments, kept uninterpreted."""
    content: list[OutputItem] = field(default_factory=list)
    """Output items."""
    metadata: object = passthrough()
    """Tool metadata, kept uninterpreted."""
    error: ErrorInfo | None = None
    """Failure."""


@serde
@dataclass(frozen=True, slots=True)
class ContentItem:
    """One assistant content item (inline or a session_part row)."""

    type: str
    """text, reasoning or tool."""
    text: str = ""
    """Text or reasoning."""
    id: str = ""
    """Tool call id."""
    name: str = ""
    """Tool name."""
    time: Times = field(default_factory=Times)
    """Item times."""
    state: ToolState | None = None
    """Tool state."""


@serde
@dataclass(frozen=True, slots=True)
class MessageData:
    """The JSON `data` of one message; which fields are set depends on its type."""

    text: str = ""
    """User, system or synthetic text."""
    agent: str = ""
    """Agent name."""
    previous: object = passthrough()
    """Previous agent name or model on a switch."""
    model: ModelRef | None = None
    """Model in force."""
    content: list[ContentItem] = field(default_factory=list)
    """Inline assistant content."""
    tokens: Tokens | None = None
    """Token counters."""
    time: Times = field(default_factory=Times)
    """Message times."""
    error: ErrorInfo | None = None
    """Message error."""
    outcome: str = ""
    """Idle outcome."""


@dataclass(frozen=True, slots=True)
class SessionRow:
    """One session_v2 row."""

    session_id: str
    """Session id."""
    parent_id: str
    """Parent session for subagents, else empty."""
    directory: str
    """Working directory."""
    title: str
    """Title."""
    version: str
    """opencode version."""
    cost: float
    """Total cost in USD."""


@dataclass(frozen=True, slots=True)
class MessageRow:
    """One session_message row with its streamed parts."""

    message_id: str
    """Message id."""
    kind: str
    """Message type."""
    seq: int
    """Order in the session."""
    time_created: int
    """Millisecond Unix time."""
    data: bytes
    """Raw JSON, decoded at parse time."""
    parts: tuple[bytes, ...]
    """Raw JSON of session_part rows in ordinal order."""


def tool_kind(name: str) -> ev.ToolKind:
    """Map a built-in name to the shared vocabulary; other names stay `other`."""
    return TOOL_KINDS.get(name, "other")


def is_home(home: Path) -> bool:
    """Whether this directory is an opencode data home."""
    return (home / DATABASE).is_file()


def read_rows(database: Path, result: Discovery) -> tuple[dict[str, SessionRow], dict[str, list[MessageRow]]]:
    """Read the current tables from one private copy."""
    with sqlite_snapshot(database) as connection:
        try:
            tables: set[str] = {name for (name,) in connection.execute("select name from sqlite_master where type = 'table'")}
            if "session_v2" not in tables:
                if "session" in tables:
                    result.skipped[database] = V1_SCHEMA
                return {}, {}
            sessions: dict[str, SessionRow] = {
                row[0]: SessionRow(row[0], row[1] or "", row[2], row[3] or "", row[4], float(row[5] or 0.0))
                for row in connection.execute("select id, parent_id, directory, title, version, cost from session_v2")}
            parts: dict[str, list[bytes]] = {}
            if "session_part" in tables:
                for message_id, data in connection.execute("select message_id, data from session_part order by message_id, ordinal"):
                    parts.setdefault(message_id, []).append(data.encode())
            messages: dict[str, list[MessageRow]] = {}
            for message_id, session_id, kind, seq, time_created, data in connection.execute(
                    "select id, session_id, type, seq, time_created, data from session_message order by session_id, seq"):
                messages.setdefault(session_id, []).append(MessageRow(message_id, kind, seq, time_created, data.encode(), tuple(parts.get(message_id, ()))))
        except sqlite3.Error as error:
            raise ValueError(f"{database}: unexpected opencode schema ({error})") from None
    return sessions, messages


def discover(home: Path) -> Discovery:
    """Read every session once, fold subagents under their root, and hash each tree's rows."""
    result: Discovery = Discovery()
    database: Path = (home / DATABASE).resolve()
    sessions, messages = read_rows(database, result)
    children: dict[str, list[str]] = {}
    for row in sessions.values():
        if row.parent_id in sessions:
            children.setdefault(row.parent_id, []).append(row.session_id)
    for row in sessions.values():
        if row.parent_id in sessions:
            continue
        tree: list[str] = [row.session_id]
        for current in tree:
            tree.extend(sorted(children.get(current, [])))
        digest = hashlib.sha256()
        for session_id in tree:
            digest.update(orjson.dumps(astuple(sessions[session_id])))
            for message in messages.get(session_id, []):
                digest.update(message.message_id.encode() + b"\0" + message.data + b"\0" + b"\0".join(message.parts))
        trees: dict[str, list[MessageRow]] = {session_id: messages.get(session_id, []) for session_id in tree}
        result.sessions.append(SessionSource(
            row.session_id, database, (database,), lambda tree=tree, trees=trees: parse_tree(database, [sessions[i] for i in tree], trees),
            project=row.directory, digest=digest.hexdigest()))
    return result


def session_source(path: Path) -> SessionSource:
    """One database holds every session, so a single file cannot name one."""
    raise ValueError(f"{path}: an opencode database holds every session; use agent-traces-convert-all --home {path.parent} --session-id <id>")


def parse_tree(database: Path, rows: list[SessionRow], trees: dict[str, list[MessageRow]]) -> ev.Session:
    """Parse a root session and its folded subagents."""
    skipped: Counter[str] = Counter()
    models: set[str] = set()
    parsed: dict[str, list[ev.TimedRecord]] = {row.session_id: interpret(trees[row.session_id], skipped, models) for row in rows}
    root: SessionRow = rows[0]
    return ev.Session(
        root.session_id, "opencode", database, parsed[root.session_id], {row.session_id: parsed[row.session_id] for row in rows[1:]}, skipped,
        agent="opencode",
        properties={"title": root.title, "cwd": root.directory, "models": ",".join(sorted(models)),
                    "cli_versions": ",".join(sorted({row.version for row in rows})), "total_cost_usd": root.cost},
    )


def _tool_payloads(item: ContentItem, stamp: int, skipped: Counter[str]) -> list[tuple[ev.Payload, int]]:
    """Convert one completed or pending opencode tool item into neutral call/result payloads."""
    state: ToolState | None = item.state
    if state is None:
        return []
    kind: ev.ToolKind = tool_kind(item.name)
    out: list[tuple[ev.Payload, int]] = [(ev.ToolCall(item.name, item.id, orjson.dumps(state.input).decode(), kind), stamp)]
    if state.status not in {"completed", "error"}:
        skipped["unfinished_tool"] += 1
        return out
    files: list[OutputItem] = [output for output in state.content if output.type != "text"]
    if files:
        skipped["tool_file_output"] += len(files)
    text: str = "\n".join(output.text for output in state.content if output.type == "text")
    if state.error is not None:
        text = "\n".join(filter(None, (text, state.error.message)))
    metadata: object = state.metadata
    if isinstance(metadata, dict):
        metadata = {key: value for key, value in metadata.items() if key != "output"}  # Same text as the output items.
    native: dict[str, object] = {"status": state.status, "metadata": metadata,
                                 "error": {"type": state.error.type} if state.error else None,
                                 "files": [{"type": f.type, "mime": f.mime, "name": f.name} for f in files]}
    began: int | None = item.time.ran if item.time.ran is not None else item.time.created
    elapsed: float | None = float(item.time.completed - began) if item.time.completed is not None and began is not None else None
    completed_stamp: int = milliseconds_to_ns(item.time.completed) if item.time.completed is not None else stamp
    out.append((ev.ToolResult(item.name, item.id, text, orjson.dumps(native).decode(), kind, elapsed, is_error=state.status == "error"), completed_stamp))
    return out


def interpret(messages: list[MessageRow], skipped: Counter[str], models: set[str]) -> list[ev.TimedRecord]:
    """Map messages and their content items to shared events at their own times."""
    records: list[ev.TimedRecord] = []
    for message in messages:
        try:
            data: MessageData = from_dict(MessageData, orjson.loads(message.data))
            content: list[ContentItem] = data.content or [from_dict(ContentItem, orjson.loads(part)) for part in message.parts]
        except (orjson.JSONDecodeError, SerdeError, ValueError) as error:
            raise ValueError(f"message seq={message.seq} kind={message.kind}: invalid structure ({type(error).__name__})") from None
        model: str = data.model.id if data.model else ""
        effort: str = data.model.variant if data.model else ""
        if model and message.kind == "assistant":
            models.add(model)
        start: int = milliseconds_to_ns(message.time_created)

        def add(payload: ev.Payload, stamp: int = start, turn_id: str = "", message: MessageRow = message, model: str = model, effort: str = effort) -> None:
            """Stamp one payload with this message's provenance."""
            records.append(ev.TimedRecord(payload, stamp, message.seq, {"message_type": message.kind}, turn_id=turn_id,
                                          message_id=message.message_id, model=model, effort=effort))

        match message.kind:
            case "user":
                add(ev.TurnBoundary("start"), turn_id=message.message_id)
                add(ev.Prompt(data.text), turn_id=message.message_id)
            case "system":
                add(ev.ContextText("system", data.text))
            case "synthetic":
                add(ev.Prompt(data.text, role="injected"))
            case "assistant":
                for item in content:
                    stamp: int = milliseconds_to_ns(item.time.created) if item.time.created is not None else start
                    match item.type:
                        case "text":
                            add(ev.AssistantText(item.text), stamp)
                        case "reasoning":
                            add(ev.Thinking(item.text), stamp)
                        case "tool" if item.state is not None:
                            for payload, payload_stamp in _tool_payloads(item, stamp, skipped):
                                add(payload, payload_stamp)
                        case _:
                            skipped[f"unknown_content:{item.type}"] += 1
                end: int = milliseconds_to_ns(data.time.completed) if data.time.completed is not None else start
                if data.tokens is not None:
                    tokens: Tokens = data.tokens
                    add(ev.UsageSample(ev.Usage(input_tokens=tokens.input, output_tokens=tokens.output, cache_read_tokens=tokens.cache.read,
                                                cache_creation_tokens=tokens.cache.write, thinking_tokens=tokens.reasoning)), end)
                if data.error is not None:
                    add(ev.Lifecycle("api_errors", f"{data.error.type}: {data.error.message}", "ERROR"), end)
            case "agent-switched":
                add(ev.Lifecycle("agent_switched", f"{data.previous} -> {data.agent}"))
            case "model-switched":
                previous: object = data.previous
                add(ev.Lifecycle("model_switched", f"{previous.get('id', '') if isinstance(previous, dict) else ''} -> {model}"))
            case "idle":
                add(ev.Lifecycle("idle", data.outcome + (f" {data.error.type}: {data.error.message}" if data.error else ""),
                                 "ERROR" if data.error else "INFO"))
            case _:
                skipped[f"unknown_message:{message.kind}"] += 1
    return records
