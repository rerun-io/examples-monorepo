"""Antigravity CLI (agy) conversations into provider-neutral recording events.

Each conversation keeps a step log at `brain/<id>/.system_generated/logs/transcript_full.jsonl`. The per-conversation
`conversations/<id>.db` holds the same steps as undocumented protobuf, so only the JSONL log is read. Parent links,
titles and workspaces come from `conversation_summaries.db`, read from a private copy.
"""

import hashlib
import sqlite3
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

import orjson
from serde import field, from_dict, serde

from agent_traces import events as ev
from agent_traces.sources import (
    AgentForest,
    Discovery,
    SessionSource,
    SqliteSnapshot,
    fingerprint,
    fold_agent_tree,
    iter_jsonl,
    passthrough_field,
)
from agent_traces.timestamps import parse_timestamp_ns

TRANSCRIPT: Path = Path(".system_generated/logs/transcript_full.jsonl")
"""Full step log inside a brain directory; `transcript.jsonl` and `chunks/` hold truncated copies."""
NO_TRANSCRIPT: str = "no_transcript"
"""A conversation that left no step log, only its protobuf database."""

TOOL_KINDS: dict[str, ev.ToolKind] = {
    "run_command": "shell",
    "read_file": "file_read",
    "edit_file": "file_edit",
    "write_file": "file_edit",
    "search_web": "web_search",
    "call_mcp_tool": "mcp",
    "invoke_subagent": "subagent",
    "define_subagent": "subagent",
    "manage_subagents": "subagent",
    "send_message": "subagent",
    "swarm": "subagent",
    "run_workflow": "subagent",
    "update_steps": "plan",
    "manage_task": "plan",
    "generate_image": "image",
}
"""Native tool names mapped to the shared kind vocabulary."""
FAILED_STATUSES: frozenset[str] = frozenset({"ERROR", "INVALID", "CANCELED"})


@serde
@dataclass(frozen=True, slots=True)
class ToolCallSpec:
    """One requested tool call; agy gives it no identifier."""

    name: str
    """Native tool name."""
    args: dict[str, object] = passthrough_field(default_factory=dict)
    """Arguments, kept uninterpreted."""


@serde
@dataclass(frozen=True, slots=True)
class Media:
    """A media reference attached to a step."""

    mime_type: str = ""
    """MIME type."""
    uri: str = ""
    """Location of the bytes, not inlined."""


@serde
@dataclass(frozen=True, slots=True)
class Step:
    """One transcript line; unknown fields are allowed because the format is not ours."""

    step_index: int
    """Position in the conversation."""
    type: str
    """Step kind, such as USER_INPUT or PLANNER_RESPONSE."""
    created_at: str
    """UTC timestamp with whole seconds."""
    source: str = ""
    """USER_EXPLICIT, MODEL or SYSTEM."""
    status: str = ""
    """DONE, RUNNING, ERROR, CANCELED or INVALID."""
    content: str = ""
    """Visible text or tool output."""
    thinking: str = ""
    """Model reasoning text."""
    error: str = ""
    """Error text."""
    model: str = ""
    """Model that produced a response."""
    exit_code: int | None = None
    """Command exit status for tool results."""
    input_tokens: int | None = None
    """Uncached input tokens."""
    output_tokens: int | None = None
    """Output tokens."""
    cache_read_tokens: int | None = None
    """Input tokens read from cache."""
    tool_calls: list[ToolCallSpec] = field(default_factory=list)
    """Requested calls, answered in order by the following GENERIC steps."""
    media: list[Media] = field(default_factory=list)
    """Attached media references."""


@dataclass(frozen=True, slots=True)
class Summary:
    """Facts from the shared summaries table."""

    title: str = ""
    """Conversation title."""
    workspace: str = ""
    """First workspace folder."""
    parent: str = ""
    """Parent conversation for subagents."""


def tool_name(call: ToolCallSpec) -> str:
    """Name MCP calls by server and tool, like the other providers."""
    server: object = call.args.get("ServerName")
    tool: object = call.args.get("ToolName")
    if call.name == "call_mcp_tool" and isinstance(server, str) and isinstance(tool, str):
        return f"mcp/{server}/{tool}"
    return call.name


def tool_kind(name: str) -> ev.ToolKind:
    """Map a native or MCP name to the shared vocabulary."""
    return "mcp" if name.startswith(("mcp/", "mcp_")) else TOOL_KINDS.get(name, "other")


def read_summaries(home: Path) -> dict[str, Summary]:
    """Read titles, workspaces and parent links; a home without the table has none."""
    database: Path = home / "conversation_summaries.db"
    if not database.is_file():
        return {}
    summaries: dict[str, Summary] = {}
    with SqliteSnapshot(database) as connection:
        try:
            rows: list[tuple[str, str, str, str]] = connection.execute(
                "select conversation_id, title, workspace_uris, parent_conversation_id from conversation_summaries").fetchall()
        except sqlite3.Error as error:
            raise ValueError(f"{database}: unexpected summaries schema ({error})") from None
    for conversation_id, title, uris, parent in rows:
        try:
            decoded: object = orjson.loads(uris) if uris else []
        except orjson.JSONDecodeError:
            decoded = []  # A damaged row loses only its workspace, not the whole home.
        first: str = decoded[0] if isinstance(decoded, list) and decoded and isinstance(decoded[0], str) else ""
        summaries[conversation_id] = Summary(title or "", unquote(urlparse(first).path) if first else "", parent or "")
    return summaries


def is_home(home: Path) -> bool:
    """Whether this directory has the agy brain layout."""
    return (home / "brain").is_dir()


def matches_file(path: Path) -> bool:
    """Claim agy step logs by their filename."""
    return path.name == TRANSCRIPT.name


def discover(home: Path) -> Discovery:
    """Find conversations with a step log and fold subagents under their parent."""
    result: Discovery = Discovery()
    summaries: dict[str, Summary] = read_summaries(home)
    transcripts: dict[str, Path] = {}
    for directory in sorted((home / "brain").iterdir()):
        if not directory.is_dir():
            continue
        if (directory / TRANSCRIPT).is_file():
            transcripts[directory.name] = (directory / TRANSCRIPT).resolve()
        else:
            result.skipped[directory] = NO_TRANSCRIPT
    forest: AgentForest[str] = fold_agent_tree(transcripts, lambda cid: summaries.get(cid, Summary()).parent or None)
    for cycle_id in forest.cycles:
        result.failed[transcripts[cycle_id]] = "parent cycle in conversation summaries"
    profile: str = home.name.lstrip(".")
    for tree in forest.trees.values():
        try:
            result.sessions.append(conversation_source(tree, transcripts, summaries, profile))
        except (OSError, ValueError) as error:  # one vanished transcript fails its own tree, not the home
            result.failed[transcripts[tree[0]]] = str(error)
    return result


def conversation_source(tree: tuple[str, ...], transcripts: dict[str, Path],
                        summaries: dict[str, Summary], profile: str) -> SessionSource:
    """Inventory a conversation and all its descendants."""
    conversation_id: str = tree[0]
    inputs: tuple[Path, ...] = tuple(transcripts[identity] for identity in tree)
    tree_summaries: dict[str, Summary] = {identity: summaries.get(identity, Summary()) for identity in tree}
    summary: Summary = tree_summaries[conversation_id]
    meta_payload: list[tuple[str, str, str, str]] = [
        (identity, tree_summaries[identity].title, tree_summaries[identity].workspace, tree_summaries[identity].parent)
        for identity in tree
    ]
    meta_digest: str = hashlib.sha256(orjson.dumps(meta_payload)).hexdigest() if any(
        item[1] or item[2] or item[3] for item in meta_payload
    ) else ""
    def _fingerprint() -> str:
        base: str = fingerprint(inputs)
        if not meta_digest:
            return base
        return hashlib.sha256(base.encode() + b"\0" + meta_digest.encode()).hexdigest()

    return SessionSource(
        conversation_id, inputs[0], inputs,
        lambda: parse_conversation(tree, inputs, tree_summaries, profile),
        _fingerprint, max(path.stat().st_mtime for path in inputs),
        project=summary.workspace, folded_count=len(inputs) - 1,
    )


def session_source(path: Path) -> SessionSource:
    """Resolve one conversation from its transcript path, with its home's subagents."""
    transcript: Path = path.expanduser().resolve()
    n_parts: int = len(TRANSCRIPT.parts)
    if len(transcript.parents) <= n_parts + 1:
        raise ValueError(f"{path}: not an agy brain/<id>/{TRANSCRIPT} file")
    brain_dir: Path = transcript.parents[n_parts]
    home: Path = brain_dir.parent
    conversation_id: str = transcript.parents[n_parts - 1].name
    expected: Path = home / "brain" / conversation_id / TRANSCRIPT
    if transcript != expected or not is_home(home):
        raise ValueError(f"{path}: not an agy brain/<id>/{TRANSCRIPT} file")
    for source in discover(home).sessions:
        if source.session_id == conversation_id and source.main == transcript:
            return source
    raise ValueError(f"{path}: conversation is a subagent; convert its parent")


def _extract_spawned_conversation_id(text: str) -> str:
    """Extract `conversationId` from an `invoke_subagent` tool result payload when present."""
    start: int = text.find("{")
    end: int = text.rfind("}")
    if start < 0 or end <= start:
        return ""
    try:
        parsed: object = orjson.loads(text[start:end + 1])
    except orjson.JSONDecodeError:
        return ""
    if isinstance(parsed, dict) and isinstance(parsed.get("conversationId"), str):
        return parsed["conversationId"]
    return ""


def parse_conversation(tree: tuple[str, ...], inputs: tuple[Path, ...], summaries: dict[str, Summary], profile: str) -> ev.Session:
    """Parse the main conversation and each folded subagent."""
    skipped: Counter[str] = Counter()
    models: set[str] = set()
    parsed: list[list[ev.TimedRecord]] = [interpret(path, skipped, models) for path in inputs]
    root_id: str = tree[0]
    summary: Summary = summaries.get(root_id, Summary())
    subagents: dict[str, list[ev.TimedRecord]] = dict(zip(tree[1:], parsed[1:], strict=True))
    # Call ids repeat across transcripts, so a child's spawn call counts only from its summary parent's own transcript.
    batches: dict[str, list[ev.TimedRecord]] = dict(zip(tree, parsed, strict=True))
    spawn_calls: dict[str, str] = {}
    for parent_key, records_batch in batches.items():
        for record in records_batch:
            if isinstance(record.payload, ev.ToolResult) and record.payload.name == "invoke_subagent" and record.payload.call_id:
                child_id: str = _extract_spawned_conversation_id(record.payload.text)
                if child_id in subagents and summaries.get(child_id, Summary()).parent == parent_key:
                    spawn_calls.setdefault(child_id, record.payload.call_id)
    agent_metadata: dict[str, ev.AgentMetadata] = {}
    for child_id in tree[1:]:
        child_summary: Summary = summaries.get(child_id, Summary())
        parent_id: str = child_summary.parent
        if parent_id == root_id or parent_id not in subagents:
            parent_id = ""
        agent_metadata[child_id] = ev.AgentMetadata(
            description=child_summary.title,
            parent_agent_id=parent_id,
            spawn_call_id=spawn_calls.get(child_id, ""),
            relation="subagent",
        )
    return ev.Session(
        root_id, profile, inputs[0], parsed[0], subagents, skipped, agent="antigravity",
        properties={"title": summary.title, "cwd": summary.workspace, "models": ",".join(sorted(models))},
        agent_metadata=agent_metadata,
    )


def _decode_step(raw: dict[str, object], index: int) -> tuple[Step, int]:
    """Decode one step and validate its timestamp inside the JSONL recovery boundary."""
    step: Step = from_dict(Step, raw)
    return step, parse_timestamp_ns(step.created_at)


def _step_usage(step: Step) -> ev.UsageSample:
    """Convert step token counters into a shared usage sample."""
    return ev.UsageSample(ev.Usage(input_tokens=step.input_tokens, output_tokens=step.output_tokens, cache_read_tokens=step.cache_read_tokens))


def interpret(path: Path, skipped: Counter[str], models: set[str]) -> list[ev.TimedRecord]:
    """Map steps to shared events, pairing each tool call with the next result step."""
    records: list[ev.TimedRecord] = []
    pending: deque[tuple[str, str]] = deque()
    model: str = ""
    for step, stamp in iter_jsonl(path, _decode_step, skipped=skipped):
        model = step.model or model
        if step.model:
            models.add(step.model)
        if step.media:
            skipped["media_reference"] += len(step.media)
        extras: dict[str, ev.Scalar] = {"step_index": step.step_index, "status": step.status}
        turn_id: str = ""
        message_id: str = ""
        payloads: list[ev.Payload] = []
        match step.type:
            case "USER_INPUT":
                turn_id = f"step-{step.step_index}"
                payloads = [ev.TurnBoundary("start"), ev.Prompt(step.content)]
            case "PLANNER_RESPONSE":
                pending.clear()  # An interrupted response leaves its calls unanswered.
                message_id = f"step-{step.step_index}"
                payloads = [ev.Thinking(step.thinking)] if step.thinking else []
                payloads += [ev.AssistantText(step.content)] if step.content else []
                for position, call in enumerate(step.tool_calls):
                    call_id: str = f"{step.step_index}.{position}"
                    name: str = tool_name(call)
                    pending.append((call_id, name))
                    payloads.append(ev.ToolCall(name, call_id, orjson.dumps(call.args).decode(), tool_kind(name)))
                payloads += [_step_usage(step)]
                payloads += [ev.Lifecycle("api_errors", step.error, "ERROR")] if step.error else []
            case "GENERIC":
                if not pending:
                    skipped["unpaired_tool_result"] += 1
                    continue
                call_id, name = pending.popleft()
                native: dict[str, object] = {"status": step.status, "exit_code": step.exit_code, "media": [{"mime_type": m.mime_type, "uri": m.uri} for m in step.media]}
                payloads = [ev.ToolResult(name, call_id, step.content or step.error, orjson.dumps(native).decode(), tool_kind(name), None,
                                          is_error=step.status in FAILED_STATUSES or bool(step.error))]
            case "SYSTEM_MESSAGE":
                payloads = [ev.Prompt(step.content, role="injected")]
            case "CHECKPOINT":
                payloads = [ev.Prompt(step.content, role="compaction"), _step_usage(step)]
            case "ERROR_MESSAGE":
                payloads = [ev.Lifecycle("api_errors", step.error or step.content, "ERROR")]
            case _:
                skipped[f"unknown_step:{step.type}"] += 1
        records += [ev.TimedRecord(payload, stamp, step.step_index, extras, turn_id=turn_id, message_id=message_id, model=model)
                    for payload in payloads]
    return records
