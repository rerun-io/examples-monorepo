"""Antigravity CLI (agy) conversations from synthetic brain transcripts."""

import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import orjson
import pytest

from agent_traces import antigravity, events, providers
from agent_traces.apis.convert_all import Config as ConvertAllConfig
from agent_traces.apis.convert_all import main as convert_all_main
from agent_traces.rerun_log import write_session_rrd
from tests.conftest import agent_rows, read_entities


@dataclass(slots=True)
class StepWriter:
    """Synthetic agy steps, one per whole second, with no private data."""

    home: Path
    """Antigravity CLI home."""
    conversation_id: str
    """Brain directory name."""
    index: int = 0
    """Next step index and timestamp offset."""

    @property
    def path(self) -> Path:
        """The full transcript of this conversation."""
        return self.home / "brain" / self.conversation_id / ".system_generated/logs/transcript_full.jsonl"

    def add(self, step_type: str, source: str = "MODEL", status: str = "DONE", **fields: object) -> None:
        """Append one step with the common keys."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stamp: str = (datetime(2026, 12, 1, 9, tzinfo=UTC) + timedelta(seconds=self.index)).strftime("%Y-%m-%dT%H:%M:%SZ")
        record: dict[str, object] = {"step_index": self.index, "source": source, "type": step_type, "status": status, "created_at": stamp, **fields}
        with self.path.open("ab") as stream:
            stream.write(orjson.dumps(record) + b"\n")
        self.index += 1


def write_summaries(home: Path, rows: list[tuple[str, str, str, str]]) -> None:
    """Create or replace the summaries table with only the columns the reader uses."""
    with closing(sqlite3.connect(home / "conversation_summaries.db")) as db, db:
        db.execute("create table if not exists conversation_summaries (conversation_id text primary key, title text, workspace_uris text, parent_conversation_id text)")
        db.execute("delete from conversation_summaries")
        db.executemany("insert into conversation_summaries values (?, ?, ?, ?)", rows)


def basic_conversation(home: Path, conversation_id: str = "conv-main") -> StepWriter:
    """One turn: prompt, a two-call response, both results, a final answer."""
    steps: StepWriter = StepWriter(home, conversation_id)
    steps.add("USER_INPUT", source="USER_EXPLICIT", content="question")
    steps.add("PLANNER_RESPONSE", model="gemini-test", thinking="plan", input_tokens=10, output_tokens=3, cache_read_tokens=100,
              tool_calls=[{"name": "run_command", "args": {"CommandLine": "true"}}, {"name": "read_file", "args": {"Path": "a.txt"}}])
    steps.add("GENERIC", content="ok", exit_code=0)
    steps.add("GENERIC", status="ERROR", content="", error="missing")
    steps.add("PLANNER_RESPONSE", model="gemini-test", content="answer", input_tokens=2, output_tokens=1, cache_read_tokens=110)
    return steps


def test_steps_become_shared_events(tmp_path: Path) -> None:
    """Prompts start turns; tool calls pair with the next result steps in order."""
    home: Path = tmp_path / "antigravity"
    basic_conversation(home)
    session: events.Session = antigravity.session_source(home / "brain/conv-main/.system_generated/logs/transcript_full.jsonl").parse()
    payloads: list[events.Payload] = [record.payload for record in session.main]
    assert session.agent == "antigravity" and session.session_id == "conv-main"
    assert [type(payload).__name__ for payload in payloads] == [
        "TurnBoundary", "Prompt", "Thinking", "ToolCall", "ToolCall", "UsageSample", "ToolResult", "ToolResult", "AssistantText", "UsageSample"]
    calls: list[events.ToolCall] = [payload for payload in payloads if isinstance(payload, events.ToolCall)]
    results: list[events.ToolResult] = [payload for payload in payloads if isinstance(payload, events.ToolResult)]
    assert [(call.name, call.kind) for call in calls] == [("run_command", "shell"), ("read_file", "file_read")]
    assert [result.call_id for result in results] == [call.call_id for call in calls]
    assert [(result.name, result.text, result.is_error) for result in results] == [("run_command", "ok", False), ("read_file", "missing", True)]
    assert payloads[5] == events.UsageSample(events.Usage(input_tokens=10, output_tokens=3, cache_read_tokens=100))
    assert {record.model for record in session.main if isinstance(record.payload, events.UsageSample)} == {"gemini-test"}
    assert session.properties["models"] == "gemini-test"


def test_recording_turns_and_tools(tmp_path: Path) -> None:
    """The shared writer gives one turn with two tool calls and both result rows."""
    home: Path = tmp_path / "antigravity"
    basic_conversation(home)
    session: events.Session = antigravity.discover(home).sessions[0].parse()
    tables = read_entities(write_session_rrd(session, tmp_path / "out.rrd", host="test-host").path)
    assert tables["/turns"]["n_tool_calls"].to_pylist() == [[2]]
    assert tables["/tools"]["phase"].to_pylist() == [["call"], ["call"], ["result"], ["result"]]
    assert tables["/__properties/session"]["agent"].to_pylist() == [["antigravity"]]


def test_other_step_types_and_unpaired_results(tmp_path: Path) -> None:
    """System, checkpoint and error steps keep their text; unknown kinds and orphan results are counted."""
    home: Path = tmp_path / "antigravity"
    steps: StepWriter = StepWriter(home, "conv-main")
    steps.add("USER_INPUT", source="USER_EXPLICIT", content="question")
    steps.add("SYSTEM_MESSAGE", source="SYSTEM", content="notice")
    steps.add("CHECKPOINT", source="SYSTEM", content="summary", input_tokens=5, output_tokens=2, cache_read_tokens=0)
    steps.add("ERROR_MESSAGE", source="SYSTEM", error="quota")
    steps.add("GENERIC", content="stray")
    steps.add("FUTURE_KIND", content="new")
    session: events.Session = antigravity.discover(home).sessions[0].parse()
    payloads: list[events.Payload] = [record.payload for record in session.main]
    assert events.Prompt("notice", role="injected") in payloads
    assert events.Prompt("summary", role="compaction") in payloads
    assert events.UsageSample(events.Usage(input_tokens=5, output_tokens=2, cache_read_tokens=0)) in payloads
    assert events.Lifecycle("api_errors", "quota", "ERROR") in payloads
    assert session.skipped == {"unpaired_tool_result": 1, "unknown_step:FUTURE_KIND": 1}
    tables = read_entities(write_session_rrd(session, tmp_path / "other.rrd").path)
    assert tables["/turns"]["n_assistant_messages"].to_pylist() == [[0]]


def test_mcp_and_subagents(tmp_path: Path) -> None:
    """MCP calls use the shared server/tool path; children fold under their parent from the summaries table."""
    home: Path = tmp_path / "antigravity"
    parent: StepWriter = StepWriter(home, "conv-main")
    parent.add("USER_INPUT", source="USER_EXPLICIT", content="question")
    parent.add("PLANNER_RESPONSE", model="m", input_tokens=1, output_tokens=1, cache_read_tokens=0,
               tool_calls=[{"name": "call_mcp_tool", "args": {"ServerName": "rerun", "ToolName": "viewer_get_state"}},
                           {"name": "invoke_subagent", "args": {"Prompt": "go"}}])
    child: StepWriter = StepWriter(home, "conv-child", index=3)
    child.add("USER_INPUT", source="USER_EXPLICIT", content="go")
    StepWriter(home, "conv-orphan").add("USER_INPUT", source="USER_EXPLICIT", content="alone")
    (home / "brain/conv-empty").mkdir(parents=True)
    write_summaries(home, [("conv-main", "Main", orjson.dumps(["file:///work/repo"]).decode(), ""), ("conv-child", "", "", "conv-main"),
                           ("conv-orphan", "", "", "conv-gone")])
    discovery = antigravity.discover(home)
    assert sorted(source.session_id for source in discovery.sessions) == ["conv-main", "conv-orphan"]
    assert discovery.skipped == {home / "brain/conv-empty": "no_transcript"}
    main = next(source for source in discovery.sessions if source.session_id == "conv-main")
    assert main.project == "/work/repo" and len(main.inputs) == 2 and main.folded_count == 1
    session: events.Session = main.parse()
    calls: list[events.ToolCall] = [record.payload for record in session.main if isinstance(record.payload, events.ToolCall)]
    assert [(call.name, call.kind) for call in calls] == [("mcp/rerun/viewer_get_state", "mcp"), ("invoke_subagent", "subagent")]
    assert list(session.subagents) == ["conv-child"] and session.properties["title"] == "Main"
    tables = read_entities(write_session_rrd(session, tmp_path / "out.rrd").path)
    assert agent_rows(tables["/conversation/user"], "conv-child")["TextLog:text"].to_pylist() == [["[a0] go"]]


def test_batch_detects_home_and_reconverts_changed_children(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """convert-all picks the provider from the brain layout and fingerprints child transcripts."""
    home: Path = tmp_path / "antigravity"
    basic_conversation(home)
    child: StepWriter = StepWriter(home, "conv-child")
    child.add("USER_INPUT", source="USER_EXPLICIT", content="go")
    write_summaries(home, [("conv-child", "", "", "conv-main")])
    assert providers.provider_for(home) is antigravity
    config: ConvertAllConfig = ConvertAllConfig(home=home, out=tmp_path / "out")
    assert convert_all_main(config).exit_code == 0
    assert "converted=1 skipped=1 failed=0" in capsys.readouterr().out
    convert_all_main(config)
    assert "converted=0 skipped=2 failed=0" in capsys.readouterr().out
    child.add("PLANNER_RESPONSE", content="more", input_tokens=1, output_tokens=1, cache_read_tokens=0)
    convert_all_main(config)
    assert "converted=1 skipped=1 failed=0" in capsys.readouterr().out
    assert (tmp_path / "out/antigravity/conv-main.rrd").is_file()


def test_damaged_line_is_counted(tmp_path: Path) -> None:
    """A partly written last line is skipped and counted, like the other JSONL providers."""
    home: Path = tmp_path / "antigravity"
    steps: StepWriter = basic_conversation(home)
    with steps.path.open("ab") as stream:
        stream.write(b'{"step_index": 9, "type": "GENER')
    with pytest.warns(UserWarning, match="damaged-line"):
        session: events.Session = antigravity.discover(home).sessions[0].parse()
    assert session.skipped == {"damaged-line": 1}


def test_malformed_workspace_uris_drop_only_the_workspace(tmp_path: Path) -> None:
    """A summaries row whose workspace_uris is not JSON keeps its title and parent; other conversations still convert."""
    home: Path = tmp_path / "antigravity"
    basic_conversation(home)
    basic_conversation(home, "conv-other")
    write_summaries(home, [("conv-main", "Main", "file:///not-json", ""), ("conv-other", "Other", orjson.dumps(["file:///w"]).decode(), "")])
    sources = {source.session_id: source for source in antigravity.discover(home).sessions}
    assert sources["conv-main"].project == "" and sources["conv-other"].project == "/w"
    assert sources["conv-main"].parse().properties["title"] == "Main"


def test_shallow_transcript_and_corrupt_summaries_raise_value_error(tmp_path: Path) -> None:
    """Shallow transcript paths and corrupt summary databases raise ValueError, not IndexError/DatabaseError."""
    shallow: Path = tmp_path / "transcript_full.jsonl"
    shallow.write_text('{"step_index":0,"type":"USER_INPUT","created_at":"2026-12-01T09:00:00Z","content":"hi"}\n')
    with pytest.raises(ValueError, match="not an agy"):
        antigravity.session_source(shallow)
    home: Path = tmp_path / "antigravity-cli"
    basic_conversation(home)
    assert antigravity.discover(home).sessions[0].parse().profile == "antigravity-cli"
    (home / "conversation_summaries.db").write_bytes(b"not a sqlite file")
    with pytest.raises(ValueError, match="conversation_summaries.db"):
        antigravity.discover(home)


def test_summary_title_change_triggers_reconversion_and_cycles_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Summary title edits invalidate the fingerprint; cyclic parent links are reported as failed."""
    home: Path = tmp_path / "antigravity"
    basic_conversation(home)
    write_summaries(home, [("conv-main", "Before", orjson.dumps(["file:///work/repo"]).decode(), "")])
    config: ConvertAllConfig = ConvertAllConfig(home=home, out=tmp_path / "out")
    assert convert_all_main(config).converted == 1
    capsys.readouterr()
    write_summaries(home, [("conv-main", "After", orjson.dumps(["file:///work/repo"]).decode(), "")])
    assert convert_all_main(config).converted == 1
    assert read_entities(tmp_path / "out/antigravity/conv-main.rrd")["/__properties/session"]["title"].to_pylist() == [["After"]]
    StepWriter(home, "cyc-a").add("USER_INPUT", source="USER_EXPLICIT", content="a")
    StepWriter(home, "cyc-b").add("USER_INPUT", source="USER_EXPLICIT", content="b")
    write_summaries(home, [("cyc-a", "", "", "cyc-b"), ("cyc-b", "", "", "cyc-a")])
    disc = antigravity.discover(home)
    assert len(disc.failed) == 2


def test_antigravity_lineage_properties_spawn_call_and_nested_parent(tmp_path: Path) -> None:
    """Antigravity wires invoke_subagent conversationId -> spawn_call_id and nested parents."""
    home: Path = tmp_path / "antigravity"
    main: StepWriter = StepWriter(home, "conv-main")
    main.add("USER_INPUT", source="USER_EXPLICIT", content="turn one")
    main.add("PLANNER_RESPONSE", model="gemini-test", tool_calls=[{"name": "invoke_subagent", "args": {"Role": "Scout"}}])
    main.add("GENERIC", content='Launched: {"conversationId": "conv-child"}', exit_code=0)
    main.add("USER_INPUT", source="USER_EXPLICIT", content="turn two")
    child: StepWriter = StepWriter(home, "conv-child", index=10)
    child.add("USER_INPUT", source="USER_EXPLICIT", content="child task")
    child.add("PLANNER_RESPONSE", model="gemini-test", tool_calls=[{"name": "invoke_subagent", "args": {"Role": "Helper"}}])
    child.add("GENERIC", content='{"conversationId": "conv-grand"}', exit_code=0)
    grand: StepWriter = StepWriter(home, "conv-grand", index=20)
    grand.add("USER_INPUT", source="USER_EXPLICIT", content="grand task")
    write_summaries(home, [
        ("conv-main", "Main", orjson.dumps(["file:///work/repo"]).decode(), ""),
        ("conv-child", "Child title", "", "conv-main"),
        ("conv-grand", "Grand title", "", "conv-child"),
    ])
    session: events.Session = antigravity.discover(home).sessions[0].parse()
    entities = read_entities(write_session_rrd(session, tmp_path / "agy-lineage.rrd").path)
    agents = entities["/__properties/agents"]
    assert agents["agent_id"].to_pylist() == [["conv-child", "conv-grand"]]
    assert agents["parent_agent_id"].to_pylist() == [["", "conv-child"]]
    assert agents["spawn_call_id"].to_pylist() == [["1.0", "11.0"]]
    assert agents["description"].to_pylist() == [["Child title", "Grand title"]]
    assert agents["relation"].to_pylist() == [["subagent", "subagent"]]
    first_turn: str = entities["/turns"]["turn_id"].to_pylist()[0][0]
    assert agent_rows(entities["/conversation/user"], "conv-child")["turn_id"].to_pylist() == [[first_turn]]
    assert agent_rows(entities["/conversation/user"], "conv-grand")["turn_id"].to_pylist() == [[first_turn]]


def test_spawn_call_comes_from_the_summary_parent_and_mtime_covers_the_tree(tmp_path: Path) -> None:
    """A child's spawn call is looked up only in its summary parent's transcript; --since sees subagent writes."""
    home: Path = tmp_path / "antigravity"
    main: StepWriter = StepWriter(home, "conv-main")
    main.add("USER_INPUT", source="USER_EXPLICIT", content="turn one")
    main.add("PLANNER_RESPONSE", model="m", tool_calls=[{"name": "run_command", "args": {"CommandLine": "true"}}])
    main.add("GENERIC", content="ok", exit_code=0)
    main.add("USER_INPUT", source="USER_EXPLICIT", content="turn two")
    main.add("PLANNER_RESPONSE", model="m", tool_calls=[{"name": "invoke_subagent", "args": {"Role": "Scout"}}])
    main.add("GENERIC", content='{"conversationId": "conv-child"}', exit_code=0)
    child: StepWriter = StepWriter(home, "conv-child")
    child.add("USER_INPUT", source="USER_EXPLICIT", content="child task")
    child.add("PLANNER_RESPONSE", model="m", tool_calls=[{"name": "invoke_subagent", "args": {"Role": "Helper"}}])
    child.add("GENERIC", content='{"conversationId": "conv-grand"}', exit_code=0)
    StepWriter(home, "conv-grand").add("USER_INPUT", source="USER_EXPLICIT", content="grand task")
    # The summaries name the root as conv-grand's parent; conv-child's call id "1.0" also names the root's shell call.
    write_summaries(home, [("conv-main", "Main", "", ""), ("conv-child", "", "", "conv-main"), ("conv-grand", "", "", "conv-main")])
    os.utime(main.path, (1_000_000, 1_000_000))
    os.utime(child.path, (2_000_000, 2_000_000))
    source = antigravity.discover(home).sessions[0]
    assert source.updated_at >= 2_000_000
    agents = read_entities(write_session_rrd(source.parse(), tmp_path / "out.rrd").path)["/__properties/agents"]
    assert agents["agent_id"].to_pylist() == [["conv-child", "conv-grand"]]
    assert agents["spawn_call_id"].to_pylist() == [["4.0", ""]]
