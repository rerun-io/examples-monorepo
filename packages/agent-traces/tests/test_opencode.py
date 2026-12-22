"""opencode sessions from a synthetic database with only the tables the reader uses."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import orjson
import pytest

from agent_traces import events, opencode, providers
from agent_traces.apis import convert
from agent_traces.apis.convert_all import Config as ConvertAllConfig
from agent_traces.apis.convert_all import main as convert_all_main
from agent_traces.rerun_log import write_session_rrd
from tests.conftest import agent_rows, read_entities

START_MS: int = 1_796_000_000_000
SCHEMA: str = """
create table session_v2 (id text primary key, parent_id text, directory text not null, title text, version text not null,
                         time_created integer not null, cost real default 0 not null);
create table session_message (id text primary key, session_id text not null, type text not null, seq integer not null,
                              time_created integer not null, data text not null);
create table session_part (message_id text not null, session_id text not null, ordinal integer not null, type text not null,
                           time_created integer not null, data text not null);
"""


@dataclass(slots=True)
class OpencodeDb:
    """Synthetic opencode rows; times advance one second per message."""

    path: Path
    """Database path inside the home."""
    seq: dict[str, int] = field(default_factory=dict)
    """Next sequence number per session."""

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript(SCHEMA)

    def session(self, session_id: str, parent: str | None = None, title: str = "title") -> None:
        """Insert one session row."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("insert into session_v2 values (?, ?, '/work/repo', ?, '1.2.3', ?, 0.5)", (session_id, parent, title, START_MS))

    def message(self, session_id: str, kind: str, **data: object) -> str:
        """Insert one message and return its id."""
        seq: int = self.seq.get(session_id, 0)
        self.seq[session_id] = seq + 1
        message_id: str = f"{session_id}-m{seq}"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("insert into session_message values (?, ?, ?, ?, ?, ?)",
                       (message_id, session_id, kind, seq, START_MS + 1000 * seq, orjson.dumps(data).decode()))
        return message_id

    def part(self, message_id: str, session_id: str, ordinal: int, **data: object) -> None:
        """Insert one streamed part of an assistant message."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("insert into session_part values (?, ?, ?, ?, ?, ?)",
                       (message_id, session_id, ordinal, data["type"], START_MS, orjson.dumps(data).decode()))


def times(created: int, completed: int) -> dict[str, int]:
    """Millisecond time block relative to the fixture start."""
    return {"created": START_MS + created, "completed": START_MS + completed}


def assistant(db: OpencodeDb, session_id: str, *content: dict[str, object], **extra: object) -> str:
    """Insert one finished assistant message with token counters."""
    return db.message(session_id, "assistant", agent="build", model={"id": "model-a", "providerID": "p", "variant": "high"},
                      content=list(content), time=times(1000, 4000), finish="stop", cost=0.1,
                      tokens={"input": 10, "output": 3, "reasoning": 2, "cache": {"read": 50, "write": 4}}, **extra)


def tool(name: str, call_id: str, status: str = "completed", **state: object) -> dict[str, object]:
    """One tool content item with its execution state."""
    return {"type": "tool", "id": call_id, "name": name, "executed": True, "time": {**times(1100, 1900), "ran": START_MS + 1500},
            "state": {"status": status, "input": {"command": "true"}, "content": [{"type": "text", "text": "out"}], "metadata": {"exit": 0}, **state}}


@pytest.fixture
def db(tmp_path: Path) -> OpencodeDb:
    """An opencode data home with one session and one turn."""
    database: OpencodeDb = OpencodeDb(tmp_path / "opencode/opencode.db")
    database.session("ses_main")
    database.message("ses_main", "system", text="instructions")
    database.message("ses_main", "user", text="question")
    assistant(database, "ses_main", {"type": "reasoning", "text": "plan", "time": times(1050, 1080)}, tool("bash", "call_1"),
              tool("read", "call_2", status="error", content=[], error={"type": "tool.execution", "message": "denied"}),
              {"type": "text", "text": "answer", "time": times(2000, 2100)})
    return database


def test_messages_become_shared_events(db: OpencodeDb) -> None:
    """Content items keep their own times; tool elapsed runs from start of execution to completion."""
    session: events.Session = opencode.discover(db.path.parent).sessions[0].parse()
    payloads: list[events.Payload] = [record.payload for record in session.main]
    assert session.agent == "opencode" and session.session_id == "ses_main"
    assert [type(payload).__name__ for payload in payloads] == [
        "ContextText", "TurnBoundary", "Prompt", "Thinking", "ToolCall", "ToolResult", "ToolCall", "ToolResult", "AssistantText", "UsageSample"]
    results: list[events.ToolResult] = [payload for payload in payloads if isinstance(payload, events.ToolResult)]
    assert [(result.name, result.kind, result.text, result.is_error, result.elapsed_ms) for result in results] == [
        ("bash", "shell", "out", False, 400.0), ("read", "file_read", "denied", True, 400.0)]
    assert payloads[-1] == events.UsageSample(events.Usage(input_tokens=10, output_tokens=3, cache_read_tokens=50, cache_creation_tokens=4, thinking_tokens=2))
    usage: events.TimedRecord = session.main[-1]
    assert (usage.model, usage.effort, usage.timestamp_ns) == ("model-a", "high", (START_MS + 4000) * 1_000_000)
    assert session.properties["total_cost_usd"] == 0.5 and session.properties["cli_versions"] == "1.2.3"


def test_streamed_parts_other_messages_and_children(db: OpencodeDb, tmp_path: Path) -> None:
    """Empty content falls back to session_part rows; children fold under the root session."""
    streamed: str = assistant(db, "ses_main")
    db.part(streamed, "ses_main", 1, type="text", text="second")
    db.part(streamed, "ses_main", 0, type="reasoning", text="first")
    db.message("ses_main", "synthetic", text="job done")
    db.message("ses_main", "agent-switched", agent="plan", previous="build")
    db.message("ses_main", "future-kind")
    db.session("ses_child", parent="ses_main")
    db.message("ses_child", "user", text="sub task")
    db.session("ses_orphan", parent="ses_gone")
    discovery = opencode.discover(db.path.parent)
    assert sorted(source.session_id for source in discovery.sessions) == ["ses_main", "ses_orphan"]
    main = next(source for source in discovery.sessions if source.session_id == "ses_main")
    session: events.Session = main.parse()
    payloads: list[events.Payload] = [record.payload for record in session.main]
    assert payloads[-5:-2] == [events.Thinking("first"), events.AssistantText("second"),
                               events.UsageSample(events.Usage(10, 3, 50, 4, 2))]
    assert events.Prompt("job done", role="injected") in payloads
    assert events.Lifecycle("agent_switched", "build -> plan") in payloads
    assert session.skipped == {"unknown_message:future-kind": 1}
    assert list(session.subagents) == ["ses_child"]
    assert session.properties["total_cost_usd"] == 1.0
    tables = read_entities(write_session_rrd(session, tmp_path / "out.rrd").path)
    assert agent_rows(tables["/conversation/user"], "ses_child")["TextLog:text"].to_pylist() == [["[a0] sub task"]]


def test_batch_hashes_each_session_separately(db: OpencodeDb, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A change to one session converts only that session again, though all share one database file."""
    db.session("ses_other")
    db.message("ses_other", "user", text="other")
    assert providers.provider_for(db.path.parent) is opencode
    config: ConvertAllConfig = ConvertAllConfig(home=db.path.parent, out=tmp_path / "out")
    convert_all_main(config)
    assert "converted=2 skipped=0 failed=0" in capsys.readouterr().out
    db.message("ses_other", "user", text="again")
    convert_all_main(config)
    assert "converted=1 skipped=1 failed=0" in capsys.readouterr().out
    tables = read_entities(tmp_path / "out/opencode/ses_main.rrd")
    assert tables["/turns"]["n_tool_calls"].to_pylist() == [[2]]
    assert tables["/tools"]["elapsed_ms"].to_pylist() == [[None], [None], [400.0], [400.0]]


def test_single_convert_points_to_convert_all(db: OpencodeDb, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """One database holds every session, so the one-file command names the batch command instead."""
    assert convert.main(convert.Config(session=db.path, out=tmp_path / "x.rrd")).exit_code == 1
    assert "--session-id <id>" in capsys.readouterr().out


def test_database_without_current_tables(tmp_path: Path) -> None:
    """A database with only the legacy tables is reported, and an empty one has no sessions."""
    home: Path = tmp_path / "opencode"
    home.mkdir()
    with closing(sqlite3.connect(home / "opencode.db")) as legacy, legacy:
        legacy.execute("create table session (id text)")
    assert opencode.discover(home).skipped == {(home / "opencode.db").resolve(): "opencode_v1_schema"}
    (home / "opencode.db").unlink()
    with closing(sqlite3.connect(home / "opencode.db")):
        pass
    assert opencode.discover(home).sessions == []
    (home / "opencode.db").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="opencode.db"):
        opencode.discover(home)


def test_opencode_metadata_digest_folded_count_and_since_filter(db: OpencodeDb, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Message metadata edits invalidate digests, folded children are counted, and --since filters per session."""
    db.session("ses_child", parent="ses_main")
    db.message("ses_child", "user", text="sub")
    db.session("ses_old")
    with closing(sqlite3.connect(db.path)) as conn, conn:
        conn.execute("update session_v2 set time_created = ? where id = 'ses_old'", (1_000_000_000_000,))
        conn.execute("insert into session_message values ('old-m0', 'ses_old', 'user', 0, ?, ?)",
                     (1_000_000_000_000, orjson.dumps({"text": "ancient"}).decode()))
    out_since: Path = tmp_path / "since"
    summary_since = convert_all_main(ConvertAllConfig(home=db.path.parent, out=out_since, since="2026-01-01"))
    assert summary_since.converted == 1
    assert "folded-subagent" in capsys.readouterr().out
    assert (out_since / "opencode/ses_main.rrd").is_file() and not (out_since / "opencode/ses_old.rrd").is_file()
    with closing(sqlite3.connect(db.path)) as conn, conn:
        conn.execute("update session_message set time_created = time_created + 5000 where id = 'ses_main-m1'")
    summary_rebuilt = convert_all_main(ConvertAllConfig(home=db.path.parent, out=out_since, since="2026-01-01"))
    assert summary_rebuilt.converted == 1


def test_opencode_lineage_properties_fork_cycle_and_lazy_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """opencode wires nested parent/agent/fork lineage, reports cycles, and skips queries for filtered trees."""
    db_path: Path = tmp_path / "opencode/opencode.db"
    db_path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript("""
            create table session_v2 (
                id text primary key, parent_id text, directory text not null, title text, version text not null,
                time_created integer not null, time_updated integer, cost real default 0 not null,
                agent text default '', fork_session_id text default ''
            );
            create table session_message (
                id text primary key, session_id text not null, type text not null, seq integer not null,
                time_created integer not null, data text not null
            );
            create table session_part (
                message_id text not null, session_id text not null, ordinal integer not null, type text not null,
                time_created integer not null, data text not null
            );
        """)
        conn.executemany(
            "insert into session_v2 values (?, ?, '/work/repo', ?, '1.2.3', ?, ?, 0.25, ?, ?)",
            [
                ("ses_main", None, "Main", START_MS, START_MS + 1000, "build", "ses_origin"),
                ("ses_child", "ses_main", "Scout", START_MS + 100, START_MS + 2000, "explore", ""),
                ("ses_grand", "ses_child", "Worker", START_MS + 200, START_MS + 3000, "helper", ""),
                ("ses_other", None, "Ignored", START_MS, START_MS + 1000, "build", ""),
                ("cyc_a", "cyc_b", "Cycle A", START_MS, START_MS + 1000, "", ""),
                ("cyc_b", "cyc_a", "Cycle B", START_MS, START_MS + 1000, "", ""),
            ],
        )
        conn.executemany(
            "insert into session_message values (?, ?, 'user', 0, ?, ?)",
            [
                ("m1", "ses_main", START_MS, orjson.dumps({"text": "root"}).decode()),
                ("m2", "ses_child", START_MS + 1000, orjson.dumps({"text": "child"}).decode()),
                ("m3", "ses_grand", START_MS + 2000, orjson.dumps({"text": "grand"}).decode()),
                ("m4", "ses_other", START_MS, orjson.dumps({"text": "other"}).decode()),
            ],
        )
    loaded_trees: list[tuple[str, ...]] = []
    real_load = opencode._load_tree_messages

    def spy_load(connection: sqlite3.Connection, tree: tuple[str, ...], has_parts: bool) -> dict[str, list[opencode.MessageRow]]:
        loaded_trees.append(tree)
        return real_load(connection, tree, has_parts)

    monkeypatch.setattr(opencode, "_load_tree_messages", spy_load)
    out: Path = tmp_path / "out"
    summary = convert_all_main(ConvertAllConfig(home=db_path.parent, out=out, session_id="ses_main"))
    assert summary.converted == 1 and summary.failed == 1
    assert all("ses_other" not in tree for tree in loaded_trees)
    entities = read_entities(out / "opencode/ses_main.rrd")
    assert entities["/__properties/session"]["forked_from"].to_pylist() == [["ses_origin"]]
    agents = entities["/__properties/agents"]
    assert agents["agent_id"].to_pylist() == [["ses_child", "ses_grand"]]
    assert agents["parent_agent_id"].to_pylist() == [["", "ses_child"]]
    assert agents["agent_type"].to_pylist() == [["explore", "helper"]]
    assert agents["description"].to_pylist() == [["Scout", "Worker"]]
    assert agents["relation"].to_pylist() == [["subagent", "subagent"]]


def test_sqlite_snapshot_accepts_wal_growth_and_retries_torn_copies(db: OpencodeDb, monkeypatch: pytest.MonkeyPatch) -> None:
    """SqliteSnapshot accepts harmless WAL growth on attempt 1, retries DB/WAL resets, and fails if unstable."""
    from agent_traces import sources

    with closing(sqlite3.connect(db.path)) as writer:
        writer.execute("pragma journal_mode=wal")
        writer.execute("pragma wal_autocheckpoint=0")
        writer.execute("insert into session_v2 values ('ses_wal1', null, '/work/repo', 'w1', '1.2.3', ?, 0.0)", (START_MS,))
        writer.commit()
        real_copyfile = sources.shutil.copyfile
        real_stamp = sources._snapshot_stamp
        grew: bool = False
        stamp_calls: int = 0

        def counting_stamp(path: Path) -> sources.SnapshotStamp:
            nonlocal stamp_calls
            stamp_calls += 1
            return real_stamp(path)

        def copyfile_with_wal_growth(src: Path, dst: Path) -> Path:
            nonlocal grew
            result = real_copyfile(src, dst)
            if not grew and Path(src) == db.path:
                grew = True
                writer.execute("insert into session_v2 values ('ses_wal2', null, '/work/repo', 'w2', '1.2.3', ?, 0.0)", (START_MS,))
                writer.commit()
            return result

        monkeypatch.setattr(sources, "_snapshot_stamp", counting_stamp)
        monkeypatch.setattr(sources.shutil, "copyfile", copyfile_with_wal_growth)
        with sources.SqliteSnapshot(db.path, backoff_s=0.0) as conn:
            count = conn.execute("select count(*) from session_v2").fetchone()
            assert count is not None and count[0] >= 2
        assert grew and stamp_calls == 2  # Accepted on attempt 1 despite WAL growth.

    monkeypatch.setattr(sources.shutil, "copyfile", real_copyfile)
    calls: int = 0

    def flaky_stamp(path: Path) -> sources.SnapshotStamp:
        nonlocal calls
        calls += 1
        base = real_stamp(path)
        return ((base[0][0] + 1, base[0][1]), base[1]) if calls == 2 else base

    monkeypatch.setattr(sources, "_snapshot_stamp", flaky_stamp)
    with sources.SqliteSnapshot(db.path, backoff_s=0.0) as conn:
        assert conn.execute("select count(*) from session_v2").fetchone() is not None
    assert calls == 4

    counter: int = 0

    def always_mutating(path: Path) -> sources.SnapshotStamp:
        nonlocal counter
        counter += 1
        return ((counter, counter), None)

    monkeypatch.setattr(sources, "_snapshot_stamp", always_mutating)
    with pytest.raises(ValueError, match="database changed during snapshot"):
        sources.SqliteSnapshot(db.path, max_attempts=2, backoff_s=0.0)


def test_one_bad_session_id_fails_only_that_session(db: OpencodeDb) -> None:
    """A session whose id cannot name an output file is reported; the other sessions still convert."""
    db.session("bad/id")
    discovery = opencode.discover(db.path.parent)
    assert [source.session_id for source in discovery.sessions] == ["ses_main"]
    assert any("bad/id" in reason for reason in discovery.failed.values())
