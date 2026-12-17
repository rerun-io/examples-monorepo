"""Convert one Claude, Codex or Antigravity session file to a recording."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import orjson

from agent_traces.errors import SkipSession
from agent_traces.events import Session
from agent_traces.links import SessionLink, SessionLinkSource, apply_session_link, fingerprint_with_link
from agent_traces.providers import Provider, provider_for
from agent_traces.rerun_log import WrittenRecording, write_session_rrd
from agent_traces.sources import SessionSource, parse_fingerprinted


@dataclass(frozen=True, slots=True)
class Config:
    """One-session conversion arguments."""

    session: Path
    """Main Claude transcript or Codex rollout JSONL path."""
    out: Path
    """Destination RRD path."""
    profile: str | None = None
    """Override the profile inferred from the agent home directory."""
    host: str | None = None
    """Machine the sessions ran on, for transcripts copied from another host; defaults to this hostname."""


@dataclass(frozen=True, slots=True)
class Summary:
    """Outcome of one conversion, including failures before a recording exists."""

    failed: int = 0
    """Whether the input could not be converted."""

    @property
    def exit_code(self) -> int:
        """Map a failed conversion to process status one."""
        return int(self.failed > 0)


def main(config: Config, *, link_source: SessionLinkSource | None = None) -> Summary:
    """Write a recording and print its entity and row counts.

    Single-file Codex conversion reads every rollout header in the home to find children.

    Args:
        config: Input path, output path, and optional profile override.
        link_source: Optional pluggable resolver for cross-session orchestrator links.
    """
    try:
        provider: Provider = provider_for(config.session)
        source: SessionSource = provider.session_source(config.session)
        link: SessionLink | None = link_source.lookup(provider.name, source.session_id) if link_source is not None else None
        transcript_hash: str = fingerprint_with_link(source.fingerprint(), link)
        session: Session = apply_session_link(parse_fingerprinted(source, transcript_hash), link)
    except SkipSession as error:
        print(f"skipped reason={error}")
        return Summary()
    except (ValueError, OSError) as error:
        print(f"FAILED {config.session}: {error}")
        return Summary(failed=1)
    if config.profile is not None:
        session = replace(session, profile=config.profile)
    written: WrittenRecording = write_session_rrd(session, config.out, host=config.host)
    counts: Counter[str] = Counter(written.entity_rows)
    families: Counter[str] = Counter()
    for entity, rows in counts.items():
        family: str = entity.split("/", 1)[0]
        families[family] += rows
    print(f"entities={len(counts)} rows={sum(counts.values())}")
    for family, count in sorted(families.items()):
        print(f"{family}: {count}")
    print(f"n_turns={counts['turns']}")
    print(f"images={families['media']} inlined_outputs={session.properties.get('n_inlined_outputs', 0)}")
    print(f"skipped={orjson.dumps(session.skipped, option=orjson.OPT_SORT_KEYS).decode()}")
    print(written.path)
    return Summary()
