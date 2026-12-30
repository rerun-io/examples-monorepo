"""The command line of a run, without running it."""

from pathlib import Path

import pytest
import rerun as rr
import tyro

from photo_spin.apis.run import RunConfig


@pytest.mark.parametrize("flags", [["--rr-config.headless"], ["--rr-config.save", "out.rrd"]])
def test_no_viewer_opens_when_the_flags_say_so(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flags: list[str]) -> None:
    """On a machine without a display a viewer cannot open, and the run would end before it starts."""

    def spawn(**_: object) -> None:
        raise AssertionError("a viewer opened")

    monkeypatch.setattr(rr, "spawn", spawn)
    monkeypatch.chdir(tmp_path)
    config: RunConfig = tyro.cli(RunConfig, args=["person.jpg", *flags])
    assert config.spin.image == Path("person.jpg")
