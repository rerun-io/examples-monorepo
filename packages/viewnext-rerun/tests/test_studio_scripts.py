"""The scripts added to the studio page: their own tests run on Node, and every studio name they use exists in the pinned Space."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from viewnext_rerun.runtime.routes import studio_app
from viewnext_rerun.studio import space_dir

JS_TESTS: Path = Path(__file__).parent / "js"
STATIC: Path = Path(__file__).parents[1] / "src" / "viewnext_rerun" / "runtime" / "static"
SCRIPTS: tuple[str, ...] = ("geometry.js", "paste.js", "photo_path.js")


def test_the_script_tests_pass_on_node(tmp_path: Path) -> None:
    (tmp_path / "app.js").write_text(studio_app((space_dir() / "studio" / "app.js").read_text()))
    node = shutil.which("node")
    assert node is not None, "viewnext-rerun-dev carries nodejs"
    run = subprocess.run([node, "--test", *map(str, sorted(JS_TESTS.glob("*.test.cjs")))], capture_output=True, text=True, timeout=60,
                         env={**os.environ, "VIEWNEXT_SPACE": str(space_dir()), "VIEWNEXT_APP": str(tmp_path / "app.js")})
    assert run.returncode == 0, run.stdout + run.stderr


def used_ids(script: str) -> set[str]:
    """The element ids a script looks up in the page, without the ones it creates itself."""
    ids = set(re.findall(r'(?:\$|getElementById)\("(\w+)"\)', script)) | set(re.findall(r'"#(\w+)[ "]', script))
    ids |= {name for listed in re.findall(r"\[([^\[\]]+)\](?:\.map\(\(id\)|\.filter\(\(id\))", script) for name in re.findall(r'"(\w+)"', listed)}
    return ids - set(re.findall(r'id="(\w+)"', script))


def used_members(script: str) -> set[str]:
    """What a script reads from `window.pctool`, by name or by destructuring."""
    members = set(re.findall(r"pctool\.(\w+)", script))
    for names in re.findall(r"\{([^{}]+)\} = window\.pctool", script):
        members |= {name.split(":")[0].strip() for name in names.split(",")}
    return members


@pytest.mark.parametrize("script", SCRIPTS)
def test_the_studio_page_has_every_element_a_script_uses(script: str) -> None:
    page_ids = set(re.findall(r'id="(\w+)"', (space_dir() / "studio" / "index.html").read_text()))
    used = used_ids((STATIC / script).read_text())
    assert used
    assert used - page_ids == set()


@pytest.mark.parametrize("script", ["geometry.js", "photo_path.js"])
def test_the_studio_offers_every_member_a_script_uses(script: str) -> None:
    app = (space_dir() / "studio" / "app.js").read_text()
    offered = re.search(r"window\.pctool = \{(.+?)\};", app, re.DOTALL)
    assert offered is not None
    members = set(re.findall(r"\w+", re.sub(r"\{[^{}]*\}|//.*", "", offered.group(1))))
    used = used_members((STATIC / script).read_text())
    assert {"views", "keys", "selectKey"} <= used
    assert used - members == set()


@pytest.mark.parametrize("text", ['fetch("api/lift_multi", { method: "POST", body: form })', 'fetch("api/lift_posed"', 'form.append("images"', 'a.className = "running"'])
def test_the_studio_still_sends_the_requests_the_script_answers(text: str) -> None:
    assert text in (space_dir() / "studio" / "app.js").read_text()
