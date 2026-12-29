"""Scenes from a local folder come first in the studio's example picker and open like the Space's own."""

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient
from PIL import Image

from viewnext_rerun.runtime.examples import example_routes

SCENE: str = """
[[scene]]
id = "red-room"
title = "Red room, 2 photos"
description = "Two made-up photos."
photos = 2
"""


@pytest.fixture
def studio(tmp_path: Path) -> Path:
    """The Space's studio folder with one example of its own."""
    templates: Path = tmp_path / "studio" / "templates"
    templates.mkdir(parents=True)
    (templates / "templates.json").write_text(json.dumps([{"id": "church", "title": "Church", "description": "A nave.", "shape": "16:9", "credit": "Someone (CC0)"}]))
    (templates / "church.pctool.json").write_text('{"version": 1}')
    return tmp_path / "studio"


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A local folder with one scene: a saved project and its thumbnail."""
    local: Path = tmp_path / "local"
    local.mkdir()
    (local / "examples.toml").write_text(SCENE)
    (local / "red-room.viewnext.json").write_text('{"version": 1, "views": []}')
    Image.new("RGB", (8, 6), "red").save(local / "red-room.jpg")
    return local


def client(studio: Path, folder: Path) -> TestClient:
    app: FastAPI = FastAPI()
    app.mount("/studio", StaticFiles(directory=studio))
    app.router.routes[:0] = example_routes(folder, studio / "templates")
    return TestClient(app)


def test_local_scenes_come_before_the_spaces_own(studio: Path, folder: Path) -> None:
    listed: list[dict] = client(studio, folder).get("/studio/templates/templates.json").json()
    assert [scene["title"] for scene in listed] == ["Red room, 2 photos", "Church"]
    assert listed[0] == {"id": "red-room", "title": "Red room, 2 photos", "description": "Two made-up photos.", "credit": "from this machine", "photos": 2}
    assert listed[1]["credit"] == "Someone (CC0)"


def test_a_local_scene_opens_from_the_paths_that_the_page_asks_for(studio: Path, folder: Path) -> None:
    http: TestClient = client(studio, folder)
    project = http.get("/studio/templates/red-room.pctool.json")
    assert project.json() == {"version": 1, "views": []}
    assert int(project.headers["content-length"]) == len(project.content)  # the page's progress bar
    assert http.get("/studio/templates/red-room.jpg").content == (folder / "red-room.jpg").read_bytes()
    assert http.get("/studio/templates/church.pctool.json").json() == {"version": 1}


def test_the_sample_video_is_optional_and_can_come_later(studio: Path, folder: Path) -> None:
    http: TestClient = client(studio, folder)
    assert http.get("/studio/templates/red-room.mp4").status_code == 404
    (folder / "red-room.mp4").write_bytes(b"0123456789")  # rendered with the running studio, so there is no restart
    part = http.get("/studio/templates/red-room.mp4", headers={"range": "bytes=2-4"})
    assert (part.status_code, part.content) == (206, b"234")


def test_nothing_else_in_the_folder_is_served(studio: Path, folder: Path) -> None:
    (folder / "notes.txt").write_text("private")
    assert client(studio, folder).get("/studio/templates/notes.txt").status_code == 404
    assert client(studio, folder).get("/studio/templates/examples.toml").status_code == 404


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        (SCENE.replace("red-room", "blue-room"), "blue-room.viewnext.json"),
        (SCENE.replace("red-room", "church"), "already.*church"),
        (SCENE + SCENE, "already.*red-room"),
        (SCENE.replace("red-room", "../red-room"), "id"),
        (SCENE.replace("title", "tittle"), "examples.toml"),
        ("[[scene", "examples.toml"),
    ],
)
def test_a_mistake_in_the_folder_is_named(studio: Path, folder: Path, toml: str, message: str) -> None:
    (folder / "examples.toml").write_text(toml)
    with pytest.raises(ValueError, match=message):
        example_routes(folder, studio / "templates")


def test_an_empty_scene_file_is_named(studio: Path, folder: Path) -> None:
    (folder / "red-room.viewnext.json").write_bytes(b"")
    with pytest.raises(ValueError, match="red-room.viewnext.json is empty"):
        example_routes(folder, studio / "templates")


@pytest.mark.parametrize("text", ['[{"title": "Church"}]', '{"id": "church"}', "[{"])
def test_a_wrong_list_of_the_space_is_named(studio: Path, folder: Path, text: str) -> None:
    (studio / "templates" / "templates.json").write_text(text)
    with pytest.raises(ValueError, match="templates.json"):
        example_routes(folder, studio / "templates")


def test_a_folder_without_a_list_is_an_error(studio: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="examples.toml"):
        example_routes(tmp_path / "missing", studio / "templates")


@pytest.mark.parametrize("name", ["templates.json", "red-room.jpg", "red-room.pctool.json"])
def test_the_browser_asks_again_before_it_shows_its_copy(studio: Path, folder: Path, name: str) -> None:
    assert client(studio, folder).get(f"/studio/templates/{name}").headers["cache-control"] == "no-cache"


def test_an_unchanged_scene_is_not_sent_again(studio: Path, folder: Path) -> None:
    http: TestClient = client(studio, folder)
    url: str = "/studio/templates/red-room.pctool.json"
    known: dict[str, str] = {"if-none-match": http.get(url).headers["etag"]}
    again = http.get(url, headers=known)
    assert (again.status_code, again.content, again.headers["cache-control"]) == (304, b"", "no-cache")
    (folder / "red-room.viewnext.json").write_text('{"version": 1, "views": [], "keys": []}')
    assert http.get(url, headers=known).json() == {"version": 1, "views": [], "keys": []}
