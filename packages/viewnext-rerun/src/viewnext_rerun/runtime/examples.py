"""Scenes from a local folder in the studio's example picker, before the Space's own."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tomllib import TOMLDecodeError
from typing import Any

from serde import SerdeError, coerce, serde
from serde.json import from_json
from serde.toml import from_toml
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import BaseRoute, Route
from starlette.staticfiles import StaticFiles

LIST_NAME: str = "examples.toml"
ASK_AGAIN: str = "no-cache"
"""A browser may keep a copy, but asks whether it is still right: the list and the files change under the same names."""


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class LocalScene:
    """What the picker shows of one scene."""

    id: str
    """The name of the scene's files, and `?example=<id>` in the studio's address."""
    title: str
    description: str
    credit: str = "from this machine"
    """Whose photos these are; the page writes "Photo: " before it."""
    photos: int | None = None
    """The number on the card; None shows none."""

    def __post_init__(self) -> None:
        # The page puts the id into addresses and markup as it is.
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", self.id):
            raise ValueError(f"a scene id has only a-z, 0-9 and '-', got {self.id!r}")


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SceneList:
    """`examples.toml`: the scenes in the picker's order."""

    scene: list[LocalScene]


@serde
@dataclass(frozen=True, slots=True)
class SpaceScene:
    """What we need of an entry of the Space's own `templates.json`; the page gets the entry as it is."""

    id: str


def _file_route(path: str, file: Path) -> Route:
    files: StaticFiles = StaticFiles(directory=file.parent)

    def send(request: Request) -> Response:
        if not file.is_file():
            raise HTTPException(404)
        # StaticFiles answers 304 when the browser's copy is still right: a scene can have over 100 MB.
        response: Response = files.file_response(file, file.stat(), request.scope)
        response.headers["cache-control"] = ASK_AGAIN
        return response

    return Route(path, send)


def example_routes(folder: Path, space_templates: Path) -> list[BaseRoute]:
    """The routes that add a folder's scenes to the picker; they go before the Space's static files.

    Args:
        folder: Holds `examples.toml` and, per scene, the project that the studio saved (`<id>.viewnext.json`), a
            thumbnail (`<id>.jpg`) and, if there is one, a video rendered from the project's path (`<id>.mp4`),
            which can also come later.
        space_templates: The Space's `studio/templates`.

    Raises:
        ValueError: When a list cannot be read, names a scene twice, or a scene's file is missing or empty.
    """
    source: Path = folder / LIST_NAME
    try:
        scenes: list[LocalScene] = from_toml(SceneList, source.read_text()).scene
    except (OSError, SerdeError, TOMLDecodeError, ValueError) as error:
        raise ValueError(f"{source}: {error}") from error
    space_list: Path = space_templates / "templates.json"
    try:
        taken: set[str] = {example.id for example in from_json(list[SpaceScene], space_list.read_text())}
    except (SerdeError, ValueError) as error:
        raise ValueError(f"{space_list}: {error}") from error
    own: list[dict[str, Any]] = json.loads(space_list.read_text())
    routes: list[BaseRoute] = []
    for scene in scenes:
        if scene.id in taken:
            raise ValueError(f"{source}: there is already an example {scene.id!r}")
        taken.add(scene.id)
        for saved, asked, required in ((".viewnext.json", ".pctool.json", True), (".jpg", ".jpg", True), (".mp4", ".mp4", False)):
            file: Path = folder / f"{scene.id}{saved}"
            if required and not file.is_file():
                raise ValueError(f"{source}: {file.name} is missing")
            if required and not file.stat().st_size:
                raise ValueError(f"{source}: {file.name} is empty")
            routes.append(_file_route(f"/studio/templates/{scene.id}{asked}", file))
    listed: list[dict[str, Any]] = [{key: value for key, value in asdict(scene).items() if value is not None} for scene in scenes]

    def templates(_: Request) -> JSONResponse:
        return JSONResponse([*listed, *own], headers={"cache-control": ASK_AGAIN})

    return [Route("/studio/templates/templates.json", templates), *routes]
