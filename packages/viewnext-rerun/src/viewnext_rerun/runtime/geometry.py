"""Which model solves several photos together, chosen per request among those the service offers."""

import json
import sys
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

import torch
from fastapi import File, Form, HTTPException
from fastapi.responses import Response

from viewnext_rerun.runtime.routes import replace_route, route_endpoint

BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()


@dataclass(frozen=True, slots=True)
class LoadedGeometry:
    """The two jobs of a geometry model in the studio."""

    reconstruct: Callable[[list[bytes], int], bytes]
    """(encoded photos, longest side) -> the `lift_multi` blob: cameras and points."""
    solve_posed: Callable[[list[bytes], list[dict[str, Any]]], bytes]
    """(encoded views, their cameras) -> the `lift_posed` blob: depth maps that agree with each other."""


@dataclass(frozen=True, slots=True)
class OfferedModel:
    """A geometry model in the studio's control."""

    label: str
    """Display name."""
    loaded: LoadedGeometry | str
    """Its jobs, or why it did not load."""


@dataclass(frozen=True, slots=True)
class GeometryModels:
    """The models that a running service offers for several photos."""

    default: str
    """The model for a request that names none (`VIEWNEXT_GEOMETRY`)."""
    offered: Mapping[str, OfferedModel]
    """Every model by its id, in the order the studio shows them."""

    def health(self) -> dict[str, object]:
        """What the studio's control shows."""
        models: list[dict[str, str | None]] = [
            dict(id=name, label=model.label, error=model.loaded if isinstance(model.loaded, str) else None) for name, model in self.offered.items()
        ]
        return dict(default=self.default, models=models)

    def run(self, geometry: str | None, photo_count: int, job: Callable[[LoadedGeometry], bytes]) -> Response:
        """Do `job` with the chosen model only. An error names the model, and the other model never runs instead.

        Raises:
            HTTPException: 400 for bad input, 503 for a model that did not load, 500 for a model that failed.
        """
        name: str = geometry or self.default
        if name not in self.offered:
            raise HTTPException(400, f"geometry must be one of {', '.join(self.offered)}, got {name!r}")
        label: str = self.offered[name].label
        jobs: LoadedGeometry | str = self.offered[name].loaded
        choose_other: str = " or ".join(model.label for other, model in self.offered.items() if other != name)
        if isinstance(jobs, str):
            raise HTTPException(503, f"{label} is not available: {jobs} To go on without it, choose {choose_other}.")
        try:
            return Response(job(jobs), media_type="application/octet-stream")
        except ValueError as error:
            traceback.print_exc()  # most are bad photos, but numpy's LinAlgError is a ValueError too
            raise HTTPException(400, str(error)) from error
        except BeartypeException:
            raise
        except Exception as error:
            traceback.print_exc()
            # The CUDA driver's own error (torch.AcceleratorError) is not a torch.OutOfMemoryError, but says the same.
            # `MemoryManager.visiting` raises a MemoryError that names the GPU memory it misses.
            if isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error) or (isinstance(error, MemoryError) and "GPU memory" in str(error)):
                raise HTTPException(500, f"{label} ran out of GPU memory on {photo_count} photos. Use fewer photos, or choose {choose_other}.") from error
            raise HTTPException(500, f"{label} failed: {error}. You can try again, or choose {choose_other}.") from error


def install_geometry_routes(space: Any, models: GeometryModels) -> None:
    """Give the Space's two several-photos routes a `geometry` form field, and list the models in its health answer.

    Args:
        space: The Space's `app` module.
        models: The models of this service.
    """
    upstream_health: Callable[[], dict[str, Any]] = route_endpoint(space.app, "/studio/api/health")

    def check_sizes(images: list[bytes]) -> None:
        if max(map(len, images)) > space.IMAGE_LIMIT_MB * 1024 * 1024:
            raise HTTPException(413, f"images are limited to {space.IMAGE_LIMIT_MB} MB each")

    def lift_multi(images: Annotated[list[bytes], File()], max_side: Annotated[int, Form()] = 1024, geometry: Annotated[str | None, Form()] = None) -> Response:
        if not 2 <= len(images) <= space.MAX_PHOTOS:
            raise HTTPException(400, f"choose 2 to {space.MAX_PHOTOS} photos of the same place")
        check_sizes(images)
        return models.run(geometry, len(images), lambda model: model.reconstruct(images, max_side))

    def lift_posed(images: Annotated[list[bytes], File()], cameras: Annotated[str, Form()], geometry: Annotated[str | None, Form()] = None) -> Response:
        if not 1 <= len(images) <= space.MAX_POSED:
            raise HTTPException(400, f"send 1 to {space.MAX_POSED} views")
        check_sizes(images)
        try:
            parsed: object = json.loads(cameras)
        except json.JSONDecodeError as error:
            raise HTTPException(400, "cameras must be JSON") from error
        if not isinstance(parsed, list) or not all(isinstance(camera, dict) for camera in parsed):
            raise HTTPException(400, "cameras must be a list of {c2w, fov_x}")
        return models.run(geometry, len(images), lambda model: model.solve_posed(images, parsed))

    replace_route(space.app, "/studio/api/lift_multi", lift_multi, method="POST")
    replace_route(space.app, "/studio/api/lift_posed", lift_posed, method="POST")
    replace_route(space.app, "/studio/api/health", lambda: {**upstream_health(), "geometry": models.health()})
