"""Pytest fixtures for zipstereo-train (no module-level workspace imports so pytest-beartype hooks every module)."""

from __future__ import annotations

import os

os.environ.setdefault("PIXI_DEV_MODE", "1")
