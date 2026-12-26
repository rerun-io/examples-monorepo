"""Pytest configuration for viewnext-rerun (keep top-level free of workspace imports for pytest-beartype)."""

from hypothesis import settings

# Repeatable: the examples follow from the test's own code, not from a random seed or an earlier run's database.
settings.register_profile("viewnext", max_examples=50, derandomize=True, database=None, deadline=None)
# By hand, after a change to the low-VRAM runtime: `pytest --hypothesis-profile=viewnext-thorough tests/test_low_vram_properties.py`.
settings.register_profile("viewnext-thorough", parent=settings.get_profile("viewnext"), max_examples=2000)
settings.load_profile("viewnext")
