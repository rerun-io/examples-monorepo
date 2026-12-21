import exoego_schema

from dataforge import schema


def test_schema_reexports_every_public_exoego_schema_name() -> None:
    public: set[str] = {name for name in vars(exoego_schema) if not name.startswith("_")}
    assert public
    assert all(getattr(schema, name) is getattr(exoego_schema, name) for name in public)
