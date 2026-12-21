"""The server A/B's digests: a different value, schema or nested metadata changes them; row order, metadata order and the
server-generated half of a chunk key do not."""

import pyarrow as pa


def test_schema_digest_sees_nested_metadata_but_not_metadata_order() -> None:
    from canonical_viewer.apis.server_ab import _schema_digest

    def schema(unit: str, metadata: dict[str, str]) -> pa.Schema:
        return pa.schema([pa.field("s", pa.struct([pa.field("x", pa.int32(), metadata={"unit": unit})]), metadata=metadata)])

    assert _schema_digest(schema("m", {"a": "1", "b": "2"})) == _schema_digest(schema("m", {"b": "2", "a": "1"}))
    assert _schema_digest(schema("m", {})) != _schema_digest(schema("cm", {}))


def test_set_result_sees_values_by_column_position_and_ignores_row_order() -> None:
    from canonical_viewer.apis.server_ab import _set_result

    def table(first: list[int], second: list[int]) -> pa.Table:
        return pa.table([pa.array(first), pa.array(second)], names=["x", "x"])

    reference = _set_result(table([1, 2], [3, 4]))
    reordered = _set_result(table([2, 1], [4, 3]))
    assert reordered.digest == reference.digest and reordered.server_order != reference.server_order
    assert _set_result(table([1, 9], [3, 4])).digest != reference.digest  # a value in the first of two columns named "x"


def test_chunk_keys_keep_the_chunk_id_and_which_rows_share_a_server_id() -> None:
    from canonical_viewer.apis.server_ab import _canonical_chunk_keys

    def keys(chunk_ids: list[bytes], server_ids: list[bytes]) -> list[bytes]:
        manifest = pa.table({"chunk_key": pa.array([c + s for c, s in zip(chunk_ids, server_ids, strict=True)], pa.binary())})
        return _canonical_chunk_keys(manifest).column("chunk_key").to_pylist()

    ids: list[bytes] = [bytes([1]) * 16, bytes([2]) * 16]
    a, b = bytes([7]) * 16, bytes([9]) * 16
    assert keys(ids, [a, a]) == keys(ids, [b, b])  # another process generates other server ids
    assert keys(ids, [a, a]) != keys(ids, [a, b])  # but which rows share one must match
    assert keys(ids, [a, a]) != keys([ids[1], ids[0]], [a, a])
