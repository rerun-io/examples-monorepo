"""`rerun-canonical server` answers every catalog query exactly as this environment's stock `rerun server`.

The server twin of `test_stock_parity.py`: the gate's proof for Rerun patches whose surface is `server` or `both`
(README "Rerun patches"). Both servers register the same synthetic recordings and run the A/B battery of
`canonical_viewer.apis.server_ab` (segments, schema, manifests, latest-at, range, filters, statics, GetRrdManifest and
FetchChunks per segment). The recordings include several chunks at one time, a file with another schema and a static
entity (`write_synthetic(variety=True)`). Memory and speed are not gated here: run `tools/server_ab.py`.
"""

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_server_results_match_stock(canonical_viewer: Path, tmp_path: Path) -> None:
    from canonical_viewer.apis.server_ab import (
        STOCK_SERVER,
        Inputs,
        QueryResult,
        battery,
        compare,
        register,
        start_server,
        stop_server,
        write_synthetic,
    )

    inputs: Inputs = write_synthetic(tmp_path / "rrd", files=10, chunks_per_file=50, variety=True)
    results: dict[str, dict[str, QueryResult]] = {}
    for side, binary in (("stock", STOCK_SERVER), ("canonical", canonical_viewer)):
        server = start_server(binary, tmp_path / f"{side}.log")
        try:
            register(server.url, inputs)
            results[side] = battery(server.url, inputs)
        finally:
            stop_server(server)

    empty: list[str] = [name for name, result in results["stock"].items() if result.rows == 0]
    assert not empty, f"queries that return nothing prove nothing: {empty}"
    assert compare(results["stock"], results["canonical"]) == []
