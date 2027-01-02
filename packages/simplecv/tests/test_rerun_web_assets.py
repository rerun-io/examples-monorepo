"""The Rerun viewer of a Gradio app: a small script and a cached WASM file instead of one script with the WASM as text."""

import base64
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("brotli", reason="the web assets of a Gradio app; the catalog environments have no Gradio")
pytest.importorskip("starlette", reason="the web assets of a Gradio app; the catalog environments have no Gradio")

import httpx  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.responses import PlainTextResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from simplecv.rerun_web_assets import RerunWebAssets, SplitViewer, split_viewer  # noqa: E402

WASM: bytes = b"\0asm\x01\0\0\0" + bytes(range(256)) * 8
BUNDLE: bytes = b'const u = new URL("data:application/wasm;base64,' + base64.b64encode(WASM) + b'", import.meta.url); WebAssembly.compileStreaming(load(u));'
COMPONENT: str = "/gradio_api/custom_component/abc123/client/component"


@pytest.fixture
def served() -> TestClient:
    split: SplitViewer | None = split_viewer(BUNDLE)
    assert split is not None
    return TestClient(RerunWebAssets(Starlette(routes=[Route("/{rest:path}", lambda request: PlainTextResponse("from gradio"))]), split))


def test_the_script_loses_the_wasm_text_and_names_the_wasm_file(served: TestClient) -> None:
    script: httpx.Response = served.get(f"{COMPONENT}/index.js?v=1")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert base64.b64encode(WASM) not in script.content
    assert b"./re_viewer_bg.wasm?v=" in script.content


@pytest.mark.parametrize("encoding", ["br", "gzip"])
def test_the_wasm_comes_whole_typed_for_streaming_compilation_and_cached_for_good(served: TestClient, encoding: str) -> None:
    wasm: httpx.Response = served.get(f"{COMPONENT}/re_viewer_bg.wasm", headers={"Accept-Encoding": encoding})
    assert wasm.status_code == 200
    assert wasm.headers["content-type"] == "application/wasm"
    assert "immutable" in wasm.headers["cache-control"]
    assert ("content-encoding" in wasm.headers) == (encoding == "br")
    assert wasm.content == WASM  # the client has unpacked it


def test_a_broken_download_of_the_wasm_is_tried_again(served: TestClient, tmp_path: Path) -> None:
    """Runs the served script's own loader on a network that breaks off twice, then on one that never works."""
    node: str | None = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    loader: str = served.get(f"{COMPONENT}/index.js").text.split("import.meta.url); ", 1)[1]
    harness: Path = tmp_path / "loader.mjs"
    harness.write_text(f"""
globalThis.setTimeout = (done) => queueMicrotask(done);
const load = () => null, u = null;
for (const failures of [2, Infinity]) {{
  let calls = 0;
  globalThis.fetch = async () => null;
  WebAssembly.compileStreaming = async () => {{ if (++calls <= failures) throw new TypeError("Load failed"); return "module"; }};
  const result = await ({loader.rstrip(";")}).catch(String);
  console.log(calls, result);
}}
""")
    done = subprocess.run([node, str(harness)], capture_output=True, text=True, check=True)
    assert done.stdout.splitlines() == ["3 module", "4 TypeError: Load failed"]


def test_the_video_trimmer_wasm_comes_compressed_and_cached(tmp_path: Path) -> None:
    trimmer: Path = tmp_path / "ffmpeg-core.wasm"
    trimmer.write_bytes(WASM)
    split: SplitViewer | None = split_viewer(BUNDLE)
    assert split is not None
    client: TestClient = TestClient(RerunWebAssets(Starlette(), split, trimmer=trimmer))
    answer: httpx.Response = client.get("/static/ffmpeg/ffmpeg-core.wasm", headers={"Accept-Encoding": "br"})
    assert answer.content == WASM
    assert answer.headers["content-encoding"] == "br"
    assert "max-age=" in answer.headers["cache-control"]


def test_every_other_request_goes_to_gradio(served: TestClient) -> None:
    assert served.get("/config").content == b"from gradio"
    assert served.get(f"{COMPONENT}/style.css").content == b"from gradio"


def test_a_script_of_another_shape_is_left_alone() -> None:
    assert split_viewer(b"export default 1;") is None
