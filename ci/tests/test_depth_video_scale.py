"""The ARKitScenes depth-video encoding has one value in three places, and they must agree.

dataforge writes the ARKit depth layer with ``arkitscenes_source.DEPTH_MM_PER_CODE`` / ``DEPTH_METER`` /
``DEPTH_RANGE_CODES`` and ``arkitscenes_layers.DEPTH_QP`` / ``DEPTH_GOP`` / ``DEPTH_CHUNK_FRAMES``. The consumers
(zipdepth, gauss-surf, prompt-da's readers) and prompt-da's PromptDA writer take the restated copies in
``arkitscenes_download/paths.py``: those environments do not install dataforge, and the catalog readers multiply codes by
``DEPTH_CODE_MM`` instead of reading the stream's ``meter``. A scale changed on one side only would read every depth
1.33x off without an error. This test reads the sources as text (``ast``), so it needs none of the packages installed.
"""

import ast
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATAFORGE: Path = REPO_ROOT / "packages/dataforge/dataforge/datasets"
PATHS: Path = REPO_ROOT / "packages/arkitscenes-download/arkitscenes_download/paths.py"
PROMPTDA_WRITER: Path = REPO_ROOT / "packages/prompt-da/src/rerun_prompt_da/apis/prompt_da_arkitscenes.py"


def module_constants(path: Path) -> dict[str, object]:
    """Module-level ``NAME = <expression>`` values that evaluate from literals and earlier constants (``float(X)``, ``20 * X``)."""
    constants: dict[str, object] = {}
    for node in ast.parse(path.read_text()).body:
        target: ast.expr | None = node.target if isinstance(node, ast.AnnAssign) else node.targets[0] if isinstance(node, ast.Assign) else None
        if not isinstance(target, ast.Name) or node.value is None:
            continue
        try:
            constants[target.id] = eval(compile(ast.Expression(node.value), str(path), "eval"), {"__builtins__": {"float": float, "int": int}}, dict(constants))
        except (NameError, TypeError, AttributeError):
            continue  # an import-dependent value: not a constant this test compares
    return constants


def test_the_consumers_copy_of_the_depth_encoding_matches_dataforges() -> None:
    source: dict[str, object] = module_constants(DATAFORGE / "arkitscenes_source.py")
    layers: dict[str, object] = module_constants(DATAFORGE / "arkitscenes_layers.py")
    restated: dict[str, object] = module_constants(PATHS)
    assert restated["DEPTH_CODE_MM"] == source["DEPTH_MM_PER_CODE"] == restated["DEPTH_MM_PER_CODE"]
    for name in ("DEPTH_METER", "DEPTH_RANGE_CODES"):
        assert restated[name] == source[name], name
    for name in ("DEPTH_QP", "DEPTH_GOP", "DEPTH_CHUNK_FRAMES"):
        assert restated[name] == layers[name], name


def test_the_promptda_writer_encodes_with_the_restated_scale() -> None:
    """The PromptDA layer's codes use the same millimetres per code as the ARKit depth layer (the readers assume one scale)."""
    tree: ast.Module = ast.parse(PROMPTDA_WRITER.read_text())
    imported: set[str] = {
        alias.name for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "arkitscenes_download.paths" for alias in node.names
    }
    assert {"DEPTH_MM_PER_CODE", "DEPTH_METER", "DEPTH_RANGE_CODES"} <= imported
    scales: list[str] = [
        ast.unparse(node.args[1])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "millimetres_to_codes"
    ]
    assert scales and set(scales) == {"DEPTH_MM_PER_CODE"}, scales
