"""One Rerun viewer: only packages/canonical-viewer builds a re_viewer App or a viewer binary.

Every other package reaches the viewer as an extension (`canonical_viewer_extension::Extension`, listed in
`canonical_viewer::EXTENSIONS`), so native, headless and web runs, tests and measurements all carry every extension and
every Rerun patch. A second App drifts: it misses the other extensions and the canonical device request, and its pictures
and timings stop matching what people open (AGENTS.md, "One Rerun viewer").
"""

import posixpath
import re
import subprocess
from pathlib import Path
from typing import Any

import tomllib
from test_one_onnxruntime import _locked_packages  # pyrefly: ignore[missing-import]  (ci/tests import)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
CANONICAL: str = "packages/canonical-viewer/"
RULE: str = (
    "Only packages/canonical-viewer may build a re_viewer App or a viewer binary; register an Extension in "
    "canonical_viewer::EXTENSIONS instead (AGENTS.md, 'One Rerun viewer')"
)
# Rust lexical forms that are not code: raw strings (`r#"..."#`, `br"..."`) and char literals (`'"'`, `'\u{7f}'`).
# A quote followed by an identifier and no closing quote is a lifetime, which stays code.
RAW_STRING: re.Pattern[str] = re.compile(r'b?r(#*)"')
CHAR_LITERAL: re.Pattern[str] = re.compile(r"'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)|[^\\'\n])'")
TIGHT_PUNCTUATION: re.Pattern[str] = re.compile(r"\s*(::|[<>,()=])\s*")
# Cargo: the tables that declare dependencies, and the features that link a native or web viewer binary.
DEPENDENCY_TABLES: tuple[str, ...] = ("dependencies", "dev-dependencies", "build-dependencies")
CANONICAL_CHANNEL: str = "https://prefix.dev/ai-demos"
VIEWER_FEATURES: dict[str, frozenset[str]] = {
    "rerun": frozenset({"native_viewer", "web_viewer"}),
    "re_viewer": frozenset({"default_web"}),
}


def _tracked(pattern: str) -> list[str]:
    listed: str = subprocess.run(["git", "ls-files", "-z", "--", pattern], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout
    return [name for name in listed.split("\0") if name]


def rust_code(text: str) -> str:
    """`text` as the compiler's tokens see it: comments (nested block comments too) and string, raw-string, byte and
    char literals become one space each, and whitespace collapses, tight around path and generic punctuation."""
    out: list[str] = []
    i: int = 0
    while i < len(text):
        raw: re.Match[str] | None = RAW_STRING.match(text, i) if i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_") else None
        char: re.Match[str] | None = CHAR_LITERAL.match(text, i)
        if text.startswith("//", i):
            end: int = text.find("\n", i)
            i = len(text) if end < 0 else end
        elif text.startswith("/*", i):
            depth, i = 1, i + 2
            while i < len(text) and depth:
                if text.startswith("/*", i):
                    depth, i = depth + 1, i + 2
                elif text.startswith("*/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
        elif raw:
            end = text.find('"' + raw.group(1), raw.end())
            i = len(text) if end < 0 else end + 1 + len(raw.group(1))
        elif text[i] == '"':
            i += 1
            while i < len(text) and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i += 1
        elif char:
            i = char.end()
        else:
            out.append(text[i])
            i += 1
            continue
        out.append(" ")
    return TIGHT_PUNCTUATION.sub(r"\1", " ".join("".join(out).split()))


def viewer_constructions(text: str) -> list[str]:
    """Every place a Rust source starts a viewer: Rerun's or eframe's native loop, `rerun::run`, or, in a source that names
    re_viewer, an App (`new`, `with_commands`, an egui_kittest Harness of App, under any `use ... as` or `type` alias)."""
    if not re.search(r"re_viewer|run_native|rerun", text):
        return []
    code: str = rust_code(text)
    patterns: list[str] = [r"\brun_native(?:_app)?\(", r"\brerun::run\("]
    if "re_viewer" in code:
        names: set[str] = {"App", *re.findall(r"\bApp as (\w+)", code), *re.findall(r"\btype (\w+)=(?:\w+::)*App\b", code)}
        app: str = "|".join(sorted(names))
        patterns += [rf"\b(?:{app})::(?:new|with_commands)\(", rf"\bHarness::<(?:\w+::)*(?:{app})\b"]
    return [match.group(0) for match in re.finditer("|".join(patterns), code)]


def workspace_renames(name: str, manifests: dict[str, dict[str, Any]]) -> dict[str, str]:
    """`package = ...` renames in the `[workspace.dependencies]` of the workspace that owns manifest `name`: the one its
    `package.workspace` names, else the nearest manifest with a `[workspace]` table at or above it."""
    explicit: str | None = manifests[name].get("package", {}).get("workspace")
    directories: list[str] = [posixpath.join(posixpath.dirname(name), explicit)] if explicit else [posixpath.dirname(name)]
    while not explicit and directories[-1]:
        directories.append(posixpath.dirname(directories[-1]))
    for directory in directories:
        workspace: dict[str, Any] | None = manifests.get(posixpath.normpath(posixpath.join(directory, "Cargo.toml")), {}).get("workspace")
        if workspace is not None:
            return {
                key: entry["package"] for key, entry in workspace.get("dependencies", {}).items() if isinstance(entry, dict) and "package" in entry
            }
    return {}


def viewer_features(manifest: dict[str, Any], renames: dict[str, str]) -> list[str]:
    """`crate/feature` for every viewer feature a Cargo manifest enables: on a dependency (renamed with `package = ...`,
    here or, for `workspace = true`, in `renames`) or through a `[features]` entry that forwards to one."""
    tables: list[dict[str, Any]] = [manifest.get(table, {}) for table in DEPENDENCY_TABLES]
    tables += [target.get(table, {}) for target in manifest.get("target", {}).values() for table in DEPENDENCY_TABLES]
    tables.append(manifest.get("workspace", {}).get("dependencies", {}))
    found: list[str] = []
    packages: dict[str, str] = {}
    for table in tables:
        for key, entry in table.items():
            spec: dict[str, Any] = entry if isinstance(entry, dict) else {}
            crate: str = spec.get("package") or (renames.get(key, key) if spec.get("workspace") else key)
            packages[key] = crate
            found += [f"{crate}/{feature}" for feature in spec.get("features", []) if feature in VIEWER_FEATURES.get(crate, ())]
    for entries in manifest.get("features", {}).values():
        for entry in entries:
            alias, _, feature = entry.partition("/")
            crate = packages.get(alias.removesuffix("?"), alias.removesuffix("?"))
            if feature in VIEWER_FEATURES.get(crate, ()):
                found.append(f"{crate}/{feature} (via {entry})")
    return found


def manifest_violations(manifests: dict[str, dict[str, Any]]) -> list[str]:
    """`path: crate/feature` for every viewer feature enabled outside packages/canonical-viewer."""
    return [
        f"{name}: {hit}"
        for name, manifest in manifests.items()
        if not name.startswith(CANONICAL)
        for hit in viewer_features(manifest, workspace_renames(name, manifests))
    ]


def test_only_the_canonical_viewer_constructs_a_viewer() -> None:
    found: list[str] = [
        f"{name}: {hit}"
        for name in _tracked("*.rs")
        if not name.startswith(CANONICAL)
        for hit in viewer_constructions((REPO_ROOT / name).read_text(errors="replace"))
    ]
    assert not found, f"{RULE}: {found}"


def test_only_the_canonical_viewer_links_a_viewer_binary() -> None:
    found: list[str] = manifest_violations({name: tomllib.loads((REPO_ROOT / name).read_text()) for name in _tracked("*Cargo.toml")})
    assert not found, f"{RULE}: {found}"


def test_the_guard_reads_rust_as_code() -> None:
    planted: str = """use re_viewer::{App as ViewerApp, external::eframe};
fn start<'a>(cc: &'a eframe::CreationContext<'_>) {
    let quote = '"';
    let one = re_viewer::App::new(token, info, env, options, cc, None, rt);
    let label = "done";
    let two = ViewerApp::with_commands(
        token, info, env, options, cc, None, rt, commands,
    );
    let harness = egui_kittest::Harness::<
        re_viewer::App,
    >::builder();
}
type Viewer = re_viewer::App;
fn three() { Viewer::new(token, info, env, options, cc, None, rt); eframe::run_native("x", options, creator); }
"""
    assert viewer_constructions(planted) == [
        "App::new(",
        "ViewerApp::with_commands(",
        "Harness::<re_viewer::App",
        "Viewer::new(",
        "run_native(",
    ]
    text_only: str = """use re_viewer::App;
// A line comment: App::new(
/* A block comment /* nested: App::new( */ still a comment: App::new( */
const A: &str = "App::new(";
const B: &str = r#"App::new(" and "#;
const C: &[u8] = br"App::new(";
const D: char = '\\'';
struct App;
"""
    assert viewer_constructions(text_only) == []
    assert viewer_constructions("struct App;\nfn main() { App::new(); }\n") == [], "an App unrelated to re_viewer"


def test_the_guard_reads_cargo_dependencies() -> None:
    member: dict[str, Any] = tomllib.loads(
        '[package]\nname = "demo"\n[package.metadata.rerun]\nfeatures = ["native_viewer"]\n'
        '[dependencies]\nrerun = { workspace = true, features = ["sdk", "native_viewer"] }\n'
        'viewer = { package = "re_viewer", features = ["default_web"], optional = true }\n'
        "[target.'cfg(target_arch = \"wasm32\")'.dependencies]\nweb = { workspace = true }\n"
        '[features]\napp = ["viewer?/default_web", "web/web_viewer"]\n'
    )
    workspace_a: dict[str, Any] = tomllib.loads('[workspace]\n[workspace.dependencies]\nweb = { package = "rerun", version = "1" }\n')
    workspace_b: dict[str, Any] = tomllib.loads('[workspace]\n[workspace.dependencies]\nweb = { package = "re_renderer", version = "1" }\n')
    manifests: dict[str, dict[str, Any]] = {
        "packages/a/Cargo.toml": workspace_a,
        "packages/a/crates/demo/Cargo.toml": member,
        "packages/b/Cargo.toml": workspace_b,
    }
    assert manifest_violations(manifests) == [
        "packages/a/crates/demo/Cargo.toml: rerun/native_viewer",
        "packages/a/crates/demo/Cargo.toml: re_viewer/default_web",
        "packages/a/crates/demo/Cargo.toml: re_viewer/default_web (via viewer?/default_web)",
        "packages/a/crates/demo/Cargo.toml: rerun/web_viewer (via web/web_viewer)",
    ], "workspace b's `web` rename must not shadow workspace a's"
    explicit: dict[str, Any] = {**member, "package": {"name": "demo", "workspace": "../../../b"}}
    assert workspace_renames("packages/a/crates/demo/Cargo.toml", {**manifests, "packages/a/crates/demo/Cargo.toml": explicit}) == {
        "web": "re_renderer"
    }


def gradio_rerun_violations(lock_text: str, manifest: dict[str, Any], locked: dict[tuple[str, str], list[str]]) -> list[str]:
    """Every way an environment could take gradio-rerun other than the one pinned ai-demos conda gradio-rerun-canonical
    (the canonical web viewer): a PyPI gradio-rerun or a gradio-rerun-src dependency, a pin without an exact version,
    a literal build and the ai-demos channel, two different pins, or any locked gradio-rerun package other than the
    pinned build, per environment and platform."""
    found: list[str] = []
    pins: dict[str, tuple[str, str]] = {}
    for name, feature in manifest.get("feature", {}).items():
        tables: dict[str, dict[str, Any]] = {name: feature} | {f"{name}.target.{target}": t for target, t in feature.get("target", {}).items()}
        for where, table in tables.items():
            found += [f"pixi.toml [feature.{where}]: PyPI gradio-rerun" for key in table.get("pypi-dependencies", {}) if key == "gradio-rerun"]
            found += [f"pixi.toml [feature.{where}]: gradio-rerun-src" for key in table.get("dependencies", {}) if key == "gradio-rerun-src"]
            pin: Any = table.get("dependencies", {}).get("gradio-rerun-canonical")
            if pin is None:
                continue
            spec: dict[str, Any] = pin if isinstance(pin, dict) else {"version": pin}
            version, build, channel = str(spec.get("version", "")), str(spec.get("build", "")), str(spec.get("channel", "")).rstrip("/")
            if re.fullmatch(r"==\d+(\.\d+)*", version) and re.fullmatch(r"[A-Za-z0-9_.]+", build) and channel == CANONICAL_CHANNEL:
                pins[where] = (version.removeprefix("=="), build)
            else:
                found.append(
                    f"pixi.toml [feature.{where}]: gradio-rerun-canonical needs an exact version, a literal build and {CANONICAL_CHANNEL}: {spec}"
                )
    if len(set(pins.values())) != 1:
        found.append(f"pixi.toml: gradio-rerun-canonical needs exactly one valid pin, found {len(set(pins.values()))}: {pins}")
    package_section: str = lock_text.split("\npackages:\n", maxsplit=1)[1]
    found += [f"pixi.lock: source build {name}" for name in re.findall(r"^- conda_source: (gradio-rerun-src\S*)", package_section, re.M)]
    if len(set(pins.values())) == 1:
        version, build = next(iter(pins.values()))
        expected: str = f"conda:{CANONICAL_CHANNEL}/noarch/gradio-rerun-canonical-{version}-{build}.conda"
        found += [
            f"pixi.lock {environment} {platform}: {locator}"
            for (environment, platform), locators in sorted(locked.items())
            for locator in locators
            if re.search(r"gradio[-_]rerun", locator) and locator != expected
        ]
    return found


def test_every_env_takes_gradio_rerun_from_the_canonical_conda_package() -> None:
    locked: dict[tuple[str, str], list[str]] = _locked_packages()
    found: list[str] = gradio_rerun_violations((REPO_ROOT / "pixi.lock").read_text(), tomllib.loads((REPO_ROOT / "pixi.toml").read_text()), locked)
    assert not found, (
        f"gradio-rerun comes only from ai-demos' conda gradio-rerun-canonical, with one exact pin (AGENTS.md, 'One Rerun viewer'): {found}"
    )
    envs: set[str] = {environment for (environment, _), locators in locked.items() if any("gradio-rerun-canonical" in loc for loc in locators)}
    assert envs, "no env resolves gradio-rerun-canonical"


def test_the_gradio_rerun_guard_sees_every_other_source() -> None:
    lock: str = (
        "version: 6\npackages:\n"
        "- pypi: https://files.pythonhosted.org/gradio_rerun-0.44.0-py3-none-any.whl\n  name: gradio-rerun\n  version: 0.44.0\n"
        "- conda_source: gradio-rerun-src[0f13b6dc] @ recipes/gradio-rerun-src\n  variants:\n"
    )
    good: str = 'gradio-rerun-canonical = { version = "==0.44.0", build = "canonical_x_2", channel = "https://prefix.dev/ai-demos" }\n'
    reordered: str = 'gradio-rerun-canonical = { channel = "https://prefix.dev/ai-demos/", build = "canonical_x_2", version = "==0.44.0" }\n'
    url: str = "conda:https://prefix.dev/ai-demos/noarch/gradio-rerun-canonical-0.44.0-canonical_x_2.conda"
    locked: dict[tuple[str, str], list[str]] = {
        ("a", "linux-64"): [url, "conda:https://prefix.dev/conda-forge/noarch/gradio-6.conda"],
        ("b", "linux-64"): ["conda:https://prefix.dev/ai-demos/noarch/gradio-rerun-canonical-0.44.0-canonical_y_1.conda"],
        ("c", "osx-arm64"): ["pypi:https://files.pythonhosted.org/gradio_rerun-0.44.0-py3-none-any.whl"],
    }
    manifest: dict[str, Any] = tomllib.loads(
        f"[feature.a.dependencies]\n{good}[feature.b.target.linux-64.dependencies]\n{reordered}"
        '[feature.c.pypi-dependencies]\ngradio-rerun = "==0.44.0"\n'
        '[feature.d.dependencies]\ngradio-rerun-src = { path = "recipes/gradio-rerun-src" }\n'
    )
    assert gradio_rerun_violations(lock, manifest, locked) == [
        "pixi.toml [feature.c]: PyPI gradio-rerun",
        "pixi.toml [feature.d]: gradio-rerun-src",
        "pixi.lock: source build gradio-rerun-src[0f13b6dc]",
        "pixi.lock b linux-64: conda:https://prefix.dev/ai-demos/noarch/gradio-rerun-canonical-0.44.0-canonical_y_1.conda",
        "pixi.lock c osx-arm64: pypi:https://files.pythonhosted.org/gradio_rerun-0.44.0-py3-none-any.whl",
    ], "equal pins in another key order are one pin; every other source is reported"
    wildcard: dict[str, Any] = tomllib.loads('[feature.a.dependencies]\ngradio-rerun-canonical = "*"\n')
    assert any("needs an exact version" in line for line in gradio_rerun_violations(lock, wildcard, {}))
    split: dict[str, Any] = tomllib.loads(
        f"[feature.a.dependencies]\n{good}[feature.b.dependencies]\n{good.replace('canonical_x_2', 'canonical_z_3')}"
    )
    assert any("found 2" in line for line in gradio_rerun_violations("version: 6\npackages:\n", split, {}))
    base_and_target: dict[str, Any] = tomllib.loads(
        f"[feature.a.dependencies]\n{good}[feature.a.target.linux-64.dependencies]\n{good.replace('canonical_x_2', 'canonical_z_3')}"
    )
    assert any("found 2" in line for line in gradio_rerun_violations("version: 6\npackages:\n", base_and_target, {}))
    unpinned: list[str] = gradio_rerun_violations("version: 6\npackages:\n", tomllib.loads("[feature.a.dependencies]\n"), {("a", "linux-64"): [url]})
    assert any("found 0" in line for line in unpinned), "no pin: the source guarantee is lost, not skipped"
