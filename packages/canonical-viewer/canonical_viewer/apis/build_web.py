"""Build the canonical web viewer in the stock ``/rerun-viewer/<version>/`` layout."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from canonical_viewer import PACKAGE_DIR
from canonical_viewer.apis import prepare_rerun

WASM: Path = PACKAGE_DIR / "target/wasm32-unknown-unknown/web/canonical_viewer_web.wasm"

# Rerun's build-wasm.mjs patches these two wasm-bindgen 0.2.130 blocks so callbacks/finalizers after deinit() do not touch null `wasm`.
CLOSURE_DTORS: tuple[str, str] = (
    """const CLOSURE_DTORS = (typeof FinalizationRegistry === 'undefined')
        ? { register: () => {}, unregister: () => {} }
        : new FinalizationRegistry(state => wasm.__wbindgen_destroy_closure(state.a, state.b));""",
    """const CLOSURE_DTORS = (typeof FinalizationRegistry === 'undefined')
        ? { register: () => {}, unregister: () => {} }
        : new FinalizationRegistry(state => {
        if (wasm) wasm.__wbindgen_destroy_closure(state.a, state.b);
    });""",
)
MAKE_MUT_CLOSURE: tuple[str, str] = (
    """function makeMutClosure(arg0, arg1, f) {
        const state = { a: arg0, b: arg1, cnt: 1 };
        const real = (...args) => {

            // First up with a closure we increment the internal reference
            // count. This ensures that the Rust closure environment won't
            // be deallocated while we're invoking it.
            state.cnt++;
            const a = state.a;
            state.a = 0;
            try {
                return f(a, state.b, ...args);
            } finally {
                state.a = a;
                real._wbg_cb_unref();
            }
        };
        real._wbg_cb_unref = () => {
            if (--state.cnt === 0) {
                wasm.__wbindgen_destroy_closure(state.a, state.b);
                state.a = 0;
                CLOSURE_DTORS.unregister(state);
            }
        };
        CLOSURE_DTORS.register(real, state, state);
        return real;
    }""",
    """function makeMutClosure(arg0, arg1, f) {
        const state = { a: arg0, b: arg1, cnt: 1 };
        const real = (...args) => {
            state.cnt++;
            const a = state.a;
            state.a = 0;
            try {
                if (!wasm) return;
                return f(a, state.b, ...args);
            } finally {
                state.a = a;
                real._wbg_cb_unref();
            }
        };
        real._wbg_cb_unref = () => {
            if (--state.cnt === 0) {
                if (wasm) wasm.__wbindgen_destroy_closure(state.a, state.b);
                state.a = 0;
                CLOSURE_DTORS.unregister(state);
            }
        };
        CLOSURE_DTORS.register(real, state, state);
        return real;
    }""",
)

LAZY_STATE: re.Pattern[str] = re.compile(r"^ {4}let ([\w, ]+?)( = null)?;$", flags=re.MULTILINE)
FINALIZE_INIT: re.Pattern[str] = re.compile(r"function __wbg_finalize_init\([^)]*\) \{([\s\S]*?)return wasm;")
CLASS_FINALIZER: re.Pattern[str] = re.compile(r"new FinalizationRegistry\(ptr => wasm\.(\w+)\(ptr, 1\)\)")


def npm_module(no_modules_js: str) -> str:
    head, tail = "let wasm_bindgen = (function(exports) {", "return Object.assign(__wbg_init, { initSync }, exports);\n})({ __proto__: null });"
    if not no_modules_js.startswith(head) or tail not in no_modules_js:
        raise ValueError("unexpected wasm-bindgen no-modules layout")
    body: str = no_modules_js[len(head) : no_modules_js.rindex(tail)]
    lazy: dict[str, str] = {n: "undefined" if m.group(2) is None else "null" for m in LAZY_STATE.finditer(body) for n in m.group(1).split(", ")}
    finalize = FINALIZE_INIT.search(body)
    if finalize is None:
        raise ValueError("unexpected wasm-bindgen output: __wbg_finalize_init is missing")
    inst: list[str] = re.findall(r"^\s*(\w+) = ", finalize.group(1), flags=re.MULTILINE)
    if "wasm" not in inst:
        raise ValueError("unexpected wasm-bindgen output: deinit() would miss instance state ['wasm']")
    missing: list[str] = [n for n in inst if n not in lazy]
    if missing:
        raise ValueError(f"unexpected wasm-bindgen output: deinit() would miss instance state {missing}")
    for original, patched in (CLOSURE_DTORS, MAKE_MUT_CLOSURE):
        if original not in body:
            raise ValueError("unexpected wasm-bindgen output: a block Rerun's npm build patches is missing")
        body = body.replace(original, patched)
    body = CLASS_FINALIZER.sub(r"new FinalizationRegistry(ptr => { if (wasm) wasm.\1(ptr, 1); })", body)
    if len(re.findall(r"new FinalizationRegistry\(", body)) != len(re.findall(r"new FinalizationRegistry\(\w+ => \{\s*if \(wasm\)", body)):
        raise ValueError("unexpected wasm-bindgen output: a finalizer calls wasm after deinit()")
    resets = "".join(f"  {n} = {v};\n" for n, v in lazy.items())
    return f"\nexport default function() {{\nconst exports = {{ __proto__: null }};\n{body}\n\nfunction deinit() {{\n{resets}}}\n\nreturn Object.assign(__wbg_init, {{ initSync, deinit }}, exports);\n}}\n"


@dataclass
class BuildWebConfig:
    stock_dir: Path
    out_dir: Path
    cargo_home: Path = Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo")))
    wasm_opt: bool = True
    toolchain_prefix: Path | None = None


def write_layout(out_dir: Path, stock_dir: Path, js: str, wasm: Path) -> None:
    shutil.copytree(stock_dir, out_dir, ignore=shutil.ignore_patterns("SHA256SUMS", "re_viewer.js", "re_viewer_bg.wasm", "*.br"))
    (out_dir / "re_viewer.js").write_text(js)
    (out_dir / "npm/re_viewer.js").write_text(npm_module(js))
    for rel in ("re_viewer_bg.wasm", "npm/re_viewer_bg.wasm"):
        shutil.copyfile(wasm, out_dir / rel)
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out_dir)}" for p in sorted(out_dir.rglob("*")) if p.is_file()]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    for p in out_dir.rglob("*"):
        p.chmod(0o775 if p.is_dir() else 0o644)
    out_dir.chmod(0o775)


def main(config: BuildWebConfig) -> None:
    if not (config.stock_dir / "npm/index.js").is_file():
        raise FileNotFoundError(f"{config.stock_dir} is not a stock web viewer directory: npm/index.js is missing")
    prepare_rerun.main(prepare_rerun.PrepareRerunConfig(cargo_home=config.cargo_home))
    prefix: Path = config.toolchain_prefix or Path(os.environ["CONDA_PREFIX"])
    # Without CONDA_BUILD: re_build_tools runs `cargo metadata` on the patched crate, which fails outside Rerun's workspace.
    env: dict[str, str] = {k: v for k, v in os.environ.items() if k != "CONDA_BUILD"} | {
        "CC_wasm32_unknown_unknown": f"{prefix}/bin/clang",
        "AR_wasm32_unknown_unknown": f"{prefix}/bin/ar",
        "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS": "--cfg=web_sys_unstable_apis",
    }
    t0: float = time.perf_counter()
    subprocess.run(["nice", "-n", "10", "cargo", "build", "--profile", "web", "--locked", "--manifest-path", "rust/Cargo.toml", "--target-dir", "target", "-p", "canonical-viewer-web", "--target", "wasm32-unknown-unknown"], cwd=PACKAGE_DIR, env=env, check=True)
    print(f"cargo build: {time.perf_counter() - t0:.0f} s")
    config.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{config.out_dir.name}-", dir=config.out_dir.parent) as tmp:
        staging: Path = Path(tmp)
        subprocess.run(["wasm-bindgen", str(WASM), "--out-dir", str(staging / "bindgen"), "--out-name", "re_viewer", "--target", "no-modules", "--no-typescript"], check=True)
        bg: Path = staging / "bindgen/re_viewer_bg.wasm"
        if config.wasm_opt:
            t0, opt = time.perf_counter(), staging / "bindgen/re_viewer_bg.opt.wasm"
            subprocess.run(["wasm-opt", "-O2", "--enable-bulk-memory", "--enable-nontrapping-float-to-int", "--enable-sign-ext", "--enable-mutable-globals", "--enable-reference-types", "--enable-multivalue", "--strip-debug", str(bg), "-o", str(opt)], check=True)
            print(f"wasm-opt: {time.perf_counter() - t0:.0f} s")
            bg = opt
        write_layout(staging / "viewer", config.stock_dir, (staging / "bindgen/re_viewer.js").read_text(), bg)
        if config.out_dir.exists():
            config.out_dir.rename(staging / "previous")
        (staging / "viewer").rename(config.out_dir)
    print(f"wrote {config.out_dir} (re_viewer_bg.wasm {(config.out_dir / 're_viewer_bg.wasm').stat().st_size / 1e6:.1f} MB)")
