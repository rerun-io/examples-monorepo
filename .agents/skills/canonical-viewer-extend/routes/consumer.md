# Consumer: Gradio env, HF Space, page, native tool

The consumer's own lock decides which viewer it runs, not the monorepo's.

- **Gradio env**: compose `common` or restate its `gradio-rerun-canonical` pin (model: `[feature.fdanyone-rerun]`);
  conda is the only source (`ci/tests/test_one_rerun_viewer.py`). An env that took gradio-rerun from PyPI loses
  files on the switch: reinstall it (AGENTS.md "One Rerun viewer").
- **HF Space**: pin `gradio-rerun-canonical` by exact version and build, copy ai-demos'
  `conda-pypi-map-ai-demos.json`, and pin our Python packages to the producing revision (zerogpu-pixi-space skill).
- **Pages**: unpinned pages open `versions.json` `canonical`; `data-version` pages open that folder
  (`agent-fleet:config/html-artifacts/rerun-viewer/embed.js`). Public pages carry their own copy. On iPad or iPhone,
  check the backend first ([../webkit.md](../webkit.md)).
- **Native tools**: `RerunTyroConfig` spawns `rerun-canonical` when it is on PATH; rerun-viewer-validation scripts
  take `--rerun-bin rerun-canonical`.

Done: the consumer's real lock or host record names the pinned build, and the deployed app, Space or page renders
extension data; record its URL and the viewer asset it loaded.
