# Upstream-source recipes

Each directory here builds one upstream project, pinned to a single commit, as a conda package with
rattler-build (`recipe.yaml` beside a `[package]` manifest, backend `pixi-build-rattler-build`).
Environments consume it as a source dependency: `<name> = { path = "recipes/<name>" }`. The exception is
`colmap-src`, which holds only patches ("colmap-src" below).
`packages/` holds only our own code; slam-rs and dpretrieval stay there (see the follow-up below).

| Package | Upstream, pinned source | Licence | Patches | Consuming features |
| --- | --- | --- | --- | --- |
| `artifixer-src` | [nv-tlabs/ArtiFixer](https://github.com/nv-tlabs/ArtiFixer) archive `a392c4d`, sha256 `8ba96ea0…`; installs `model_training` (the video model that repairs renders of a splat scene): ONLY the modules that inference imports (transformer, few-step pipeline, scheduler, pose math), pure PyTorch; training, evaluation and `thirdparty` are left out | not declared in the recipe (`LICENSE` shipped) | 1 (importing the transformer does not ask for a GPU) | `studiorecon` (linux-64, linux-aarch64) |
| `asog-src` | [arrival-space/animated-sog](https://github.com/arrival-space/animated-sog) archive `bc976cf`, sha256 `0beb3975…`; installs `asog` (the Animated SOG `.asog` encoder and reference decoder, `python/`), pure Python, numpy only (the SH palette k-means uses the environment's CUDA torch); the JS players and the flip-book pipeline are not used | not declared in the recipe | 1 (hook: `encode_runtime` takes the in-memory `TrigsRuntime` that `encode` reads from a `.trigsbin`, so `packages/open4dgs` encodes a checkpoint without writing one) | `open4dgs`, `fdanyone-rerun` (linux-64, linux-aarch64) |
| `asmk-src` | [jenicek/asmk](https://github.com/jenicek/asmk) git `2a96d9c`; pure Python: the Cython `asmk.hamming` is `packages/asmk-rs`'s `asmk_rs` | not declared in the recipe | 2 (`pyproject.toml`; `asmk.hamming` → `asmk_rs`, no `setup.py`) | `mast3r-slam` (linux-64) |
| `brush-src` | [ArthurBrussee/brush](https://github.com/ArthurBrussee/brush) git `94ee1d8` (SnugBox/AccuTile + native CubeCL Metal) | Apache-2.0 (`LICENSE`) | 10 (`01` observer, `02` RT8 fold + `half_max_render_fov`, `03` RT8 gradient, `04` bwd compact adjoints/stripes, `05` fused L1/SSIM loss in `sampled.rs`, `06` non-Apple plane32 8-bit sort in `bytes.rs`, `07` `BackwardImage` pass, `08` zero-readback mechanism + `IntersectionBudget` in `capacity.rs`/`cached_tile_offsets.rs`, `09` 2× SSIM backward, `10` sparse `SampledImage` forward; `05`–`10` are a stated exception carrying k1-splat renderer kernels as new files + small hooks under one shared pin) | `gsplat-rust-renderer`, `canonical-viewer` |
| `colmap-src` | [colmap/colmap](https://github.com/colmap/colmap) git `137f2168` (main, 4.3.0.dev0), libcolmap + pycolmap with `CASPAR_ENABLED=ON`, CUDA 13, sm_86 + sm_89 + sm_120 (linux-64) / sm_121 (linux-aarch64) | BSD-3-Clause (`LICENSE`) | 8 (two Caspar adapters, `OPENCV_FISHEYE` and fixed-calibration `FULL_OPENCV`; a database rollback hook; the PCG beta fix and the reduced camera system; the diag-exit status; `sensor_from_rig` refinement; the adapters and the rig refinement each carry a Symforce-generated fp32 kernel patch; every patched file is sha256-checked in `patches/SHA256SUMS` before the build; see "Patch or package" and `patches/PROVENANCE.md`) | none: patches only; ai-demos `colmap-caspar` builds them and `colsfm` installs that package ("colmap-src" below) |
| `dinov2-src` | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) archive `7764ea0`, sha256 `c27dcdaf…`; installs `$PREFIX/share/dinov2` | Apache-2.0 (`LICENSE`) | 0 | `monoprior`, `viewnext-src`, `viewnext-rerun` (linux-64, linux-aarch64) |
| `dinov3-src` | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) archive `5aa7e93`, sha256 `194fc7a6…` | DINOv3 License (`LICENSE.md`) | 0 | `posekit`, `mv-api`, `mamma`, `exo-calib`, `selfcap-curate`, `posekit-sam3d-body`, `metrictrail`, `open4dgs` |
| `dmap-src` | [cvg/dmap](https://github.com/cvg/dmap) archive `0892180`, sha256 `280b7a17…`; installs `dmap` and its solver `dsolve`, pure Python (Triton kernels are generated and compiled at first use) | Apache-2.0 (`LICENSE`, `NOTICE`) | 3 (dependency swap: the starting cameras are written as COLMAP text instead of through pycolmap; torch 2.12: the solver measures the cuBLAS workspace size that only torch 2.13 reports; hook: the memory plan takes the size of models that are loaded already) | `monoprior`, `viewnext-rerun`, `photo-spin` (linux-64, linux-aarch64) |
| `egohand-src` | [NVIDIA/IsaacCapture](https://github.com/NVIDIA/IsaacCapture) archive `479063c` (`src/python/isaaccapture_egopost`), sha256 `49dd5594…`; installs `egohand` and `egohand_inference` | OpenMDW-1.1 (+ `THIRD_PARTY_LICENSES.md`) | 6 | `posekit`, `mv-api`, `mamma`, `exo-calib`, `selfcap-curate` |
| `fastgraphcompute-src` | [jkiesele/FastGraphCompute](https://github.com/jkiesele/FastGraphCompute) archive `4044d7d`, sha256 `687f86b0…`; CUDA kernels for sm_120 + sm_121 against conda-forge torch 2.12 (exact binned kNN, arXiv 2511.10442) | not declared in the recipe (no licence file upstream) | 1 (build fix: build the extensions one after another) | `open4dgs`, `fdanyone-rerun` (linux-64, linux-aarch64) |
| `gradio-rerun-src` | [rerun-io/gradio-rerun-viewer](https://github.com/rerun-io/gradio-rerun-viewer) archive `c879ad2` (the 0.46.1 tag, source of the PyPI 0.46.1 wheel), sha256 `0e5a1db9…`, plus narrow path sources for the canonical web viewer (`packages/canonical-viewer`: `rust/` manifest, lock and crates, `patches/`, and the `prepare_rerun` and `build_web` modules with their `__init__.py`; gsplat's root `Cargo.toml` with the `gsplat-core` and `gsplat-viewer` crates; depth-video-viewer's `Cargo.toml` and library sources (not its test data): pixi fingerprints every file under a path source, and a `filter` does not narrow that) and the stock `@rerun-io/web-viewer` 0.46.1 npm tarball (sha256 `e269b2f4…`); builds the canonical web viewer for wasm32 (`canonical-viewer-web-build`'s code) and the gradio-rerun frontend around it, installs `gradio_rerun`. pixi rebuilds it when one of those viewer files changes | not declared in the recipe | 1 (dependency swap: `@rerun-io/web-viewer` → the directory `build.sh` fills with the canonical web build; `package.json` + `pnpm-lock.yaml`) | `fdanyone-rerun` (linux-64, linux-aarch64) |
| `gvhmr-src` | [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR) archive `6ec3ca3`, sha256 `bf7008a6…`; the `hmr4d` + `tools` tree at `share/gvhmr-src` (4DAnyone runs GVHMR as a working tree; `packages/fdanyone-rerun` copies it into a run root beside the weights) | not declared in the recipe (`LICENSE` shipped) | 0 | `fdanyone-rerun` |
| `hexels-src` (+ `hexel-kernel`, `image-gs`) | [honeycomb-surfels/hexels](https://github.com/honeycomb-surfels/hexels) git `698d1af`, its submodules and baselines at the revisions upstream records; fused-ssim, simple-knn and the JIT prune scorer are not built: `packages/hexels-mojo`'s `hexels_mojo` replaces them | not declared in the recipe | 6 (Open3D pipelines in eval_tnt; `fused_ssim`, `simple_knn._C`, `load_prune_scores`, Image-GS's `project_gaussians_2d_scale_rot` / `rasterize_gaussians_sum` → `hexels_mojo`; `gsplat_hexels`'s 2D hexel kernels overlaid by `hexels_mojo.raster2d`; hexel-kernel's base 3D forward and cached backward overlaid by `hexels_mojo.raster3d`) (+ upstream's own 2DGS `adaptations.patch`, sha256-checked) | `hexels` |
| `lightglue-onnx-src` | [fabio-sim/LightGlue-ONNX](https://github.com/fabio-sim/LightGlue-ONNX) git `d12b4ba`; installs `lightglue_dynamo` as files, without upstream's exact-pinned application dependencies | Apache-2.0 (`LICENSE`) | 0 | `colsfm` (ONNX export only) |
| `map-anything-src` | [facebookresearch/map-anything](https://github.com/facebookresearch/map-anything) archive `3d10cf7`, sha256 `22ad290b…`; installs `mapanything` | not declared in the recipe | 0 | `monoprior`, `viewnext-src`, `viewnext-rerun` (linux-64, linux-aarch64) |
| `mast3r-src` | [naver/mast3r](https://github.com/naver/mast3r) git `f5209af` (+ DUSt3R, CroCo submodules) | not declared in the recipe | 5 (+ 2 replaced files) | `mast3r-slam` (linux-64) |
| `memfof-src` | [msu-video-group/memfof](https://github.com/msu-video-group/memfof) archive `a51de9f` (the commit Open4DGS's `prep/SETUP.md` pins), sha256 `2bfe9703…`; installs `memfof`, pure PyTorch; the Tartan-T-TSKH weights are a download task | not declared in the recipe (`LICENSE` shipped) | 0 | `open4dgs` |
| `open4dgs-core-src` | [ASU-NEM-Labs/open4dgs-core](https://github.com/ASU-NEM-Labs/open4dgs-core) archive `52750b9`, sha256 `2162b13f…`, plus `src/trigs/capture_timing.py` of open4dgs-trigs at `ed7a84a` (sha256-pinned raw file); ONLY the memory init (`prep/init/prep-roma-trigs-memory.py` and the four modules it imports) in upstream's layout under `share/open4dgs-core-src` | not declared in the recipe (`LICENSE` shipped) | 1 (MEMFOF built with `backbone_weights=None`: no torchvision ResNet-34 download) | `open4dgs` |
| `open4dgs-trigs-src` | [ASU-NEM-Labs/open4dgs-trigs](https://github.com/ASU-NEM-Labs/open4dgs-trigs) archive `ed7a84a`, sha256 `81050ef8…`; installs `trigs` (the TRiGS 4D Gaussian trainer of Open4DGS), pure Python, noarch: gsplat 1.5.3 is the ai-demos CUDA 13 build (1.6.0 on linux-aarch64, which has no 1.5.3 build), PyTorch3D is not built, pycolmap/viser/nerfview are left out (COLMAP-folder reader and interactive viewer only) | AGPL-3.0 (`LICENSE`) | 7 (PyTorch3D's `knn_points` / `sample_farthest_points` → `packages/open4dgs`'s `open4dgs.pytorch3d_ops`; hook: `build_canonical_from_npz` takes the keyframes arrays as a Mapping, so the init cloud is passed in memory; hook: an RGB+ED depth render and a per-camera loss hook for `open4dgs.prior`; fix: host-sync removals inside `train_step` + a `_const_tensor` seam; hook: `_render` split + a camera-group seam; hook: camera-list `_rasterize_inputs`; swap: `fused_ssim` → `packages/hexels-mojo`'s `hexels_mojo.fused_ssim`. The trainer-step speed logic lives in `open4dgs.trigs_trainer`) | `open4dgs`, `fdanyone-rerun` (linux-64, linux-aarch64) |
| `pyceres-src` | [cvg/pyceres](https://github.com/cvg/pyceres) git `2eeeca77` + [pybind/pybind11](https://github.com/pybind/pybind11) git `97bf890d` (v3.1.0, ABI 12); compiles `pyceres.so` against the locked Ceres 2.2 / Eigen 5 / glog 0.7 so `pyceres.Problem` shares pybind11 internals with `colmap-caspar` | BSD-3-Clause (`pyceres/LICENSE`) | 0 | `colsfm` (linux-64, linux-aarch64) |
| `romav2-src` | [Parskatt/RoMaV2](https://github.com/Parskatt/RoMaV2) archive `95c9968` (tag v2.0.1), sha256 `66e1539c…`; installs `romav2`, pure PyTorch (no `fused-local-corr`: upstream's torch local-correlation fallback) | not declared in the recipe (`LICENSE` shipped) | 2 (DINOv3 ViT-L/16 → `dinov3-src`; weights from `ROMAV2_WEIGHTS`, the download task's file) | `open4dgs` |
| `sam-3d-body-src` | [facebookresearch/sam-3d-body](https://github.com/facebookresearch/sam-3d-body) archive `b5c765a`, sha256 `71199eaf…`; installs `sam_3d_body` | SAM License (`LICENSE`) | 3 | `posekit-sam3d-body` |
| `sapiens2-src` | [facebookresearch/sapiens2](https://github.com/facebookresearch/sapiens2) raw files at `0e51c12` (`sapiens/backbones/standalone/sapiens2.py`, `sapiens/pose/configs/_base_/keypoints308.py`), each sha256-pinned; installs `sapiens2_lite` | Sapiens2 License (`LICENSE.md`) | 0 | `posekit`, `mv-api`, `mamma`, `exo-calib`, `selfcap-curate` |
| `taehv-src` | [madebyollin/taehv](https://github.com/madebyollin/taehv) raw files at `e743234` (`taehv.py`, `LICENSE`), each sha256-pinned; installs `taehv` (TAEW2.2 decodes `packages/fdanyone-rerun`'s denoising previews; the weights are a download task) | MIT (`LICENSE`) | 0 | `fdanyone-rerun` |
| `uniception-src` | [UniCeption](https://github.com/castacks/UniCeption) sdist `0.1.7`, sha256 `730413ef…`; installs `uniception` | not declared in the recipe | 1 (dependency swap: the DINOv2 encoder loads its network code from `dinov2-src`, not from GitHub) | `monoprior`, `viewnext-src`, `viewnext-rerun` (linux-64, linux-aarch64) |
| `viewnext-space-src` | [Journey9ni/ViewNeXt](https://huggingface.co/spaces/Journey9ni/ViewNeXt) commit `dda30d4` + 101 sha256 LFS entries; installs `$PREFIX/share/viewnext-space` | MIT / MiniMax notices | 0 | `viewnext-src`, `viewnext-rerun` (linux-64, linux-aarch64) |
| `viewnext-src` | [phai-lab/ViewNext](https://github.com/phai-lab/ViewNext) archive `0305932`, sha256 `d94e7b88…`; installs `diffsynth`, `inference` | Apache-2.0 | 1 (`0001-lazy-torchaudio.patch`) | `viewnext-src`, `viewnext-rerun` (linux-64, linux-aarch64) |
| `vipe-src` | [nv-tlabs/vipe](https://github.com/nv-tlabs/vipe) archive `ead2e00` (first commit with MetricTrail; v1.2.0 predates it), sha256 `c312cbf6…`; installs `vipe`, pure Python: `vipe.ext` imports `packages/vipe-mojo`'s `vipe_mojo` and `vipe_ext` is not built. MetricTrail's DPVO is `packages/dpvo` (`dpvo.metric`, from the consuming feature, kernels included): `build.sh` deletes ViPE's vendored DPVO, its kernels and the stereo runner, and installs re-export shims (`dpvo_shim/`) at `vipe/metrictrail/dpvo` | Apache-2.0 (`LICENSE`) | 7 (ViPE's lietorch → `lietorch_mojo`; DINOv3 → `dinov3-src`; MoGe-2 → `monopriors`; hooks: a `DEPTH_PROVIDERS` registry and `fuse_point_cloud(on_points=...)`, which `packages/metrictrail` fills with its MoGe-2 normal/TensorRT provider and fused normals; the DINO patchifier takes `packages/dpvo`'s patchify keywords; SharedK calibration's depth on keep; `vipe_ext` → `vipe_mojo`, no extension build) + 7 replaced files (the DPVO shims) | `metrictrail` |

Bump a recipe:

1. Change the pin (`rev`, or `url` + `sha256`) and the `version` in `recipe.yaml` and the `[package]` manifest.
2. `rattler-build debug setup --recipe recipes/<name>/recipe.yaml` checks out the source with the current
   patches applied; fix each patch that no longer applies in that tree, then
   `rattler-build debug create-patch` writes it back to `patches/`. For a `git:` source create-patch
   (rattler-build 0.77) says "not implemented yet"; run `git diff` in that source's checkout in the
   work directory instead.
3. Install every consuming environment (`pixi install -e <env>`) and run its gate.

## colmap-src

`recipes/colmap-src` holds only COLMAP's patches (`patches/`, `PROVENANCE.md`, `tools/`). The build script is
pablovela5620/ai-demos `recipes/colmap-caspar`: it takes these patches from this repository at a pinned commit, and
`colsfm` installs that prebuilt package, so no worktree compiles COLMAP's CUDA kernels. A PR that changes a patch
pushes it first, points the ai-demos recipe at that PR commit (`monorepo_rev` and each patch's sha256) with a new
build number, and moves `[feature.colsfm]`'s `colmap-caspar` pin once that build is on the channel; the colsfm gate
then runs in the same PR. Do not rebase that commit away once it is pinned (or point `monorepo_rev` at a main commit
with the same patch bytes after the merge): a commit in no branch can stop serving its raw URLs. To try a patch
before publishing, build the ai-demos recipe locally (`rattler-build build --recipe recipes/colmap-caspar` with
the ci-build flags) with `monorepo_rev` at the pushed commit. The package's run_exports pin its host libraries (onnxruntime-cpp, abseil, protobuf,
OpenImageIO, ceres, ...): a lock that moves one of them for colsfm needs a new colmap-caspar build first.

## Patch or package

A recipe patch holds only what must live inside upstream's tree:

- a dependency swap: an import redirect to one of our packages (vipe-src 0001-0003, 0005, 0007);
- a build or packaging fix: flags, Python version, paths, skipped kernels;
- a minimal hook (a registry entry, a callback, an injection point) where upstream has no seam: the hook only,
  never the logic behind it (vipe-src 0004).

Everything else goes in our package, `packages/<name>`: new behaviour (backends, caches, extra outputs, logging,
evaluation, catalog) and any real logic, which there gets tests and typechecks.

Two tests: "could this patch go upstream as is, or be dropped when upstream changes?" means a patch; "does it add
logic?" means our package. A patch over about 100 lines is a sign that logic leaks into it.

The one exception is `colmap-src`: its Caspar adapters (`OPENCV_FISHEYE`, fixed-calibration `FULL_OPENCV`) are C++ inside COLMAP's Caspar bundle adjuster, which no Python
package can hold, and the generated kernels must travel with it because conda-forge has no symforce. They pass the first
test (the same adapter is the kind of change upstream PRs colmap#4611 / #4657 make for other camera models) and each pair is
dropped when upstream CASPAR handles its model. The exception also covers the `sensor_from_rig` refinement
(`caspar-rig-refine.patch`, about 1,100 lines, plus its generated kernels): feature logic in the same adapter (rig
bookkeeping, 40 rig factors in `caspar_generate.py`), kept as a patch for the same reason, and dropped when upstream CASPAR
refines `sensor_from_rig`. Their source branch, generator and cut script
(`tools/cut_patches.sh`) are in `colmap-src/patches/PROVENANCE.md`.

## Rules and traps

- Name every recipe `<upstream>-src`. Python import names stay upstream's.
- Pin the source by `url` + `sha256` (an archive or raw file) or by `git` + `rev`, never a branch or tag.
- Ship the upstream licence file (`about.license_file`).
- The build script starts with `rm -rf` on its target: pixi-build reuses the host prefix between rebuilds, and a
  plain `cp -r` nests a second copy inside the stale one.
- A run dependency on a sibling recipe only solves when the environment lists that sibling too: list the
  sibling in every feature that lists the recipe.
- `pixi lock --check` does not see edits to a patch or to `recipe.yaml` (it records the rendered metadata, not
  the file contents). The consuming package's goldens and byte proofs are the check.
- The build string hash does not follow patch or build-script edits either, and every worktree shares one rattler
  package cache: bump `build.number` with such an edit, or another checkout can install the older build.

## Follow-up

- `packages/dpretrieval` is DPVO's DPRetrieval copied into the repo; it could become a pinned git source here.
- `asmk-src`, `brush-src`, `hexels-src` and `mast3r-src` do not declare their upstream licence yet.
