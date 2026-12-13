# Local pyceres for colmap-caspar

The locked pyceres 2.6 uses pybind11 ABI 11. The prebuilt pycolmap needs ABI 12.
Run from the repository root on Linux. The local build uses the recipe's source
revisions and build script directly against the installed Pixi libraries.
Only this environment sees the overlay. Remove the .pth file to disable it.

```bash
CONDA_OVERRIDE_CUDA=13.0 pixi install --locked -e colsfm-dev
export PREFIX="$PWD/.pixi/envs/colsfm-dev"
export SRC_DIR="$(mktemp -d)" SP_DIR="$PREFIX/lib/t3" CXX="$PREFIX/bin/g++"
git clone https://github.com/cvg/pyceres "$SRC_DIR/pyceres"
git -C "$SRC_DIR/pyceres" checkout 2eeeca7715d04086a611360227be850df7c460ae
git clone --depth 1 -b v3.1.0 https://github.com/pybind/pybind11 "$SRC_DIR/pybind11"
bash recipes/pyceres-src/build.sh
echo "import sys; sys.path.insert(0, '$SP_DIR')" > "$PREFIX/lib/python3.12/site-packages/t3.pth"
```
