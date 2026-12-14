set -eu
mkdir -p "$SP_DIR"
rm -f "$SP_DIR/_colsfm_bulk.so" "$SP_DIR"/_colsfm_bulk*.so
PYTHON_INCLUDE="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
"$CXX" -std=c++17 -O3 -DNDEBUG -fvisibility=hidden -fPIC -shared \
  -DGLOG_USE_GLOG_EXPORT -DGLOG_VERSION_MAJOR=0 -DGLOG_VERSION_MINOR=7 \
  -I"$PYTHON_INCLUDE" -I"$PREFIX/include/eigen3" -I"$PREFIX/include" \
  "$SRC_DIR/bulk.cpp" -L"$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib" -lcolmap_util -lglog \
  -o "$SP_DIR/_colsfm_bulk.so"
