set -eu
cd "$SRC_DIR/pyceres"
mkdir -p "$SP_DIR"
rm -f "$SP_DIR/pyceres.so" "$SP_DIR"/pyceres*.so
"$CXX" -std=c++17 -shared -fPIC -O1 -fvisibility=hidden \
  -I. -I"$SRC_DIR/pybind11/include" -I"$PREFIX/include/python3.12" \
  -I"$PREFIX/include/eigen3" -I"$PREFIX/include" \
  -DGLOG_USE_GLOG_EXPORT -DGLOG_VERSION_MAJOR=0 -DGLOG_VERSION_MINOR=7 -DVERSION_INFO='"2.7.0"' \
  _pyceres/bindings.cc -L"$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib" -lceres -lglog -o "$SP_DIR/pyceres.so"
