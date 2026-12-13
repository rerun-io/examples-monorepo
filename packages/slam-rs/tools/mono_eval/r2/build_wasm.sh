#!/usr/bin/env bash
# build_wasm.sh: wasm32 +simd128 build of slam-rs-web into /tmp/simplerecon-ios-web/mono-r2/pkg (flags as tracker-slamrs/build.sh)
set -euo pipefail
M=/tmp/simplerecon-ios-web/mono-r2/monorepo; SLAM=$M/packages/slam-rs; PKG=/tmp/simplerecon-ios-web/mono-r2/pkg
export CARGO_TARGET_DIR=/tmp/simplerecon-ios-web/mono-r2/target-wasm
run() { pixi run --manifest-path /tmp/simplerecon-ios-web/E5-slam-rs/pixi.toml "$@"; }
RF="-C target-feature=+simd128 --remap-path-prefix=$HOME=/home --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$M=/monorepo"
(cd $SLAM && RUSTFLAGS="$RF" run cargo build --release -p slam-rs-web --lib --target wasm32-unknown-unknown -j 4)
OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
run wasm-bindgen --target web --out-dir $OUT $CARGO_TARGET_DIR/wasm32-unknown-unknown/release/slam_rs_web.wasm
run wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals --enable-reference-types --enable-multivalue $OUT/slam_rs_web_bg.wasm -o $OUT/opt.wasm
rm -rf $PKG; mkdir -p $PKG/config
cp $OUT/slam_rs_web.js $OUT/slam_rs_web.d.ts $PKG/; cp $OUT/opt.wasm $PKG/slam_rs_web_bg.wasm; gzip -9 -k -f -n $PKG/slam_rs_web_bg.wasm
cp $SLAM/configs/msdmg_config.json $SLAM/configs/profiles/{fast,mono-phone,mono-phone-web}.json $PKG/config/
cp /tmp/simplerecon-ios-web/mono-final/pkg/config/phone_calib_example_480x640.json $PKG/config/
git -C $M rev-parse HEAD > $PKG/SLAM_RS_COMMIT
(cd $PKG && sha256sum slam_rs_web_bg.wasm slam_rs_web_bg.wasm.gz slam_rs_web.js slam_rs_web.d.ts config/* SLAM_RS_COMMIT > SHA256SUMS)
ls -l $PKG
