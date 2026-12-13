#!/bin/zsh
# Cross-compile slam-rs-ios for iOS on the Mac mini (rustup under /Volumes/cvbuild).
# Usage: build-rust.sh [features]   (TARGET=aarch64-apple-ios-sim for the simulator)
set -eu
export RUSTUP_HOME=/Volumes/cvbuild/rustup CARGO_HOME=/Volumes/cvbuild/cargo
export PATH=/Volumes/cvbuild/cargo/bin:$PATH
export IPHONEOS_DEPLOYMENT_TARGET=17.0
TARGET=${TARGET:-aarch64-apple-ios}
export CC_aarch64_apple_ios="$(xcrun --sdk iphoneos -f clang)"
export CXX_aarch64_apple_ios="$(xcrun --sdk iphoneos -f clang++)"
export CC_aarch64_apple_ios_sim="$(xcrun --sdk iphonesimulator -f clang)"
export CXX_aarch64_apple_ios_sim="$(xcrun --sdk iphonesimulator -f clang++)"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$(cd "$(dirname "$0")/../../../.." && pwd)/target}
cd "$(dirname "$0")/../.."
FEAT=${1:-}
ARGS=()
[ -n "$FEAT" ] && ARGS=(--features "$FEAT")
cargo +1.98.1 build --release --target "$TARGET" -p slam-rs-ios "${ARGS[@]}"
ls -lh $CARGO_TARGET_DIR/$TARGET/release/libslam_rs_ios.a
