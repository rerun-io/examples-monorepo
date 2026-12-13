#!/bin/zsh
# Cross-compile slam-rs-ios for iOS device or simulator. Usage: build-rust.sh [features] [target]
set -eu
FEAT=${1:-}
TARGET=${2:-aarch64-apple-ios}
SDK=$([[ "$TARGET" == *-sim ]] && echo iphonesimulator || echo iphoneos)
export IPHONEOS_DEPLOYMENT_TARGET=${IPHONEOS_DEPLOYMENT_TARGET:-17.0}
ENV_KEY=${TARGET//-/_}
export "CC_${ENV_KEY}=$(xcrun --sdk "$SDK" -f clang)"
export "CXX_${ENV_KEY}=$(xcrun --sdk "$SDK" -f clang++)"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$(cd "$(dirname "$0")/../../../.." && pwd)/target}
cd "$(dirname "$0")/../.."
ARGS=(build --release --target "$TARGET" -p slam-rs-ios)
[ -n "$FEAT" ] && ARGS+=(--features "$FEAT")
cargo ${RUSTUP_TOOLCHAIN:++$RUSTUP_TOOLCHAIN} "${ARGS[@]}"
ls -lh "$CARGO_TARGET_DIR/$TARGET/release/libslam_rs_ios.a"
