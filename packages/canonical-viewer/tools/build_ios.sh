#!/bin/zsh
# Build the canonical viewer as an iOS static library (crates/ios, librerun_ios.a) on a Mac with Xcode.
# Usage: tools/build_ios.sh device|sim     (aarch64-apple-ios | aarch64-apple-ios-sim)
# Needs the prepared checkout (canonical-viewer-prepare) and a cargo with the iOS standard libraries for the target.
# Prints the library path on its last line.
set -eu
case "${1:?device or sim}" in
  device) TARGET=aarch64-apple-ios ;;
  sim) TARGET=aarch64-apple-ios-sim ;;
  *) echo "usage: $0 device|sim" >&2; exit 2 ;;
esac
PACKAGE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export IPHONEOS_DEPLOYMENT_TARGET=${IPHONEOS_DEPLOYMENT_TARGET:-17.0}
# The C parts (rav1d's assembly, objc shims) compile with the SDK's clang, not the host's.
export CC_aarch64_apple_ios="$(xcrun --sdk iphoneos -f clang)" CXX_aarch64_apple_ios="$(xcrun --sdk iphoneos -f clang++)"
export CC_aarch64_apple_ios_sim="$(xcrun --sdk iphonesimulator -f clang)" CXX_aarch64_apple_ios_sim="$(xcrun --sdk iphonesimulator -f clang++)"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PACKAGE_DIR/target}
cargo ${CARGO_TOOLCHAIN:+"+$CARGO_TOOLCHAIN"} build --release --locked --target "$TARGET" -p rerun-ios \
  --manifest-path "$PACKAGE_DIR/rust/Cargo.toml"
echo "$CARGO_TARGET_DIR/$TARGET/release/librerun_ios.a"
