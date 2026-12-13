#!/usr/bin/env bash
# Build the shim and the version probe, and stage them with adreno-env.sh in one directory to copy to the board.
#   build.sh [--host] [OUT_DIR]   default: aarch64 (aarch64-conda-linux-gnu-gcc), OUT_DIR ../../../target/qualcomm/<arch>
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
arch=aarch64
cc=aarch64-conda-linux-gnu-gcc
objdump=aarch64-conda-linux-gnu-objdump
if [[ "${1:-}" == --host ]]; then
  shift
  arch="$(uname -m)"
  cc="$(command -v "${arch}-conda-linux-gnu-gcc" || command -v cc)"
  objdump="$(command -v "${arch}-conda-linux-gnu-objdump" || command -v objdump)"
fi
out="${1:-$(realpath -m "${here}/../../../target/qualcomm/${arch}")}"
mkdir -p "${out}"
"${cc}" -shared -fPIC -O2 "${here}/adreno_headless_shim.c" -ldl -o "${out}/libadreno_headless_shim.so"
"${cc}" -O2 "${here}/vk_api_version.c" -ldl -o "${out}/vk-api-version"
cp "${here}/adreno-env.sh" "${out}/"

# Board images ship glibc 2.35 (K1); the sysroot is 2.34, so a newer symbol means a wrong toolchain.
floor="$("${objdump}" -T "${out}/libadreno_headless_shim.so" "${out}/vk-api-version" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)"
if [[ "${arch}" == aarch64 && "$(printf '%s\nGLIBC_2.34\n' "${floor}" | sort -V | tail -1)" != GLIBC_2.34 ]]; then
  echo "FAIL: glibc floor ${floor} exceeds GLIBC_2.34" >&2
  exit 1
fi
echo "Built ${out} (${arch}, glibc floor ${floor})"
