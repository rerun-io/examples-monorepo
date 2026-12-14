#!/usr/bin/env bash
# Host check of the shim, probe and launcher on Mesa's lavapipe (a CPU Vulkan driver): the manifest must carry the
# version the driver reports, and the command must run with the three variables.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lvp="$(ls /usr/lib/*/libvulkan_lvp.so /usr/lib64/libvulkan_lvp.so 2>/dev/null | head -1 || true)"
if [[ -z "${lvp}" ]]; then
  echo "SKIP: no lavapipe (libvulkan_lvp.so) on this host"
  exit 0
fi
out="$(mktemp -d)"
trap 'rm -rf "${out}"' EXIT
bash "${here}/build.sh" --host "${out}/bin"
export ADRENO_FORCE_SHIM=1 ADRENO_VULKAN_LIB="${lvp}" ADRENO_ICD_DIR="${out}"
seen="$("${out}/bin/adreno-env.sh" sh -c 'echo "${NODEVICE_SELECT} ${LD_PRELOAD}"; cat "${VK_ICD_FILENAMES}"')"
icd="${out}/adreno_icd_$(id -u).json"
version="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["ICD"]["api_version"])' "${icd}")"
direct="$(VK_ICD_FILENAMES="${icd}" "${out}/bin/vk-api-version")"
[[ "${seen}" == "1 ${out}/bin/libadreno_headless_shim.so"* ]] || { echo "FAIL: variables: ${seen}"; exit 1; }
[[ "${version}" == "${direct}" && "${version}" != 1.0.0 ]] || { echo "FAIL: manifest ${version}, driver ${direct}"; exit 1; }
"${out}/bin/adreno-env.sh" | grep -q '^export VK_ICD_FILENAMES=' || { echo "FAIL: no export lines"; exit 1; }
echo "PASS: lavapipe ${version} through the shim and the generated manifest"
