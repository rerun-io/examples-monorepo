#!/usr/bin/env bash
# Run a Vulkan process on a headless Qualcomm Linux board: Adreno driver over KGSL, no /dev/dri render node.
#
#   adreno-env.sh COMMAND [ARGS...]   run COMMAND with the shim, the generated ICD manifest and NODEVICE_SELECT=1
#   adreno-env.sh                     print those variables as export lines
#
# ADRENO_VULKAN_LIB  the driver (default: the first of /usr/lib{,64}/libvulkan_adreno.so{,.1})
# ADRENO_FORCE_SHIM  1: use the shim even when a render node exists (tests)
# ADRENO_ICD_DIR     where the manifest goes (default: $XDG_RUNTIME_DIR, else /tmp)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
shim="${here}/libadreno_headless_shim.so"
probe="${here}/vk-api-version"

if [[ "${ADRENO_FORCE_SHIM:-0}" != 1 ]] && compgen -G '/dev/dri/renderD*' >/dev/null; then
  # With a render node the driver's own GBM path works; the shim would only hide it.
  echo "adreno-env: /dev/dri has a render node, running without the shim" >&2
  if [[ $# -gt 0 ]]; then exec "$@"; fi
  exit 0
fi

lib="${ADRENO_VULKAN_LIB:-}"
if [[ -z "${lib}" ]]; then
  for candidate in /usr/lib/libvulkan_adreno.so /usr/lib/libvulkan_adreno.so.1 \
    /usr/lib64/libvulkan_adreno.so /usr/lib64/libvulkan_adreno.so.1; do
    if [[ -e "${candidate}" ]]; then lib="${candidate}"; break; fi
  done
fi
if [[ -z "${lib}" || ! -e "${lib}" ]]; then
  echo "adreno-env: no Adreno Vulkan driver found; set ADRENO_VULKAN_LIB" >&2
  exit 1
fi

icd="${ADRENO_ICD_DIR:-${XDG_RUNTIME_DIR:-/tmp}}/adreno_icd_$(id -u).json"
write_icd() {
  printf '{\n    "file_format_version": "1.0.0",\n    "ICD": {\n        "library_path": "%s",\n        "api_version": "%s"\n    }\n}\n' \
    "${lib}" "$1" >"${icd}.tmp.$$"
  mv "${icd}.tmp.$$" "${icd}"
}
# The loader reaches the driver only through a manifest, so the version query runs on a provisional one.
write_icd 1.0.0
# NODEVICE_SELECT=1 turns off Mesa's device-select layer, which would open /dev/dri itself.
vars=("LD_PRELOAD=${shim}${LD_PRELOAD:+:${LD_PRELOAD}}" "VK_ICD_FILENAMES=${icd}" "NODEVICE_SELECT=1")
if ! version="$(env "${vars[@]}" "${probe}")"; then
  echo "adreno-env: Vulkan does not start on ${lib} even with the shim" >&2
  exit 1
fi
write_icd "${version}"

if [[ $# -eq 0 ]]; then
  printf 'export %q\n' "${vars[@]}"
else
  exec env "${vars[@]}" "$@"
fi
