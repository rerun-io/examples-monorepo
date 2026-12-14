#!/usr/bin/env bash
# Run a Vulkan process on headless Qualcomm Linux (Adreno over KGSL, no /dev/dri render node).
# Env: ADRENO_VULKAN_LIB, ADRENO_FORCE_SHIM=1, ADRENO_ICD_DIR.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
shim="${here}/libadreno_headless_shim.so"
probe="${here}/vk-api-version"

if [[ "${ADRENO_FORCE_SHIM:-0}" != 1 ]] && compgen -G '/dev/dri/renderD*' >/dev/null; then
  # With a render node the driver's own GBM path works; the shim would only hide it.
  echo "adreno-env: /dev/dri has a render node, running without the shim" >&2
  [[ $# -gt 0 ]] && exec "$@" || exit 0
fi

lib="${ADRENO_VULKAN_LIB:-}"
if [[ -z "${lib}" ]]; then
  for c in /usr/lib{,64}/libvulkan_adreno.so{,.1}; do
    [[ -e "${c}" ]] && { lib="${c}"; break; }
  done
fi
[[ -n "${lib}" && -e "${lib}" ]] || { echo "adreno-env: no Adreno Vulkan driver found; set ADRENO_VULKAN_LIB" >&2; exit 1; }

icd="${ADRENO_ICD_DIR:-${XDG_RUNTIME_DIR:-/tmp}}/adreno_icd_$(id -u).json"
write_icd() {
  printf '{"file_format_version":"1.0.0","ICD":{"library_path":"%s","api_version":"%s"}}\n' "${lib}" "$1" >"${icd}.tmp.$$"
  mv "${icd}.tmp.$$" "${icd}"
}
# The loader reaches the driver only through a manifest, so query version with a provisional one.
write_icd 1.0.0
# NODEVICE_SELECT=1 disables Mesa's device-select layer, which would open /dev/dri itself.
vars=("LD_PRELOAD=${shim}${LD_PRELOAD:+:${LD_PRELOAD}}" "VK_ICD_FILENAMES=${icd}" "NODEVICE_SELECT=1")
version="$(env "${vars[@]}" "${probe}")" || { echo "adreno-env: Vulkan does not start on ${lib} even with the shim" >&2; exit 1; }
write_icd "${version}"

if [[ $# -eq 0 ]]; then printf 'export %q\n' "${vars[@]}"; else exec env "${vars[@]}" "$@"; fi
