# Adreno headless Vulkan

Qualcomm's proprietary Linux Vulkan driver (`libvulkan_adreno.so`) asks GBM for a DRM render node while it
starts. Headless images that expose only KGSL (`/dev/kgsl-3d0`, no `/dev/dri`) then fail `vkCreateInstance`
with `-1`. This folder makes such a board run compute Vulkan (CubeCL, wgpu, slam-rs) with no system changes.

Measured on the Booster K1 (QCS8550, Adreno 740, driver Vulkan 1.1.128). Other boards with the same stack
(QCS6490, QRB5165) should fit, but nobody has run it there; the GBM opcode `0x36` comes from Qualcomm's
`gbm_priv.h` and can change between BSPs. A board with a render node does not need any of this:
`adreno-env.sh` then runs the command unchanged.

| File | Role |
| --- | --- |
| `adreno_headless_shim.c` | `LD_PRELOAD` shim: answers the driver's GBM device query and device creation |
| `vk_api_version.c` | `vk-api-version`: prints the device's Vulkan API version through the loader |
| `adreno-env.sh` | Finds the driver, writes the ICD manifest with the device's version, runs a command with `LD_PRELOAD`, `VK_ICD_FILENAMES` and `NODEVICE_SELECT=1` |
| `build.sh` | Builds the shim and the probe (aarch64 by default) into one directory with `adreno-env.sh` |
| `test.sh` | Host check on Mesa's lavapipe with the shim forced on |

```bash
pixi run -e robocap-cross qualcomm-adreno-shim-build   # packages/kornia-staging/target/qualcomm/aarch64/
pixi run -e robocap-cross qualcomm-adreno-shim-test    # host check (lavapipe)
# On the board, from the copied directory:
./adreno-env.sh my-vulkan-app --backend gpu
```

Child processes that do not use Vulkan, such as the `qtic2venc` encoder
(`kornia_staging_io::video::EncoderConfig::qtic2venc`), must run without these variables.

CubeCL also needs two of kornia-staging's patches on this driver: `vk11-bda-khr` (buffer device addresses on
Vulkan 1.1) and `separate-builtins` (SPIR-V that the Adreno shader compiler accepts).
