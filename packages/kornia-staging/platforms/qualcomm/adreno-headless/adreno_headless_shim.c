/*
 * Headless GBM LD_PRELOAD shim for Qualcomm's proprietary Adreno Vulkan driver (KGSL, no DRM render node).
 * Measured on the Booster K1 (QCS8550, Adreno 740); see README.md for when a board needs it.
 *
 * Why:
 *   `libvulkan_adreno.so` calls `gbm_perform(GBM_PERFORM_GET_DRM_DEVICE_NAME, buf, 64)`, receives
 *   "/dev/dri/renderD128", opens it, and calls `gbm_create_device(fd)` during `PhysicalDevice::Init`.
 *   A headless image without `/dev/dri` makes `vkCreateInstance` return `VK_ERROR_OUT_OF_HOST_MEMORY (-1)`,
 *   although `/dev/kgsl-3d0` (the KGSL compute/3D kernel interface) is accessible.
 *
 * What:
 *   Answer `gbm_perform(0x36, ...)` with "/dev/null" and return a harmless dummy handle from
 *   `gbm_create_device` when the real call fails, so compute-only Vulkan initializes in user space with
 *   no system file changes. 0x36 comes from Qualcomm's `gbm_priv.h` and may differ between BSPs.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stddef.h>
#include <string.h>

#define GBM_PERFORM_GET_DRM_DEVICE_NAME 0x36

static int (*real_gbm_perform)(int op, ...) = NULL;
static void *(*real_gbm_create_device)(int fd) = NULL;
static void (*real_gbm_device_destroy)(void *dev) = NULL;

static unsigned int g_dummy_gbm_dev[64] = {0x12345678u};

int gbm_perform(int op, ...) {
    if (op == GBM_PERFORM_GET_DRM_DEVICE_NAME) {
        va_list ap;
        va_start(ap, op);
        char *buf = va_arg(ap, char *);
        size_t len = va_arg(ap, size_t);
        va_end(ap);
        if (buf != NULL && len > 10) {
            strncpy(buf, "/dev/null", len - 1);
            buf[len - 1] = '\0';
            return 0;
        }
    }
    if (real_gbm_perform == NULL) {
        real_gbm_perform = dlsym(RTLD_NEXT, "gbm_perform");
    }
    if (real_gbm_perform != NULL) {
        va_list ap;
        va_start(ap, op);
        void *a1 = va_arg(ap, void *);
        void *a2 = va_arg(ap, void *);
        void *a3 = va_arg(ap, void *);
        void *a4 = va_arg(ap, void *);
        va_end(ap);
        return real_gbm_perform(op, a1, a2, a3, a4);
    }
    return -1;
}

void *gbm_create_device(int fd) {
    if (real_gbm_create_device == NULL) {
        real_gbm_create_device = dlsym(RTLD_NEXT, "gbm_create_device");
    }
    void *dev = real_gbm_create_device != NULL ? real_gbm_create_device(fd) : NULL;
    return dev != NULL ? dev : (void *)g_dummy_gbm_dev;
}

void gbm_device_destroy(void *dev) {
    if (dev == (void *)g_dummy_gbm_dev) {
        return;
    }
    if (real_gbm_device_destroy == NULL) {
        real_gbm_device_destroy = dlsym(RTLD_NEXT, "gbm_device_destroy");
    }
    if (real_gbm_device_destroy != NULL) {
        real_gbm_device_destroy(dev);
    }
}
