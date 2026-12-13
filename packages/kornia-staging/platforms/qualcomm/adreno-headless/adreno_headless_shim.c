/*
 * Headless GBM LD_PRELOAD shim for proprietary Adreno Vulkan over KGSL without /dev/dri.
 * libvulkan_adreno.so queries GBM_PERFORM_GET_DRM_DEVICE_NAME (0x36 from Qualcomm gbm_priv.h)
 * and calls gbm_create_device during PhysicalDevice::Init, failing vkCreateInstance without /dev/dri.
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
    if (!real_gbm_perform) real_gbm_perform = dlsym(RTLD_NEXT, "gbm_perform");
    if (!real_gbm_perform) return -1;
    va_list ap;
    va_start(ap, op);
    void *a1 = va_arg(ap, void *), *a2 = va_arg(ap, void *), *a3 = va_arg(ap, void *), *a4 = va_arg(ap, void *);
    va_end(ap);
    return real_gbm_perform(op, a1, a2, a3, a4);
}

void *gbm_create_device(int fd) {
    if (!real_gbm_create_device) real_gbm_create_device = dlsym(RTLD_NEXT, "gbm_create_device");
    void *dev = real_gbm_create_device ? real_gbm_create_device(fd) : NULL;
    return dev ? dev : (void *)g_dummy_gbm_dev;
}

void gbm_device_destroy(void *dev) {
    if (dev == (void *)g_dummy_gbm_dev) return;
    if (!real_gbm_device_destroy) real_gbm_device_destroy = dlsym(RTLD_NEXT, "gbm_device_destroy");
    if (real_gbm_device_destroy) real_gbm_device_destroy(dev);
}
