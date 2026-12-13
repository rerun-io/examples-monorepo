/*
 * Print the highest Vulkan API version ("1.1.128") of the physical devices the loader finds, for the ICD manifest
 * that adreno-env.sh writes. Declares only the few Vulkan types it uses, so it builds without Vulkan headers.
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    int32_t s_type;
    const void *next;
    const char *app_name;
    uint32_t app_version;
    const char *engine_name;
    uint32_t engine_version;
    uint32_t api_version;
} AppInfo;

typedef struct {
    int32_t s_type;
    const void *next;
    uint32_t flags;
    const AppInfo *app;
    uint32_t layer_count;
    const char *const *layers;
    uint32_t extension_count;
    const char *const *extensions;
} InstanceInfo;

typedef void (*Fn)(void);
typedef Fn (*GetInstanceProcAddr)(void *instance, const char *name);
typedef int32_t (*CreateInstance)(const InstanceInfo *info, const void *alloc, void **instance);
typedef int32_t (*EnumerateDevices)(void *instance, uint32_t *count, void **devices);
typedef void (*GetProperties)(void *device, void *properties);
typedef void (*DestroyInstance)(void *instance, const void *alloc);

int main(void) {
    void *loader = dlopen("libvulkan.so.1", RTLD_NOW);
    if (loader == NULL) {
        fprintf(stderr, "vk-api-version: %s\n", dlerror());
        return 1;
    }
    GetInstanceProcAddr gipa = (GetInstanceProcAddr)dlsym(loader, "vkGetInstanceProcAddr");
    CreateInstance create = gipa ? (CreateInstance)gipa(NULL, "vkCreateInstance") : NULL;
    if (create == NULL) {
        fprintf(stderr, "vk-api-version: no vkCreateInstance in the loader\n");
        return 1;
    }
    /* VK_STRUCTURE_TYPE_APPLICATION_INFO = 0, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1, VK_API_VERSION_1_0. */
    AppInfo app = {0, NULL, "vk-api-version", 1, NULL, 0, 1u << 22};
    InstanceInfo info = {1, NULL, 0, &app, 0, NULL, 0, NULL};
    void *instance = NULL;
    int32_t result = create(&info, NULL, &instance);
    if (result != 0) {
        fprintf(stderr, "vk-api-version: vkCreateInstance returned %d\n", result);
        return 1;
    }
    EnumerateDevices enumerate = (EnumerateDevices)gipa(instance, "vkEnumeratePhysicalDevices");
    GetProperties properties = (GetProperties)gipa(instance, "vkGetPhysicalDeviceProperties");
    DestroyInstance destroy = (DestroyInstance)gipa(instance, "vkDestroyInstance");
    void *devices[16];
    uint32_t count = 16;
    uint32_t best = 0;
    if (enumerate != NULL && properties != NULL && enumerate(instance, &count, devices) >= 0) {
        for (uint32_t i = 0; i < count; i++) {
            /* VkPhysicalDeviceProperties is under 1 KiB; apiVersion is its first member. */
            _Alignas(16) uint8_t props[4096] = {0};
            properties(devices[i], props);
            uint32_t version = *(uint32_t *)props;
            best = version > best ? version : best;
        }
    }
    if (destroy != NULL) {
        destroy(instance, NULL);
    }
    if (best == 0) {
        fprintf(stderr, "vk-api-version: no physical device\n");
        return 1;
    }
    printf("%u.%u.%u\n", (best >> 22) & 0x7fu, (best >> 12) & 0x3ffu, best & 0xfffu);
    return 0;
}
