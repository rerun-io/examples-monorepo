/* Print the highest physical-device Vulkan API version ("1.1.128") without Vulkan headers. */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

typedef struct { int32_t s_type; const void *next; const char *app_name; uint32_t app_ver; const char *eng_name; uint32_t eng_ver, api_ver; } AppInfo;
typedef struct { int32_t s_type; const void *next; uint32_t flags; const AppInfo *app; uint32_t n_layers; const char *const *layers; uint32_t n_ext; const char *const *ext; } InstanceInfo;
typedef void (*Fn)(void);
typedef Fn (*GipaFn)(void *, const char *);
typedef int32_t (*CreateFn)(const InstanceInfo *, const void *, void **);
typedef int32_t (*EnumFn)(void *, uint32_t *, void **);
typedef void (*PropsFn)(void *, void *);
typedef void (*DestroyFn)(void *, const void *);

static int fail(const char *msg) { fprintf(stderr, "vk-api-version: %s\n", msg); return 1; }

int main(void) {
    void *loader = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!loader) return fail(dlerror());
    GipaFn gipa = (GipaFn)dlsym(loader, "vkGetInstanceProcAddr");
    CreateFn create = gipa ? (CreateFn)gipa(NULL, "vkCreateInstance") : NULL;
    if (!create) return fail("no vkCreateInstance in the loader");
    /* VK_STRUCTURE_TYPE_APPLICATION_INFO=0, INSTANCE_CREATE_INFO=1, VK_API_VERSION_1_0. */
    AppInfo app = {0, NULL, "vk-api-version", 1, NULL, 0, 1u << 22};
    InstanceInfo info = {1, NULL, 0, &app, 0, NULL, 0, NULL};
    void *inst = NULL;
    int32_t rc = create(&info, NULL, &inst);
    if (rc != 0) { fprintf(stderr, "vk-api-version: vkCreateInstance returned %d\n", rc); return 1; }
    EnumFn enumerate = (EnumFn)gipa(inst, "vkEnumeratePhysicalDevices");
    PropsFn props_fn = (PropsFn)gipa(inst, "vkGetPhysicalDeviceProperties");
    DestroyFn destroy = (DestroyFn)gipa(inst, "vkDestroyInstance");
    void *devs[16];
    uint32_t count = 16, best = 0;
    if (enumerate && props_fn && enumerate(inst, &count, devs) >= 0) {
        for (uint32_t i = 0; i < count; i++) {
            /* VkPhysicalDeviceProperties is under 1 KiB; apiVersion is its first u32 member. */
            _Alignas(16) uint8_t props[4096] = {0};
            props_fn(devs[i], props);
            uint32_t v = *(uint32_t *)props;
            if (v > best) best = v;
        }
    }
    if (destroy) destroy(inst, NULL);
    if (!best) return fail("no physical device");
    printf("%u.%u.%u\n", (best >> 22) & 0x7fu, (best >> 12) & 0x3ffu, best & 0xfffu);
    return 0;
}
