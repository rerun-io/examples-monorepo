// SlamViewer: slam-rs and the native Rerun viewer (librerun_ios.a, the rerun-ios-native fork) in one app. A SwiftUI
// bar above the viewer starts a replay or a live run on this device's sensors; each run is its own recording in the
// in-app gRPC server the viewer shows.
#import <UIKit/UIKit.h>
#include <crt_externs.h>
#include <mach/mach.h>
#include <os/proc.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#import "SlamViewer-Swift.h"

extern void rerun_ios_main(void);
extern uint16_t slam_ios_start_viewer(void);
extern void slam_ios_log_start(void);

// winit's UIScene backport needs the scene delegate the Info.plist names; the window is winit's.
@interface RerunSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property (strong, nonatomic) UIWindow *window;
@end

@implementation RerunSceneDelegate
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    (void)session;
    (void)options;
    if ([scene isKindOfClass:[UIWindowScene class]]) {
        UIWindowScene *windowScene = (UIWindowScene *)scene;
        // After winit attaches its window, so the bar's window sits above it.
        dispatch_async(dispatch_get_main_queue(), ^{
            [[SlamOverlay shared] attachTo:windowScene];
        });
    }
}
@end

// The telemetry hooks librerun_ios.a calls (the fork's main.m defines the same).
uint64_t rerun_ios_phys_footprint_bytes(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (uint64_t)info.phys_footprint;
    }
    return 0;
}

double rerun_ios_process_cpu_seconds(void) {
    task_basic_info_64_data_t tbi;
    mach_msg_type_number_t count = TASK_BASIC_INFO_64_COUNT;
    if (task_info(mach_task_self(), TASK_BASIC_INFO_64, (task_info_t)&tbi, &count) == KERN_SUCCESS) {
        return (double)tbi.user_time.seconds + (double)tbi.user_time.microseconds * 1e-6 +
               (double)tbi.system_time.seconds + (double)tbi.system_time.microseconds * 1e-6;
    }
    return 0.0;
}

int32_t rerun_ios_thermal_state(void) {
    return (int32_t)[NSProcessInfo processInfo].thermalState;
}

// The viewer reads its options from the process arguments, and an app opened from the home screen has none: it gets the
// in-app server's address (without it the viewer shows nothing) and hidden side panels, so the 3D view has the width.
static void add_viewer_defaults(int argc, char *argv[], uint16_t port) {
    static char *args[64];
    static char url_flag[] = "--url";
    static char url[64];
    static char hide[] = "--hide-panels";
    static char mem_flag[] = "--memory-limit-mb";
    static char mem[32];
    int n = 0;
    int has_url = 0;
    for (int i = 0; i < argc && n < 60; i++) {
        if (strcmp(argv[i], "--url") == 0) {
            has_url = 1;
        }
        args[n++] = argv[i];
    }
    if (!has_url && port != 0) {
        snprintf(url, sizeof url, "rerun+http://127.0.0.1:%u/proxy", port);
        args[n++] = url_flag;
        args[n++] = url;
    }
    args[n++] = hide;
    // The viewer's own default caps it at 1000 MB; give it what this device really has, minus room for slam-rs, the
    // encoder and the system (the process is killed past os_proc_available_memory).
    uint64_t available_mb = os_proc_available_memory() / 1000000;
    if (available_mb > 3000) {
        snprintf(mem, sizeof mem, "%llu", (unsigned long long)(available_mb - 1500));
        args[n++] = mem_flag;
        args[n++] = mem;
    }
    args[n] = NULL;
    *_NSGetArgc() = n;
    *_NSGetArgv() = args;
}

int main(int argc, char *argv[]) {
    dispatch_async(dispatch_get_main_queue(), ^{
        [UIApplication sharedApplication].idleTimerDisabled = YES;
    });
    slam_ios_log_start();
    uint16_t port = slam_ios_start_viewer();
    add_viewer_defaults(argc, argv, port);
    fprintf(stderr, "SLAMIOS viewer grpc port=%u memory_available_mb=%llu\n", port, (unsigned long long)(os_proc_available_memory() / 1000000));
    rerun_ios_main();
    return 0;
}
