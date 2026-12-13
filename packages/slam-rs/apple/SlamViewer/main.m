// SlamViewer: slam-rs replays a clip on a background thread and logs to a Rerun gRPC server inside the app; the
// native Rerun viewer (librerun_ios.a, the rerun-ios-native fork) takes the main thread and shows it.
#import <UIKit/UIKit.h>
#include <mach/mach.h>
#include <stdint.h>
#include <stdio.h>

extern void rerun_ios_main(void);
extern uint16_t slam_ios_start_viewer(void);

// winit's UIScene backport needs the scene delegate the Info.plist names; the window is winit's.
@interface RerunSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property (strong, nonatomic) UIWindow *window;
@end

@implementation RerunSceneDelegate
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

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;
    dispatch_async(dispatch_get_main_queue(), ^{
        [UIApplication sharedApplication].idleTimerDisabled = YES;
    });
    uint16_t port = slam_ios_start_viewer();
    fprintf(stderr, "SLAMIOS viewer grpc port=%u (open with --url rerun+http://127.0.0.1:%u/proxy)\n", port, port);
    rerun_ios_main();
    return 0;
}
