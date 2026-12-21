// SlamViewer: slam-rs and the native Rerun viewer (librerun_ios.a, the rerun-ios-native fork) in one app. A SwiftUI
// bar above the viewer starts a replay or a live run on this device's sensors; each run is its own recording in the
// in-app gRPC server the viewer shows.
#import <UIKit/UIKit.h>
#include <crt_externs.h>
#include <os/proc.h>
#include <stdint.h>
#include <stdio.h>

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

// The viewer reads its options from the process arguments; always connect the in-app gRPC server
// (even when extra `--url` targets are passed) and hide side panels so the 3D view has full width.
static void add_viewer_defaults(int argc, char *argv[], uint16_t port) {
    static char *args[64];
    static char url_flag[] = "--url";
    static char url[64];
    static char hide[] = "--hide-panels";
    static char mem_flag[] = "--memory-limit-mb";
    static char mem[32];
    int n = 0;
    for (int i = 0; i < argc && n < 58; i++) {
        args[n++] = argv[i];
    }
    if (port != 0) {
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
