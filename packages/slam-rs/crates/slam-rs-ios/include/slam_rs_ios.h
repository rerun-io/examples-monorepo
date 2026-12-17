// C ABI of crates/slam-rs-ios (lib.rs, viewer.rs) and canonical viewer inset/URL hooks.
// Shared bridging header for both SlamNative and SlamViewer; build-viewer.sh derives
// its exported_symbols_list directly from the `slam_*` declarations here.
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Core replay & telemetry (SlamNative + SlamViewer)
char *slam_ios_replay(const char *request_json);
void slam_ios_free(char *text);
void slam_ios_progress(uint64_t *out);
void slam_ios_stop(void);
size_t slam_ios_default_threads(void);

// SlamViewer in-app gRPC server & catalog streaming
uint16_t slam_ios_start_viewer(void);
uint16_t slam_ios_viewer_port(void);
char *slam_ios_viewer_catalog(const char *request_json);
char *slam_ios_catalog_status(void);
void slam_ios_log_start(void);
uint8_t slam_ios_quarter_turns(double x, double y, double z);

// SlamViewer live sensor pipeline
char *slam_live_start(const char *request_json);
void slam_live_push_gyro(int64_t t_ns, double x, double y, double z);
void slam_live_push_accel(int64_t t_ns, double x, double y, double z);
bool slam_live_push_frame(
    int64_t t_ns,
    const uint8_t *plane,
    size_t width,
    size_t height,
    size_t stride,
    const double *k,
    const float *arkit_world_from_camera
);
bool slam_live_push_frame_nv12(
    int64_t t_ns,
    const uint8_t *plane,
    size_t width,
    size_t height,
    size_t stride,
    const uint8_t *uv_plane,
    size_t uv_stride,
    const double *k,
    const float *arkit_world_from_camera
);
void slam_live_push_video(int64_t t_ns, const uint8_t *sample, size_t len, bool is_keyframe);
char *slam_live_status(void);
char *slam_live_stop(void);

// Canonical native Rerun iOS viewer (librerun_ios.a)
void rerun_ios_set_extra_insets(float top, float bottom);
void rerun_ios_open_url(const char *url_or_path);
