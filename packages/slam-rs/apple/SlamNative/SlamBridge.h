// The C ABI of crates/slam-rs-ios (src/lib.rs).
#include <stdint.h>
char *slam_ios_replay(const char *request_json);
void slam_ios_free(char *text);
void slam_ios_progress(uint64_t *out);
void slam_ios_stop(void);
