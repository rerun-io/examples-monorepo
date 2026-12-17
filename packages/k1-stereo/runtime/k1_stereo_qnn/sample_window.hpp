#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// Per-frame latencies (ms) of one processed frame.
struct Sample {
    double pre, infer, post, total, camera, stage1, bridge, stage2;
};
// The newest `capacity` per-frame samples in a ring, so an unbounded live run (--duration 0) keeps
// constant memory: latency percentiles cover that window, frame counts cover the whole run.
struct SampleWindow {
    static constexpr size_t kDefaultCapacity = size_t(1) << 15;  // 32768 frames, ~9 min at 60 fps, 2 MiB
    explicit SampleWindow(size_t capacity = kDefaultCapacity) : capacity(capacity) {}
    void push(const Sample &sample) {
        if (ring.size() < capacity) {
            ring.push_back(sample);
        } else {
            ring[total % capacity] = sample;
        }
        ++total;
    }
    // Nearest-rank percentile of one field over the window; reorders the ring.
    double percentile(double Sample::*member, double q) {
        std::sort(ring.begin(), ring.end(), [&](const Sample &a, const Sample &b) { return a.*member < b.*member; });
        return ring[size_t(std::ceil(q * ring.size())) - 1].*member;
    }
    size_t capacity;
    size_t total = 0;
    std::vector<Sample> ring;
};
