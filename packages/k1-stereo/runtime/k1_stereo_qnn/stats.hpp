#pragma once
#include "engine.hpp"
#include "depth_stream.hpp"
#include "options.hpp"
#include <ctime>
#include <fcntl.h>
#include <unistd.h>

inline int64_t now(clockid_t clock = CLOCK_MONOTONIC) {
    timespec t;
    clock_gettime(clock, &t);
    return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
inline void save(const std::string &path, const void *data, size_t n) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("cannot open " + path);
    }
    auto p = static_cast<const uint8_t *>(data);
    while (n) {
        auto written = write(fd, p, n);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            break;
        }
        p += written;
        n -= written;
    }
    require(close(fd) == 0 && !n, "write failed");
}
struct Sample {
    double pre, infer, post, total, camera, stage1, bridge, stage2;
};
struct Frame {
    int slot = 0;
    int64_t start = 0, camera = 0, pre = 0, infer = 0, stage1 = 0, bridge = 0, stage2 = 0;
    int64_t t_ns = 0;  // X5 pair time (k1-slam-rs x5_t_ns), sent unchanged as K1DEP001 t_ns
};
struct Stats {
    const Options &opt;
    Engine &first, &e;
    std::optional<Prompt> bridge;
    std::vector<Sample> samples;
    // Count exact output codes up to 16 bits. For f32 keep 12 mantissa bits.
    // Prompted outputs change scale each frame, so accumulate their metric float bins.
    bool floatBins;
    std::vector<uint64_t> hist;
    uint64_t valid = 0;
    size_t received = 0, selected = 0, packets = 0, teePackets = 0, teeClients = 0;
    bool estimated = false;
    double wall = 0;
    bool growable;  // capacity 0: samples grow (live --duration 0)
    k1dep::Sender *depthOut = nullptr;
    Stats(const Options &options, Engine &engine, Engine &output, size_t capacity)
        : opt(options), first(engine), e(output), floatBins(output.prompted || output.lookup.empty()),
          hist(floatBins ? 1 << 20 : output.lookup.size() * omp_get_max_threads()), growable(!capacity) {
        samples.reserve(capacity ? capacity : 4096);
        if (&first != &e) {
            auto l = first.tensors[2]->shape;
            bridge.emplace(l.w, l.h);
        } else if (e.prompted) {
            std::ifstream in(opt.promptFile, std::ios::binary);
            std::vector<float> values(Prompt::width * Prompt::height);
            require(in.read((char *)values.data(), values.size() * sizeof(float)) && in.peek() == EOF,
                    "--prompt-file requires exactly 256x192 float32 metres");
            Prompt prompt(Prompt::width, Prompt::height);
            auto &t = *e.tensors[1];
            e.ranges[0] = prompt.pack(values, t.codec, t.data[0]);
            if (opt.pipeline) {
                e.ranges[1] = e.ranges[0];
                std::copy(t.data[0].begin(), t.data[0].end(), t.data[1].begin());
            }
        }
    }
    void finish(const Frame &frame) {
        auto post = now();
        e.postprocess(frame.slot, hist.data());
        auto depthTime = now();
        if (floatBins) {
            for (float f : e.depth) {
                if (f > 0) {
                    uint32_t b;
                    memcpy(&b, &f, 4);
                    hist[b >> 11]++;
                    valid++;
                }
            }
        }
        if (auto it = opt.dumps.find(samples.size()); it != opt.dumps.end()) {
            save(it->second, e.depth.data(), e.depth.size() * 4);
        }
        if (depthOut) {
            depthOut->submit(e.depth.data(), e.depth.size(), frame.t_ns);
        }
        require(growable || samples.size() < samples.capacity(), "frame capacity exceeded");
        auto end = now();
        samples.push_back({frame.pre / 1e6, frame.infer / 1e6, (end - post) / 1e6, (end - frame.start) / 1e6,
                           (depthTime - frame.camera) / 1e6, frame.stage1 / 1e6, frame.bridge / 1e6,
                           frame.stage2 / 1e6});
    }
    std::string summary() {
        const size_t n = samples.size();
        require(n > 0 && wall > 0, "no stereo frames processed");
        auto pct = [&](double Sample::*member, double q) {
            std::sort(samples.begin(), samples.end(),
                      [&](const Sample &a, const Sample &b) { return a.*member < b.*member; });
            return samples[size_t(std::ceil(q * n)) - 1].*member;
        };
        float median = 0;
        uint64_t sum = 0;
        if (!floatBins) {
            auto nCodes = e.lookup.size();
            for (size_t i = nCodes; i < hist.size(); i++) {
                hist[i % nCodes] += hist[i];
            }
            std::vector<std::pair<float, uint64_t>> bins;
            for (uint32_t i = 0; i < nCodes; i++) {
                if (hist[i]) {
                    float f = e.lookup[i];
                    if (f > 0) {
                        valid += hist[i];
                        bins.emplace_back(f, hist[i]);
                    }
                }
            }
            std::sort(bins.begin(), bins.end());
            for (auto [f, count] : bins) {
                sum += count;
                if (sum * 2 >= valid) {
                    median = f;
                    break;
                }
            }
        } else {
            for (uint32_t i = 0; valid && i < hist.size(); i++) {
                sum += hist[i];
                if (sum * 2 >= valid) {
                    uint32_t b = i << 11;
                    memcpy(&median, &b, 4);
                    break;
                }
            }
        }
        auto &t = e.tensors;
        std::ostringstream s;
        s.precision(10);
        s << R"({"mode":")" << opt.mode << R"(","backend":")" << opt.kind << R"(","frames":)" << n
          << R"(,"pipeline":)" << (opt.pipeline ? "true" : "false") << R"(,"wall_s":)" << wall << R"(,"fps":)"
          << n / wall << R"(,"pre_p50_ms":)" << pct(&Sample::pre, .5) << R"(,"infer_p50_ms":)"
          << pct(&Sample::infer, .5) << R"(,"infer_p95_ms":)" << pct(&Sample::infer, .95)
          << R"(,"post_p50_ms":)" << pct(&Sample::post, .5) << R"(,"total_p50_ms":)"
          << pct(&Sample::total, .5) << R"(,"total_p95_ms":)" << pct(&Sample::total, .95)
          << R"(,"total_max_ms":)" << pct(&Sample::total, 1) << R"(,"input_dims":[)" << t[0]->dimensions
          << "," << t[1]->dimensions << "]"
          << R"(,"output_dims":)" << t[2]->dimensions << R"(,"depth_valid_pct":)"
          << 100. * valid / n / e.depth.size() << R"(,"depth_median_m":)" << median;
        s << R"(,"perf_profile":")" << opt.perf << R"(","target_fps":)" << opt.targetFps;
        if (bridge) {
            s << R"(,"stage1_p50_ms":)" << pct(&Sample::stage1, .5) << R"(,"bridge_p50_ms":)"
              << pct(&Sample::bridge, .5) << R"(,"stage2_p50_ms":)" << pct(&Sample::stage2, .5);
        }
        if (opt.mode == "live") {
            s << R"(,"stride":)" << opt.stride << R"(,"x5_packets_received":)" << packets
              << R"(,"tee_packets_forwarded":)" << teePackets << R"(,"tee_clients":)" << teeClients << R"(,"pairs_received":)" << received
              << R"(,"pairs_selected":)" << selected << R"(,"pairs_processed":)" << n
              << R"(,"pairs_dropped":)" << selected - n << R"(,"achieved_fps":)" << n / wall
              << R"(,"camera_to_depth_p50_ms":)" << pct(&Sample::camera, .5)
              << R"(,"camera_to_depth_p95_ms":)" << pct(&Sample::camera, .95)
              << R"(,"camera_clock_estimated":)" << (estimated ? "true" : "false");
            if (depthOut) {
                s << R"(,"depth_meter":)" << opt.depthMeter << R"(,"depth_frames_sent":)" << depthOut->sent
                  << R"(,"depth_frames_dropped":)" << depthOut->dropped;
            }
        }
        s << "}\n";
        return s.str();
    }
};
