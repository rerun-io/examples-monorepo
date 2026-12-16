#pragma once
#include "power.hpp"
#include "pixels.hpp"
#include <charconv>
#include <map>
#include <omp.h>
#include <sched.h>
#include <string>

inline int integer(const std::string &s) {
    int i = 0;
    auto end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, i);
    require(r.ec == std::errc() && r.ptr == end && i >= 0, "expected nonnegative integer");
    return i;
}
inline double real(const std::string &s, const char *err) {
    size_t used = 0;
    double v = 0;
    try {
        v = std::stod(s, &used);
    } catch (const std::exception &) {
        require(false, err);
    }
    require(used == s.size() && std::isfinite(v), err);
    return v;
}
inline std::vector<int> indices(const std::string &s) {
    std::vector<int> ids;
    size_t pos = 0;
    while (true) {
        auto next = s.find(',', pos);
        ids.push_back(integer(s.substr(pos, next - pos)));
        if (next == std::string::npos) {
            return ids;
        }
        pos = next + 1;
    }
}
struct Options {
    std::string perf, profileJson, refineBin, refineLib, promptFile;
    double targetFps = 0;
    std::string mode, kind, bin, lib, x5, tee, json, dir, depthConnect;
    int warmup, limit, duration;
    int stride = 1;          // live: run inference on every stride-th matched pair
    float depthMeter = 125;  // K1DEP001 codes per metre
    bool depth, color, pipeline, logits;
    Norm norm, refineNorm;
    std::map<int, std::string> dumps;
    Options(int argc, char **argv) {
        require(argc >= 2, "usage: k1_stereo_qnn replay|live --backend htp|gpu|cpu (--context FILE | "
                           "--model-lib FILE) --x5 (-|FILE|IP:PORT)");
        mode = argv[1];
        require(mode == "live" || mode == "replay", "unknown mode");
        std::map<std::string, std::string> args;
        for (int i = 2; i < argc; i++) {
            std::string k = argv[i];
            require(k.rfind("--", 0) == 0 && !args.count(k), "expected unique --option");
            if (k == "--pipeline" || k == "--luma-only" || k == "--allow-reserved-cpus") {
                args[k] = "yes";
            } else {
                require(++i < argc, "missing option value");
                args[k] = argv[i];
            }
        }
        auto get = [&](const char *k, std::string def = "") {
            auto v = args.extract(k);
            return v.empty() ? def : v.mapped();
        };
        perf = get("--perf-profile", "burst");
        if (perf != "none") {
            powerConfig(perf, 0);  // "none" skips the HTP power vote
        }
        kind = get("--backend");
        require(kind == "htp" || kind == "gpu" || kind == "cpu", "invalid --backend");
        bin = get("--context");
        lib = get("--model-lib");
        require(bin.empty() != lib.empty(), "specify exactly one --context or --model-lib");
        json = get("--json-out");
        profileJson = get("--profile-json");
        require(profileJson.empty() || profileJson != json, "profile and summary need different paths");
        pipeline = !get("--pipeline").empty();
        auto out = get("--output-mode", "disparity");
        depth = out == "depth";
        require(depth || out == "disparity" || out == "logits_sigmoid", "invalid output mode");
        refineBin = get("--refine-context");
        refineLib = get("--refine-model-lib");
        promptFile = get("--prompt-file");
        auto refineOut = get("--refine-output-mode");
        bool chain = !refineBin.empty() || !refineLib.empty();
        require(refineOut.empty() || (chain && refineOut == "logits_sigmoid"),
                "--refine-output-mode logits_sigmoid requires a refinement graph");
        logits = out == "logits_sigmoid" || refineOut == "logits_sigmoid";
        require(!logits || chain || !promptFile.empty(), "logits_sigmoid requires a prompt graph");
        require(refineBin.empty() || refineLib.empty(), "specify only one refinement graph");
        require(promptFile.empty() || (refineBin.empty() && refineLib.empty()),
                "cannot combine prompt file and refinement");
        auto parseNorm = [](const std::string &in) {
            require(in == "raw255" || in == "unit01" || in == "imagenet", "bad input normalization");
            return in == "raw255" ? Norm::Raw : in == "unit01" ? Norm::Unit : Norm::ImageNet;
        };
        norm = parseNorm(get("--input-norm", "raw255"));
        refineNorm = parseNorm(get("--refine-input-norm", "raw255"));
        warmup = limit = duration = 0;
        color = false;
        if (mode == "live") {
            x5 = get("--x5");
            tee = get("--tee-listen");
            duration = integer(get("--duration", "15"));
            require(!x5.empty() && duration <= 86400,
                    "live requires --x5 and --duration 0..86400 seconds (0 runs until SIGINT/SIGTERM)");
            if (auto s = get("--stride"); !s.empty()) {
                stride = integer(s);
                require(stride >= 1, "--stride must be >= 1");
            }
            depthConnect = get("--depth-connect");
            if (auto dm = get("--depth-meter"); !dm.empty()) {
                require(!depthConnect.empty(), "--depth-meter requires --depth-connect");
                double m = real(dm, "invalid --depth-meter");
                require(m > 0 && m <= 1e6, "invalid --depth-meter");
                depthMeter = float(m);
            }
            color = get("--luma-only").empty();
        } else {
            x5 = get("--x5");
            targetFps = real(get("--target-fps", "0"), "invalid --target-fps");
            require(targetFps >= 0 && (!targetFps || 1e9 / targetFps < 9e18), "invalid --target-fps");
            require(!x5.empty(), "replay requires --x5 (-, FILE, or IP:PORT)");
            warmup = integer(get("--warmup", "10"));
            limit = integer(get("--max-frames", "0"));
            dir = get("--dump-dir");
            if (!dir.empty()) {
                for (int i : indices(get("--dump-frames", "0,50,100,150,200,250,300,400,500,600"))) {
                    char name[64];
                    snprintf(name, sizeof name, "/depth_f%04d.f32", i);
                    dumps[i] = dir + name;
                }
            }
        }
        bool allow = !get("--allow-reserved-cpus").empty();
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (int i : indices(get("--cpus", "0,1,2"))) {
            require(i <= 7, "K1 cores are 0..7");
            require(allow || (i != 4 && i != 5),
                    "cores 4 and 5 reserved, use --allow-reserved-cpus to override");
            CPU_SET(i, &mask);
        }
        int threads = integer(get("--threads", "2"));
        require(threads >= 1 && threads <= 8, "expected 1..8 threads");
        if (!args.empty()) {
            throw std::runtime_error("unknown argument " + args.begin()->first);
        }
        require(!sched_setaffinity(0, sizeof mask, &mask), "sched_setaffinity failed");
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
    }
};
