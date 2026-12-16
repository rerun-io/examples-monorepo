#include "live.hpp"

#include <sys/stat.h>

std::string replay(const Options &o, Engine &first, Engine &e) {
    std::optional<net::Socket> sock;
    int fd = -1;
    bool ownsFd = false;
    if (o.x5 == "-") {
        fd = STDIN_FILENO;
    } else if (o.x5.find(':') != std::string::npos && access(o.x5.c_str(), F_OK) != 0) {
        sock.emplace();
        sock->connect(o.x5);
        fd = sock->fd;
    } else {
        fd = open(o.x5.c_str(), O_RDONLY);
        require(fd >= 0, "cannot open X5 stream");
        ownsFd = true;
    }
    X5StreamSource src(fd, ownsFd);
    auto c = src.c;
    Pair p(src.pairer.size);
    first.prepare(c, o.depth, o.norm, o.pipeline, first.prompted && o.logits);
    if (&first != &e)
        e.prepare(c, true, o.refineNorm, o.pipeline, o.logits);
    Stats s(o, first, e, o.limit ? size_t(o.limit) : 4096);
    if (!o.dir.empty()) {
        require(!mkdir(o.dir.c_str(), 0755) || errno == EEXIST, "mkdir failed");
    }
    Pipeline pipeline(s);
    // Cache the warmup pairs so non-seekable streams (stdin/TCP) still start measured output at pair 0.
    std::vector<Pair> warmupCache;
    warmupCache.reserve(size_t(o.warmup));
    for (int i = 0; i < o.warmup && src.next(p); i++) {
        pipeline.warmup(p);
        warmupCache.push_back(p);
    }
    size_t cachedIdx = 0;
    size_t submitted = 0;
    auto start = now();
    while (!o.limit || submitted < size_t(o.limit)) {
        auto begin = now();
        bool hasNext = false;
        if (cachedIdx < warmupCache.size()) {
            p = std::move(warmupCache[cachedIdx++]);
            hasNext = true;
        } else {
            hasNext = src.next(p);
        }
        if (!hasNext) {
            break;
        }
        pipeline.submit(p, begin);
        ++submitted;
        if (o.targetFps)
            pipeline.pace(begin, o.targetFps);
    }
    pipeline.drain();
    s.wall = (now() - start) / 1e9;
    if (!o.dir.empty()) {
        auto l = e.tensors[2]->shape;
        std::ostringstream h;
        h.precision(14);
        h << R"({"width":)" << l.w << R"(,"height":)" << l.h << R"(,"fx":)" << c.fx * l.w / c.w
          << R"(,"baseline_m":)" << c.baseline << R"(,"frame_indices":[)";
        bool firstIndex = true;
        for (auto &item : o.dumps) {
            if (size_t(item.first) < s.samples.size()) {
                if (!firstIndex) {
                    h << ",";
                }
                h << item.first;
                firstIndex = false;
            }
        }
        h << "]}\n";
        auto str = h.str();
        save(o.dir + "/header.json", str.data(), str.size());
    }
    return s.summary();
}
int main(int argc, char **argv) try {
    Options o(argc, argv);
    // Some generated libraries print during compose and cleanup. Keep stdout JSON-only.
    int summary = dup(STDOUT_FILENO);
    require(summary >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "redirect failed");
    Engine e;
    e.load(o.kind, o.bin, o.lib, o.perf);
    Engine refinement;
    bool chain = !o.refineBin.empty() || !o.refineLib.empty();
    if (chain) {
        refinement.share(e, o.refineBin, o.refineLib);
        require(!e.prompted && refinement.prompted, "expected stereo then RGB + 256x192 prompt");
    }
    require(e.prompted == !o.promptFile.empty(), "use --prompt-file only with a standalone prompt graph");
    Engine &output = chain ? refinement : e;
    auto str = o.mode == "live" ? live(o, e, output) : replay(o, e, output);
    if (!o.json.empty()) {
        save(o.json, str.data(), str.size());
    }
    require(dprintf(summary, "%s", str.c_str()) >= 0, "stdout write failed");
    close(summary);
    return 0;
} catch (const std::exception &ex) {
    fprintf(stderr, "k1_stereo_qnn: %s\n", ex.what());
    return 1;
}
