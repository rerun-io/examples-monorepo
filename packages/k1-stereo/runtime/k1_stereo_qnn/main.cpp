#include "live.hpp"

#include <sys/stat.h>

std::string replay(const Options &o, Engine &e) {
    Clip clip(o.clip.c_str());
    auto c = clip.c;
    Pair p(c.pixels());
    e.prepare(c, o.depth, o.norm, o.pipeline);
    auto offset = clip.file.tellg();
    clip.file.seekg(0, std::ios::end);
    size_t capacity = (clip.file.tellg() - offset) / (2 * c.pixels() + 9);
    clip.file.seekg(offset);
    Stats s(o, e, o.limit ? std::min(size_t(o.limit), capacity) : capacity);
    if (!o.dir.empty()) {
        require(!mkdir(o.dir.c_str(), 0755) || errno == EEXIST, "mkdir failed");
    }
    for (int i = 0; i < o.warmup && clip.next(p); i++) {
        e.preprocess(p, o.color);
        e.execute();
        e.postprocess();
    }
    clip.file.clear();
    clip.file.seekg(offset);
    Pipeline pipeline(s);
    size_t submitted = 0;
    auto start = now();
    while (!o.limit || submitted < size_t(o.limit)) {
        auto begin = now();
        if (!clip.next(p)) {
            break;
        }
        pipeline.submit(p, begin);
        ++submitted;
    }
    pipeline.drain();
    s.wall = (now() - start) / 1e9;
    if (!o.dir.empty()) {
        auto l = e.tensors[2]->shape;
        std::ostringstream h;
        h.precision(14);
        h << R"({"width":)" << l.w << R"(,"height":)" << l.h << R"(,"fx":)" << c.fx * l.w / c.w
          << R"(,"baseline_m":)" << c.baseline << R"(,"frame_indices":[)";
        bool first = true;
        for (auto &item : o.dumps) {
            if (size_t(item.first) < s.samples.size()) {
                if (!first) {
                    h << ",";
                }
                h << item.first;
                first = false;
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
    e.load(o.kind, o.bin, o.lib);
    auto str = o.mode == "live" ? live(o, e) : replay(o, e);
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
