#include "live.hpp"

#include <sys/stat.h>

std::string replay(const Options &o, Engine &first, Engine &e) {
    Clip clip(o.clip.c_str());
    auto c = clip.c;
    Pair p(c.pixels());
    first.prepare(c, o.depth, o.norm, o.pipeline, first.prompted && o.logits);
    if (&first != &e)
        e.prepare(c, true, o.refineNorm, o.pipeline, o.logits);
    auto offset = clip.file.tellg();
    clip.file.seekg(0, std::ios::end);
    // Reserve hint (upper bound on 'F' records; 'I' and 'H' records only add bytes).
    size_t capacity = (clip.file.tellg() - offset) / (2 * c.pixels() + 9);
    clip.file.seekg(offset);
    Stats s(o, first, e, o.limit ? std::min(size_t(o.limit), capacity) : capacity);
    if (!o.dir.empty()) {
        require(!mkdir(o.dir.c_str(), 0755) || errno == EEXIST, "mkdir failed");
    }
    Pipeline pipeline(s);
    for (int i = 0; i < o.warmup && clip.next(p); i++) {
        pipeline.warmup(p);
    }
    clip.file.clear();
    clip.file.seekg(offset);
    size_t submitted = 0;
    auto start = now();
    while (!o.limit || submitted < size_t(o.limit)) {
        auto begin = now();
        if (!clip.next(p)) {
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
