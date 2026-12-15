#include "engine.hpp"
#include <cassert>
int main() {
    Clip clip("/mnt/nas/ssd-8tb/datasets/k1-slam-clips/daytime_k1.clip");
    Pair p(clip.c.pixels());
    Engine e;
    e.load("cpu", "", "./test_graph.so");
    e.prepare(clip.c, true);
    for (int i = 0; i < 9; i++) {
        assert(clip.next(p));
        e.preprocess(p, false);
        e.execute();
        e.postprocess();
        for (int j = 0; j < clip.c.pixels(); j++) {
            assert(e.depth[j] == std::max(0, p.eye[0][j] - p.eye[1][j]));
        }
    }
    puts("PASS QNN CPU subtraction graph, 9 full-frame comparisons (test graph only)");
}
