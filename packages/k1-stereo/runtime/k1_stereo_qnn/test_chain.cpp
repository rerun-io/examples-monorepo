#include "test_rrd_writer.hpp"
#include <cassert>
#include <string>

int main(int argc, char **argv) {
    assert(argc == 3);
    constexpr int n = 544 * 448;
    std::string dir = argv[1];
    if (std::string(argv[2]) == "generate") {
        rrd_test::Writer w(dir + "/scene.rrd");
        w.write_calib({544, 448, 200., .07, 200., 272., 224.});
        std::vector<float> prompt(256 * 192);
        for (int i = 0; i < 6; ++i) {
            Bytes left(n, 85), right(n);
            for (int j = 0; j < n; ++j)
                right[j] = 85 - (1 + i + (j >= n / 2 ? 3 : 0));
            int64_t tNs = int64_t(i + 1) * 33333333LL;
            w.write_luma(RrdSource::kCam0Luma, tNs, left);
            w.write_luma(RrdSource::kCam1Luma, tNs, right);
        }
        w.finish();
        for (int j = 0; j < int(prompt.size()); ++j)
            prompt[j] = j < int(prompt.size() / 2) ? 1 : 4;
        std::ofstream out(dir + "/prompt.f32", std::ios::binary);
        assert(out.write((char *)prompt.data(), prompt.size() * 4));
        return 0;
    }
    for (int i = 0; i < 6; ++i) {
        std::ifstream file(dir + "/depth_f000" + std::to_string(i) + ".f32", std::ios::binary);
        std::vector<float> z(n);
        assert(file.read((char *)z.data(), n * 4) && file.peek() == EOF);
        std::string mode = argv[2];
        int low = (mode == "chain" || mode == "chain_logits") ? 1 + i : 1;
        for (int j = 0; j < n; ++j) {
            double increment = j >= n / 2 ? 1 : 0;
            if (mode == "chain_logits" || mode == "single_logits")
                increment = 3. / (1. + std::exp(-increment / 3.));
            assert(std::abs(z[j] - (low + increment)) < 1e-5);
        }
    }
    printf("PASS 6 full-resolution metric maps from QNN CPU prompt graph (%s)\n", argv[2]);
}
