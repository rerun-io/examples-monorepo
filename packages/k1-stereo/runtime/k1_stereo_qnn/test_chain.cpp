#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    assert(argc == 3);
    constexpr int n = 544 * 448;
    std::string dir = argv[1];
    std::string mode = argv[2];
    for (int i = 0; i < 6; ++i) {
        std::ifstream file(dir + "/depth_f000" + std::to_string(i) + ".f32", std::ios::binary);
        std::vector<float> z(n);
        assert(file.read((char *)z.data(), n * 4) && file.peek() == EOF);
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
