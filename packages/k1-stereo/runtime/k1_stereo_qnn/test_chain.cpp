// Checks the six depth maps a QNN CPU chain test graph wrote with --depth-out: a K1DEP001 stream with
// float32-metre payloads (flags = 1), laid out as in PROTOCOL.md.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    assert(argc == 3);
    constexpr uint32_t n = 544 * 448;
    std::string mode = argv[2];
    std::ifstream file(argv[1], std::ios::binary);
    char header[48];
    uint32_t size[2], flags;
    assert(file.read(header, sizeof header) && !memcmp(header, "K1DEP001", 8));
    memcpy(size, header + 12, sizeof size);
    memcpy(&flags, header + 44, sizeof flags);
    assert(size[0] == 544 && size[1] == 448 && flags == 1);
    for (uint32_t i = 0; i < 6; ++i) {
        char frame[20];
        uint32_t index, frameFlags, bytes;
        std::vector<float> z(n);
        assert(file.read(frame, sizeof frame));
        memcpy(&index, frame + 8, 4);
        memcpy(&frameFlags, frame + 12, 4);
        memcpy(&bytes, frame + 16, 4);
        assert(index == i && frameFlags == 1 && bytes == n * 4);
        assert(file.read((char *)z.data(), n * 4));
        int low = (mode == "chain" || mode == "chain_logits") ? 1 + int(i) : 1;
        for (uint32_t j = 0; j < n; ++j) {
            double increment = j >= n / 2 ? 1 : 0;
            if (mode == "chain_logits" || mode == "single_logits")
                increment = 3. / (1. + std::exp(-increment / 3.));
            assert(std::abs(z[j] - (low + increment)) < 1e-5);
        }
    }
    assert(file.peek() == EOF);
    printf("PASS 6 full-resolution metric maps from QNN CPU prompt graph (%s)\n", argv[2]);
}
