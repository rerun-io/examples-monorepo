#pragma once
#include "pixels.hpp"

struct DepthRange {
    float low = 0, high = 0;
    float metric(float normalized) const {
        return std::isfinite(normalized) ? normalized * (high - low) + low : 0.f;
    }
};

struct Prompt {
    static constexpr int width = 256, height = 192;
    std::vector<int> indices;
    std::vector<float> valid;

    Prompt(int w, int h) {
        // Nearest pixel center preserves holes and depth discontinuities.
        indices.reserve(width * height);
        valid.reserve(width * height);
        for (int y = 0; y < height; ++y) {
            int row = (2 * y + 1) * h / (2 * height);
            for (int x = 0; x < width; ++x)
                indices.push_back(row * w + (2 * x + 1) * w / (2 * width));
        }
    }
    DepthRange pack(const std::vector<float> &depth, Codec codec, Bytes &dst) {
        auto usable = [](float z) { return z > .15f && z < 10.f; };
        valid.clear();
        for (int i : indices)
            if (usable(depth[i]))
                valid.push_back(depth[i]);
        DepthRange range;
        if (!valid.empty()) {
            auto percentile = [&](double fraction) {
                double rank = fraction * (valid.size() - 1);
                auto it = valid.begin() + size_t(rank);
                std::nth_element(valid.begin(), it, valid.end());
                float a = *it;
                if (rank == size_t(rank))
                    return a;
                float b = *std::min_element(it + 1, valid.end());
                return a + (b - a) * float(rank - size_t(rank));
            };
            range.low = percentile(.02);
            range.high = percentile(.98);
        }
        float scale = range.high > range.low ? 1.f / (range.high - range.low) : 0;
        int bytes = codec.bytes();
        for (size_t i = 0; i < indices.size(); ++i) {
            float z = depth[indices[i]];
            float f = usable(z) ? std::clamp((z - range.low) * scale, 0.f, 1.f) : 0;
            auto bits = codec.encode(f);
            memcpy(dst.data() + i * bytes, &bits, bytes);
        }
        return range;
    }
};
