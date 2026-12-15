#pragma once
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include "source.hpp"
#include <QnnTypes.h>
#include <algorithm>
#include <omp.h>

using RGB = std::array<float, 3>;
// BT.601 video range, interleaved U,V at half resolution.
inline RGB rgb(const uint8_t *p, int w, int h, int x, int y) {
    auto uv = p + w * h + y / 2 * w + (x & ~1);
    int u = uv[0] - 128, v = uv[1] - 128, l = 298 * (p[y * w + x] - 16);
    auto clip = [](int z) { return float(std::clamp((z + 128) >> 8, 0, 255)); };
    return {clip(l + 409 * v), clip(l - 100 * u - 208 * v), clip(l + 516 * u)};
}
struct Resize {
    struct Tap {
        int a, b;
        float f;
    };
    Calib src;
    std::vector<Tap> xs, ys;
    static std::vector<Tap> axis(int in, int out) {
        std::vector<Tap> taps(out);
        for (int i = 0; i < out; i++) {
            float x = std::clamp((i + .5f) * in / out - .5f, 0.f, float(in - 1));
            taps[i] = {int(x), std::min(int(x) + 1, in - 1), x - int(x)};
        }
        return taps;
    }
    Resize(Calib c, int w, int h) : src(c), xs(axis(c.w, w)), ys(axis(c.h, h)) {}
    RGB sample(const uint8_t *p, int x, int y, bool color) const {
        auto get = [&](int i, int j) {
            if (color) {
                return rgb(p, src.w, src.h, i, j);
            }
            float l = p[j * src.w + i];
            return RGB{l, l, l};
        };
        if (xs.size() == unsigned(src.w) && ys.size() == unsigned(src.h)) {
            return get(x, y);
        }
        auto a = xs[x], b = ys[y];
        auto mix = [](RGB l, RGB r, float t) {
            for (int k = 0; k < 3; k++) {
                l[k] += (r[k] - l[k]) * t;
            }
            return l;
        };
        return mix(mix(get(a.a, b.a), get(a.b, b.a), a.f), mix(get(a.a, b.b), get(a.b, b.b), a.f), b.f);
    }
};

struct Codec {
    Qnn_DataType_t type;
    float scale = 1;
    int offset = 0;
    int bytes() const {
        switch (type) {
        case QNN_DATATYPE_FLOAT_32:
            return 4;
        case QNN_DATATYPE_FLOAT_16:
        case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_SFIXED_POINT_16:
            return 2;
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
            return 1;
        default:
            throw std::runtime_error("unsupported tensor type");
        }
    }
    uint32_t encode(float f) const {
        if (type == QNN_DATATYPE_FLOAT_32) {
            uint32_t b;
            memcpy(&b, &f, 4);
            return b;
        }
        if (type == QNN_DATATYPE_FLOAT_16) {
            _Float16 half = static_cast<_Float16>(f);
            uint16_t b;
            memcpy(&b, &half, 2);
            return b;
        }
        float q = std::round(f / scale) - offset;
        switch (type) {
        case QNN_DATATYPE_UFIXED_POINT_8:
            return std::clamp(q, 0.f, 255.f);
        case QNN_DATATYPE_UFIXED_POINT_16:
            return std::clamp(q, 0.f, 65535.f);
        case QNN_DATATYPE_SFIXED_POINT_8:
            return uint8_t(int8_t(std::clamp(q, -128.f, 127.f)));
        default:
            return uint16_t(int16_t(std::clamp(q, -32768.f, 32767.f)));
        }
    }
    float decode(uint32_t b) const {
        switch (type) {
        case QNN_DATATYPE_FLOAT_32: {
            float f;
            memcpy(&f, &b, 4);
            return f;
        }
        case QNN_DATATYPE_FLOAT_16: {
            _Float16 h;
            memcpy(&h, &b, 2);
            return h;
        }
        case QNN_DATATYPE_SFIXED_POINT_8:
            return (float(int8_t(b)) + offset) * scale;
        case QNN_DATATYPE_SFIXED_POINT_16:
            return (float(int16_t(b)) + offset) * scale;
        default:
            return (float(b) + offset) * scale;
        }
    }
};
struct Layout {
    int w, h, c;
    bool planar;
    Layout(const uint32_t *d, int n) {
        require(n >= 2 && n <= 4, "expected rank 2-4");
        if (n == 4) {
            require(*d++ == 1, "expected batch one");
            n--;
        }
        for (int i = 0; i < n; i++) {
            require(d[i] && d[i] <= 8192, "invalid tensor dimension");
        }
        planar = n == 3 && (d[0] == 1 || d[0] == 3);
        c = n == 2 ? 1 : (planar ? d[0] : d[2]);
        h = d[planar];
        w = d[1 + planar];
        require(c == 1 || c == 3, "expected grayscale or RGB");
    }
};
enum class Norm { Raw, Unit, ImageNet };

// One scratch area per OpenMP worker. Adjacent output rows can share a source row.
struct Packer {
    struct Rows {
        Bytes rgb;
        std::vector<float> horizontal[2];
        explicit Rows(int w, int srcW) : rgb(3 * srcW) {
            for (auto &a : horizontal) {
                a.resize(3 * w);
            }
        }
    };
    Layout l;
    Codec codec;
    const Resize &resize;
    Norm norm;
    uint32_t lut[3][256];
    uint8_t lut3[256][3];
    bool identity = true;
    std::vector<Rows> scratch;
    // A pair of 8-lane table lookups gathers adjacent samples from a single 16-byte window.
    struct Block {
        int base;
        uint8_t a[8], b[8];
        float weight[8];
    };
    std::vector<Block> blocks;
    static constexpr float mean[] = {.485f, .456f, .406f}, sd[] = {.229f, .224f, .225f};
    float normalize(float v, int k) const {
        if (norm == Norm::Raw) {
            return v;
        }
        v /= 255.f;
        return norm == Norm::Unit ? v : (v - mean[k]) / sd[k];
    }
    Packer(Layout layout, Codec c, const Resize &r, Norm n) : l(layout), codec(c), resize(r), norm(n) {
        for (int k = 0; k < 3; k++) {
            for (int i = 0; i < 256; i++) {
                lut[k][i] = codec.encode(normalize(i, k));
                lut3[i][k] = uint8_t(lut[k][i]);
                // A near-unit scale can still map every byte to itself.
                identity &= lut[k][i] == unsigned(i);
            }
        }
        if (r.src.w >= 16) {
            for (int x = 0; x + 8 <= l.w; x += 8) {
                Block block{};
                block.base = std::min(r.xs[x].a, r.src.w - 16);
                if (r.xs[x + 7].b >= block.base + 16) {
                    break;
                }
                for (int j = 0; j < 8; j++) {
                    auto t = r.xs[x + j];
                    block.a[j] = t.a - block.base;
                    block.b[j] = t.b - block.base;
                    block.weight[j] = t.f;
                }
                blocks.push_back(block);
            }
        }
        for (int i = 0; i < omp_get_max_threads(); i++) {
            scratch.emplace_back(l.w, r.src.w);
        }
    }
    const uint8_t *row(Rows &rows, const uint8_t *src, int y, bool color) const {
        int w = resize.src.w;
        auto p = src + y * w;
        if (!color) {
            return p;
        }
        auto uv = src + w * resize.src.h + (y / 2) * w;
        auto clip = [](int n) { return uint8_t(std::clamp(n >> 8, 0, 255)); };

        int x = 0;
#ifdef __aarch64__
        // Load each UV pair once, then share its contribution across neighboring Y values.
        for (; x + 16 <= w; x += 16) {
            auto chroma = vld2_u8(uv + x);
            auto duplicate = [](uint8x8_t z) {
                auto signedValue = vreinterpretq_s16_u16(vsubl_u8(z, vdup_n_u8(128)));
                return vzipq_s16(signedValue, signedValue);
            };
            auto us = duplicate(chroma.val[0]), vs = duplicate(chroma.val[1]);
            for (int half = 0; half < 2; half++) {
                int i = x + 8 * half;
                auto yy = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(p + i), vdup_n_u8(16)));
                auto convert = [](int16x4_t y, int16x4_t u, int16x4_t v) {
                    int32x4x3_t result;
                    auto base = vmull_n_s16(y, 298);
                    result.val[0] = vmlal_n_s16(base, v, 409);
                    result.val[1] = vmlsl_n_s16(vmlsl_n_s16(base, u, 100), v, 208);
                    result.val[2] = vmlal_n_s16(base, u, 516);
                    return result;
                };
                auto u = us.val[half], v = vs.val[half];
                auto lo = convert(vget_low_s16(yy), vget_low_s16(u), vget_low_s16(v));
                auto hi = convert(vget_high_s16(yy), vget_high_s16(u), vget_high_s16(v));
                uint8x8x3_t result;
                for (int k = 0; k < 3; k++) {
                    result.val[k] =
                        vqmovun_s16(vcombine_s16(vrshrn_n_s32(lo.val[k], 8), vrshrn_n_s32(hi.val[k], 8)));
                }
                vst3_u8(rows.rgb.data() + 3 * i, result);
            }
        }
#endif
        for (; x < w; x += 2) {
            int u = uv[x] - 128, v = uv[x + 1] - 128;
            int dr = 409 * v, dg = -100 * u - 208 * v, db = 516 * u;
            for (int i = x; i < x + 2; i++) {
                int y0 = 298 * (p[i] - 16) + 128;
                rows.rgb[3 * i] = clip(y0 + dr);
                rows.rgb[3 * i + 1] = clip(y0 + dg);
                rows.rgb[3 * i + 2] = clip(y0 + db);
            }
        }
        return rows.rgb.data();
    }
    template <class T> void store(T *dst, int i, int k, uint32_t v) const {
        dst[l.planar ? k * l.w * l.h + i : i * l.c + k] = T(v);
    }

    // NV12 conversion already produced interleaved RGB bytes in the destination order.
    template <class T> void bytes(T *dst, const uint8_t *p, int y, bool color) const {
        int x = 0;
        if constexpr (sizeof(T) == 1) {
            // Look up all three normalized channels at once. Keep NEON replication for identity codes.
            if (!color && !l.planar && l.c == 3 && norm != Norm::Raw && !identity) {
                auto d = dst + 3 * y * l.w;
#pragma GCC unroll 8
                for (int i = 0; i < l.w; ++i)
                    memcpy(d + 3 * i, lut3[p[i]], 3);
                return;
            }
            if (color && !l.planar && l.c == 3) {
                auto d = dst + 3 * y * l.w;
                int n = 3 * l.w;
                if (identity) {
                    memcpy(d, p, n);
                } else if (norm != Norm::ImageNet) {
                    const auto &table = lut[0];
#pragma GCC unroll 8
                    for (int i = 0; i < n; i++) {
                        d[i] = table[p[i]];
                    }
                } else {
                    for (int i = 0; i < n; i += 3) {
                        d[i] = lut[0][p[i]];
                        d[i + 1] = lut[1][p[i + 1]];
                        d[i + 2] = lut[2][p[i + 2]];
                    }
                }
                return;
            }
        }
        if (!color && !l.planar && l.c == 3 && norm != Norm::ImageNet) {
            T *d = dst + 3 * y * l.w;
#ifdef __aarch64__
            if constexpr (sizeof(T) == 2) {
                for (; x + 8 <= l.w; x += 8) {
                    uint16_t codes[8];
                    for (int j = 0; j < 8; j++) {
                        codes[j] = lut[0][p[x + j]];
                    }
                    auto a = vld1q_u16(codes);
                    vst3q_u16(d + 3 * x, uint16x8x3_t{{a, a, a}});
                }
            } else if constexpr (sizeof(T) == 1) {
                for (; x + 16 <= l.w; x += 16) {
                    uint8x16_t a;
                    if (identity) {
                        a = vld1q_u8(p + x);
                    } else {
                        uint8_t codes[16];
                        for (int j = 0; j < 16; j++) {
                            codes[j] = lut[0][p[x + j]];
                        }
                        a = vld1q_u8(codes);
                    }
                    vst3q_u8(d + 3 * x, uint8x16x3_t{{a, a, a}});
                }
            }
#endif
            for (; x < l.w; x++) {
                d[3 * x] = d[3 * x + 1] = d[3 * x + 2] = lut[0][p[x]];
            }
            return;
        }
        for (; x < l.w; x++) {
            for (int k = 0; k < l.c; k++) {
                store(dst, y * l.w + x, k, lut[k][p[color ? 3 * x + k : x]]);
            }
        }
    }

    // Avoid the intermediate byte for high precision tensors. For LAS2, half
    // a luma code can span 128 U16 codes. Vectorize the final interpolation.
    template <class T>
    void fractional(T *dst, const float *a, const float *b, float f, int y, bool color) const {
        int x = 0;
        float inverse = 1.f / codec.scale;
        bool u16 = codec.type == QNN_DATATYPE_UFIXED_POINT_16;
#ifdef __aarch64__
        if ((sizeof(T) == 1 || norm == Norm::Raw) && l.c == 3 && !l.planar) {
            auto interpolate = [&](int i) {
                auto v = vld1q_f32(a + i);
                return vaddq_f32(v, vmulq_n_f32(vsubq_f32(vld1q_f32(b + i), v), f));
            };
            if constexpr (sizeof(T) == 1) {
                // Round before applying the QNN zero point, then saturate in
                // the signed or unsigned code domain. Reuse luma across RGB.
                auto codes = [&](int i, int k) {
                    auto v = interpolate(i);
                    if (norm != Norm::Raw) {
                        v = vdivq_f32(v, vdupq_n_f32(255.f));
                    }
                    if (norm == Norm::ImageNet) {
                        v = vdivq_f32(vsubq_f32(v, vdupq_n_f32(mean[k])), vdupq_n_f32(sd[k]));
                    }
                    auto q = vcvtaq_s32_f32(vmulq_n_f32(v, inverse));
                    return vqmovn_s32(vqsubq_s32(q, vdupq_n_s32(codec.offset)));
                };
                auto eight = [&](int i, int k) {
                    auto v = vcombine_s16(codes(i, k), codes(i + 4, k));
                    if (codec.type == QNN_DATATYPE_SFIXED_POINT_8) {
                        return vreinterpret_u8_s8(vqmovn_s16(v));
                    }
                    return vqmovun_s16(v);
                };
                bool replicate = !color && norm != Norm::ImageNet;
                for (; x + 16 <= l.w; x += 16) {
                    auto plane = [&](int k) {
                        int i = color ? x + k * l.w : x;
                        return vcombine_u8(eight(i, k), eight(i + 8, k));
                    };
                    auto r = plane(0);
                    auto g = replicate ? r : plane(1);
                    auto blue = replicate ? r : plane(2);
                    vst3q_u8(dst + 3 * (y * l.w + x), uint8x16x3_t{{r, g, blue}});
                }
            } else if constexpr (sizeof(T) == 4) {
                for (; x + 4 <= l.w; x += 4) {
                    auto red = interpolate(x);
                    auto green = color ? interpolate(x + l.w) : red;
                    auto blue = color ? interpolate(x + 2 * l.w) : red;
                    vst3q_u32(dst + 3 * (y * l.w + x),
                              uint32x4x3_t{{vreinterpretq_u32_f32(red), vreinterpretq_u32_f32(green),
                                            vreinterpretq_u32_f32(blue)}});
                }
            } else if constexpr (sizeof(T) == 2) {
                auto convert = [&](int i) {
                    auto v = interpolate(i);
                    if (!u16) {
                        return vreinterpret_u16_f16(vcvt_f16_f32(v));
                    }
                    auto q = vcvtaq_s32_f32(vmulq_n_f32(v, inverse));
                    return vqmovun_s32(vqsubq_s32(q, vdupq_n_s32(codec.offset)));
                };
                for (; (u16 || codec.type == QNN_DATATYPE_FLOAT_16) && x + 8 <= l.w; x += 8) {
                    auto plane = [&](int i) { return vcombine_u16(convert(i), convert(i + 4)); };
                    auto red = plane(x);
                    auto green = color ? plane(x + l.w) : red;
                    auto blue = color ? plane(x + 2 * l.w) : red;
                    vst3q_u16(dst + 3 * (y * l.w + x), uint16x8x3_t{{red, green, blue}});
                }
            }
        }
#endif
        for (; x < l.w; x++) {
            uint32_t code = 0;
            for (int k = 0; k < l.c; k++) {
                if (k == 0 || color || norm == Norm::ImageNet) {
                    int j = color ? k * l.w + x : x;
                    float v = normalize(a[j] + (b[j] - a[j]) * f, k);
                    if (u16 && norm == Norm::Raw) {
                        code =
                            uint32_t(std::clamp(std::floor(v * inverse + .5f) - codec.offset, 0.f, 65535.f));
                    } else {
                        code = codec.encode(v);
                    }
                }
                store(dst, y * l.w + x, k, code);
            }
        }
    }
    template <int channels> void horizontal(const uint8_t *src, float *dst) const {
        int x = 0;
#ifdef __aarch64__
        for (const auto &block : blocks) {

            uint8x16x3_t planes;
            if constexpr (channels == 1) {
                planes.val[0] = vld1q_u8(src + block.base);
            } else {
                planes = vld3q_u8(src + 3 * block.base);
            }
            for (int k = 0; k < channels; k++) {
                auto source = planes.val[k];
                auto a = vmovl_u8(vqtbl1_u8(source, vld1_u8(block.a)));
                auto b = vmovl_u8(vqtbl1_u8(source, vld1_u8(block.b)));
                auto mix = [](uint16x4_t lo, uint16x4_t hi, const float *weights) {
                    auto first = vcvtq_f32_u32(vmovl_u16(lo));
                    auto diff = vcvtq_f32_s32(vreinterpretq_s32_u32(vsubl_u16(hi, lo)));
                    return vaddq_f32(first, vmulq_f32(diff, vld1q_f32(weights)));
                };
                vst1q_f32(dst + k * l.w + x, mix(vget_low_u16(a), vget_low_u16(b), block.weight));
                vst1q_f32(dst + k * l.w + x + 4, mix(vget_high_u16(a), vget_high_u16(b), block.weight + 4));
            }
            x += 8;
        }
#endif
        for (; x < l.w; x++) {
            auto t = resize.xs[x];
            for (int k = 0; k < channels; k++) {
                int a = src[channels * t.a + k], b = src[channels * t.b + k];
                dst[k * l.w + x] = a + (b - a) * t.f;
            }
        }
    }
    template <class T> void run(T *dst, const uint8_t *src, bool color) {
        bool same = l.w == resize.src.w && l.h == resize.src.h;
#pragma omp parallel
        {
            auto &rows = scratch[omp_get_thread_num()];
            int cached[2] = {-1, -1};
#pragma omp for schedule(static)
            for (int y = 0; y < l.h; y++) {
                if (same) {
                    bytes(dst, row(rows, src, y, color), y, color);
                    continue;
                }
                auto ty = resize.ys[y];
                for (int sy : {ty.a, ty.b}) {
                    int slot = sy & 1;
                    if (cached[slot] == sy) {
                        continue;
                    }
                    cached[slot] = sy;
                    auto p = row(rows, src, sy, color);
                    auto dstRow = rows.horizontal[slot].data();
                    if (color) {
                        horizontal<3>(p, dstRow);
                    } else {
                        horizontal<1>(p, dstRow);
                    }
                }
                fractional(dst, rows.horizontal[ty.a & 1].data(), rows.horizontal[ty.b & 1].data(), ty.f, y,
                           color);
            }
        }
    }
    void pack(void *dst, const uint8_t *src, bool color) {
        color = color && l.c == 3;
        switch (codec.bytes()) {
        case 1:
            return run(static_cast<uint8_t *>(dst), src, color);
        case 2:
            return run(static_cast<uint16_t *>(dst), src, color);
        case 4:
            return run(static_cast<uint32_t *>(dst), src, color);
        }
    }
};
inline float metric(float v, Calib c, int out_w, bool depth) {
    if (!std::isfinite(v) || v <= (depth ? 0.f : .5f)) {
        return 0;
    }
    return depth ? v : float(c.fx * out_w / c.w * c.baseline) / v;
}
