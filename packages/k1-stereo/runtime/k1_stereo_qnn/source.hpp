#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <unistd.h>
#include <vector>

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
using Bytes = std::vector<uint8_t>;
inline void require(bool condition, const char *msg) {
    if (!condition) {
        throw std::runtime_error(msg);
    }
}
inline int64_t now(clockid_t clock = CLOCK_MONOTONIC) {
    timespec t;
    clock_gettime(clock, &t);
    return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
template <class T> T field(const uint8_t *buf, int off) {
    T v;
    std::memcpy(&v, buf + off, sizeof v);
    return v;
}
struct Calib {
    int w, h;
    double fx, baseline;
    // Rectified left intrinsics. Zero when the source does not carry them.
    double fy = 0, cx = 0, cy = 0;
    int pixels() const {
        require(w > 0 && h > 0 && w <= 8192 && h <= 8192 && std::isfinite(fx) && fx > 0 &&
                    std::isfinite(baseline) && baseline > 0,
                "invalid calibration");
        return w * h;
    }
};
struct Pair {
    Bytes eye[2];
    uint64_t timestamp = 0;
    explicit Pair(int n) : eye{Bytes(n), Bytes(n)} {}
};

inline int calib_size(const uint8_t *header) {
    auto n = field<uint32_t>(header, 4);
    require(field<uint32_t>(header, 0) == 0xca11b42e && n >= 490 && n <= 65536, "bad X5 calibration header");
    return n;
}
inline Calib parse_calib(const Bytes &payload) {
    require(payload.size() >= 490, "short calibration");
    auto b = payload.data();
    Calib c{field<uint16_t>(b, 318), field<uint16_t>(b, 320), field<double>(b, 322), field<double>(b, 354),
            field<double>(b, 330),   field<double>(b, 338),   field<double>(b, 346)};
    require(!(c.w % 2 || c.h % 2) && c.pixels() <= 4096 * 2160, "invalid NV12 dimensions");
    return c;
}
struct FrameHeader {
    uint8_t channel;
    uint32_t id;
    uint64_t timestamp;
    uint32_t length;
    FrameHeader(const uint8_t *b, Calib c, bool allowLuma = false)
        : channel(b[4]), id(field<uint32_t>(b, 5)), timestamp(field<uint64_t>(b, 9)),
          length(field<uint32_t>(b, 21)) {
        uint32_t nv12 = uint32_t(c.pixels() * 3 / 2);
        uint32_t luma = uint32_t(c.pixels());
        require(field<uint32_t>(b, 0) == 0xc0ffee42 && field<uint16_t>(b, 17) == c.w &&
                    field<uint16_t>(b, 19) == c.h && (length == nv12 || (allowLuma && length == luma)),
                "invalid X5 frame");
    }
};

// Pair time exactly as k1-slam-rs x5_cam.rs computes x5_t_ns:
// left + (right - left) / 2 with signed division toward zero.
inline uint64_t pair_time(uint64_t left, uint64_t right) {
    auto l = int64_t(left), r = int64_t(right);
    return uint64_t(l + (r - l) / 2);
}
struct StereoPairer {
    struct Pending {
        uint64_t t = 0;
        Bytes data;
    };
    Pending slots[2][8];
    unsigned cursor[2] = {};
    int size;
    Bytes packet;
    explicit StereoPairer(Calib c) : size(c.pixels() * 3 / 2), packet(size) {
        for (auto &side : slots) {
            for (auto &s : side) {
                s.data.resize(size);
            }
        }
    }
    bool push(FrameHeader h, Pair &p) {
        auto ch = h.channel;
        if (ch > 1) {
            return false;
        }
        uint64_t t = h.timestamp, best = 2000001;
        Pending *match = nullptr;
        for (auto &s : slots[1 - ch]) {
            if (!s.t) {
                continue;
            }
            auto delta = t > s.t ? t - s.t : s.t - t;
            if (delta < best) {
                match = &s;
                best = delta;
            }
        }
        if (!match) {
            auto &s = slots[ch][cursor[ch]++ % 8];
            s.data.swap(packet);
            s.t = t;
            return false;
        }
        p.timestamp = ch == 0 ? pair_time(t, match->t) : pair_time(match->t, t);
        p.eye[ch].swap(packet);
        p.eye[1 - ch].swap(match->data);
        auto cutoff = std::min(t, match->t);
        match->t = 0;
        for (auto &side : slots) {
            for (auto &s : side) {
                if (s.t <= cutoff) {
                    s.t = 0;
                }
            }
        }
        return true;
    }
};

// Reads an X5 wire stream (0xca11b42e calib + 0xc0ffee42 luma or NV12 frames) from any fd
// (stdin, regular file, or connected socket) and emits matched stereo pairs.
struct X5StreamSource {
    int fd = -1;
    bool ownsFd = false;
    Calib c{};
    StereoPairer pairer;

    explicit X5StreamSource(int streamFd, bool takeOwnership = false)
        : fd(streamFd), ownsFd(takeOwnership), c(readCalib(streamFd, takeOwnership)), pairer(c) {}
    ~X5StreamSource() {
        if (ownsFd && fd >= 0) {
            close(fd);
        }
    }
    X5StreamSource(const X5StreamSource &) = delete;
    X5StreamSource &operator=(const X5StreamSource &) = delete;

    bool next(Pair &p) {
        while (true) {
            uint8_t b[25];
            size_t got = readSome(fd, b, sizeof b);
            if (got == 0) {
                return false;
            }
            require(got == sizeof b, "truncated X5 frame header");
            FrameHeader h(b, c, true);
            require(readSome(fd, pairer.packet.data(), h.length) == h.length, "truncated X5 frame payload");
            if (pairer.push(h, p)) {
                return true;
            }
        }
    }

  private:
    static size_t readSome(int streamFd, uint8_t *dst, size_t n) {
        size_t total = 0;
        while (total < n) {
            ssize_t r = ::read(streamFd, dst + total, n - total);
            if (r == 0) {
                break;
            }
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error("X5 stream read failed");
            }
            total += size_t(r);
        }
        return total;
    }
    static Calib readCalib(int streamFd, bool closeOnError) {
        try {
            uint8_t head[8];
            require(readSome(streamFd, head, sizeof head) == sizeof head, "truncated X5 calibration header");
            Bytes payload(calib_size(head));
            require(readSome(streamFd, payload.data(), payload.size()) == payload.size(), "truncated X5 calibration");
            return parse_calib(payload);
        } catch (...) {
            if (closeOnError && streamFd >= 0) {
                close(streamFd);
            }
            throw;
        }
    }
};
