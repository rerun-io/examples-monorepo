#pragma once
// K1DEP001 live depth stream (see /home/pablo/data/k1-video/PROTOCOL.md).
// Raw little-endian uint16 codes only (flags = 0). All fields little-endian.
#include "source.hpp"
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <fcntl.h>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <time.h>
#include <unistd.h>

namespace k1dep {

constexpr size_t kStreamHeaderSize = 48, kFrameHeaderSize = 20;
constexpr uint16_t kMaxCode = 1023;

// z (metres) -> 10-bit code. Invalid or non-positive depth is 0. Positive
// depth never rounds to 0 and saturates at 1023.
inline uint16_t code(float z, float meter) {
    if (!std::isfinite(z) || z <= 0.f) {
        return 0;
    }
    float scaled = z * meter;
    if (!(scaled < float(kMaxCode))) {
        return kMaxCode;
    }
    long c = lroundf(scaled);
    return uint16_t(c < 1 ? 1 : c > kMaxCode ? kMaxCode : c);
}
inline void quantize(const float *z, size_t n, float meter, uint16_t *out) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        out[i] = code(z[i], meter);
    }
}

template <class T> void put(uint8_t *b, size_t off, T v) { std::memcpy(b + off, &v, sizeof v); }

struct Intrinsics {
    uint32_t width, height;
    float fx, fy, cx, cy, baseline, meter;
};
// Scale camera intrinsics to the depth map with pixel-center alignment, as Resize samples.
inline Intrinsics scaled(const Calib &c, int width, int height, float meter) {
    double sx = double(width) / c.w, sy = double(height) / c.h;
    return {uint32_t(width),
            uint32_t(height),
            float(c.fx * sx),
            float(c.fy * sy),
            float((c.cx + .5) * sx - .5),
            float((c.cy + .5) * sy - .5),
            float(c.baseline),
            meter};
}
inline std::array<uint8_t, kStreamHeaderSize> stream_header(const Intrinsics &k, uint32_t flags = 0) {
    std::array<uint8_t, kStreamHeaderSize> b{};
    std::memcpy(b.data(), "K1DEP001", 8);
    put<uint32_t>(b.data(), 8, 1);
    put<uint32_t>(b.data(), 12, k.width);
    put<uint32_t>(b.data(), 16, k.height);
    put<float>(b.data(), 20, k.fx);
    put<float>(b.data(), 24, k.fy);
    put<float>(b.data(), 28, k.cx);
    put<float>(b.data(), 32, k.cy);
    put<float>(b.data(), 36, k.baseline);
    put<float>(b.data(), 40, k.meter);
    put<uint32_t>(b.data(), 44, flags);
    return b;
}
inline std::array<uint8_t, kFrameHeaderSize> frame_header(int64_t t_ns, uint32_t index, uint32_t flags,
                                                         uint32_t payload_len) {
    std::array<uint8_t, kFrameHeaderSize> b{};
    put<int64_t>(b.data(), 0, t_ns);
    put<uint32_t>(b.data(), 8, index);
    put<uint32_t>(b.data(), 12, flags);
    put<uint32_t>(b.data(), 16, payload_len);
    return b;
}

inline sockaddr_in parse_address(const std::string &address) {
    auto colon = address.rfind(':');
    require(colon != address.npos, "--depth-connect expects IPv4:port");
    int port = 0;
    auto p = address.data() + colon + 1, end = address.data() + address.size();
    auto r = std::from_chars(p, end, port);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    require(r.ec == std::errc() && r.ptr == end && port > 0 && port <= 65535 &&
                inet_pton(AF_INET, address.substr(0, colon).c_str(), &addr.sin_addr) == 1,
            "bad --depth-connect address");
    return addr;
}

// One producer (Stats::finish) and one sender thread share a single mailbox
// slot. submit() never waits for the network: a newer frame replaces an
// unsent one (drop-oldest). The sender connects in the background, retries
// after failures and sends the stream header on every connection. frame_idx
// restarts at 0 on each connection, matching its fresh header.
class Sender {
    sockaddr_in addr;
    std::array<uint8_t, kStreamHeaderSize> header;
    size_t pixels;
    float meter;
    std::thread thread;
    std::mutex lock;
    std::condition_variable changed;
    std::vector<uint16_t> spare, slot, sending;  // producer, mailbox, sender
    int64_t slotTime = 0;
    bool full = false, stop = false;
    int fd = -1;
    int sendTimeoutSec;
    uint32_t index = 0;
    bool warnedConnect = false;

    static int64_t monotonic() {
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
    }
    void disconnect(const char *why) {
        if (fd >= 0) {
            fprintf(stderr, "warning: depth stream %s; reconnecting\n", why);
            close(fd);
            fd = -1;
        }
    }
    bool sendAll(const uint8_t *p, size_t n) {
        while (n) {
            auto bytes = send(fd, p, n, MSG_NOSIGNAL);
            if (bytes < 0 && errno == EINTR) {
                continue;
            }
            if (bytes <= 0) {
                return false;
            }
            p += bytes;
            n -= size_t(bytes);
        }
        return true;
    }
    // Non-blocking connect bounded to one second, then blocking sends with a timeout.
    bool connectOnce() {
        int s = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (s < 0) {
            return false;
        }
        int flags = fcntl(s, F_GETFL);
        fcntl(s, F_SETFL, flags | O_NONBLOCK);
        int rc = ::connect(s, reinterpret_cast<sockaddr *>(&addr), sizeof addr);
        if (rc && errno == EINPROGRESS) {
            pollfd p{s, POLLOUT, 0};
            int err = 0;
            socklen_t len = sizeof err;
            rc = poll(&p, 1, 1000) == 1 && !getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &len) && !err ? 0 : -1;
        }
        if (rc) {
            close(s);
            return false;
        }
        fcntl(s, F_SETFL, flags);
        timeval t{sendTimeoutSec, 0};
        setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);
        int one = 1;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        fd = s;
        index = 0;
        if (!sendAll(header.data(), header.size())) {
            disconnect("header send failed");
            return false;
        }
        fprintf(stderr, "depth stream connected (K1DEP001 %ux%u, meter %.3f)\n", field<uint32_t>(header.data(), 12),
                field<uint32_t>(header.data(), 16), double(meter));
        warnedConnect = false;
        return true;
    }
    void run() {
        int64_t retryAt = 0;
        std::unique_lock<std::mutex> guard(lock);
        while (true) {
            if (fd < 0 && !stop && monotonic() >= retryAt) {
                guard.unlock();
                bool ok = connectOnce();
                guard.lock();
                if (!ok) {
                    if (!warnedConnect) {
                        fprintf(stderr, "warning: depth stream cannot connect; dropping frames and retrying\n");
                        warnedConnect = true;
                    }
                    retryAt = monotonic() + 500000000;
                }
            }
            if (fd < 0) {
                // Nobody to send to: discard the waiting frame rather than send a stale one later.
                if (full) {
                    full = false;
                    ++dropped;
                }
                if (stop) {
                    return;
                }
                changed.wait_for(guard, std::chrono::nanoseconds(std::max<int64_t>(0, retryAt - monotonic())));
                continue;
            }
            changed.wait(guard, [&] { return full || stop; });
            if (!full) {
                return;  // stop with nothing pending
            }
            std::swap(sending, slot);
            auto t = slotTime;
            full = false;
            guard.unlock();
            auto payload = reinterpret_cast<const uint8_t *>(sending.data());
            auto bytes = uint32_t(sending.size() * sizeof(uint16_t));
            auto head = frame_header(t, index, 0, bytes);
            bool ok = sendAll(head.data(), head.size()) && sendAll(payload, bytes);
            guard.lock();
            if (ok) {
                ++index;
                ++sent;
            } else {
                ++dropped;
                disconnect("send failed or stalled");
                retryAt = 0;
            }
        }
    }

  public:
    std::atomic<uint64_t> sent{0}, dropped{0};

    // A send that makes no progress for sendTimeoutSec drops the connection.
    Sender(const std::string &address, const Intrinsics &k, int sendTimeoutSec = 2)
        : addr(parse_address(address)), header(stream_header(k, 0)), pixels(size_t(k.width) * k.height),
          meter(k.meter), spare(pixels), slot(pixels), sending(pixels), sendTimeoutSec(sendTimeoutSec) {
        require(std::isfinite(k.meter) && k.meter > 0, "invalid depth meter");
        thread = std::thread(&Sender::run, this);
    }
    ~Sender() { finish(); }
    // Quantize outside the lock, then publish. Never blocks on the network.
    void submit(const float *z, size_t n, int64_t t_ns) {
        require(n == pixels, "depth size changed");
        quantize(z, n, meter, spare.data());
        bool replaced;
        {
            std::lock_guard<std::mutex> guard(lock);
            std::swap(spare, slot);
            slotTime = t_ns;
            replaced = full;
            full = true;
        }
        changed.notify_one();
        if (replaced) {
            auto d = ++dropped;
            if (d == 1 || d % 100 == 0) {
                fprintf(stderr, "warning: depth stream behind, dropped %llu stale frames\n",
                        (unsigned long long)d);
            }
        }
    }
    // Send the frame still waiting (if connected), then stop. Bounded by the send timeout.
    void finish() {
        if (!thread.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> guard(lock);
            stop = true;
        }
        changed.notify_one();
        thread.join();
        if (fd >= 0) {
            shutdown(fd, SHUT_WR);
            close(fd);
            fd = -1;
        }
    }
};

}  // namespace k1dep
