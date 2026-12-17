#pragma once
// K1DEP001 depth stream (see PROTOCOL.md). All fields little-endian.
// Live --depth-connect sends uint16 codes (flags = 0); replay --depth-out writes float32 metres (flags = 1).
#include "mailbox.hpp"
#include "net.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <netinet/tcp.h>
#include <thread>

namespace k1dep {

constexpr uint16_t kMaxCode = 1023;
constexpr uint32_t kFloat32Metres = 1;  // header and frame flag: the payload is float32 metres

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
    // Serial: this runs on the live main thread while the pipeline worker's OpenMP team owns the pinned CPUs.
    for (size_t i = 0; i < n; i++) {
        out[i] = code(z[i], meter);
    }
}

struct StreamHeader {
    char magic[8] = {'K', '1', 'D', 'E', 'P', '0', '0', '1'};
    uint32_t version = 1;
    uint32_t width = 0, height = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0, baseline = 0, meter = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(StreamHeader) == 48);

struct __attribute__((packed)) FrameHeader {
    int64_t t_ns = 0;
    uint32_t index = 0;
    uint32_t flags = 0;
    uint32_t payload_len = 0;
};
static_assert(sizeof(FrameHeader) == 20);

// Scale camera intrinsics to the depth map with pixel-center alignment, as Resize samples.
inline StreamHeader scaled(const Calib &c, int width, int height, float meter) {
    double sx = double(width) / c.w, sy = double(height) / c.h;
    StreamHeader h;
    h.width = uint32_t(width);
    h.height = uint32_t(height);
    h.fx = float(c.fx * sx);
    h.fy = float(c.fy * sy);
    h.cx = float((c.cx + .5) * sx - .5);
    h.cy = float((c.cy + .5) * sy - .5);
    h.baseline = float(c.baseline);
    h.meter = meter;
    return h;
}

// Replay --depth-out: every frame in order with blocking writes, as float32 metres, so evaluation and
// tests see the exact maps. tools/depth_to_rrd.py turns the file into DepthImage frames in an .rrd.
class FileWriter {
    int fd = -1;
    uint32_t index = 0;
    void writeAll(const void *data, size_t n) {
        auto p = static_cast<const uint8_t *>(data);
        while (n) {
            ssize_t w = ::write(fd, p, n);
            if (w < 0 && errno == EINTR) {
                continue;
            }
            require(w > 0, "--depth-out write failed");
            p += w;
            n -= size_t(w);
        }
    }

  public:
    FileWriter(const std::string &path, StreamHeader header) {
        fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        require(fd >= 0, "cannot open --depth-out");
        header.meter = 1;
        header.flags = kFloat32Metres;
        writeAll(&header, sizeof header);
    }
    FileWriter(const FileWriter &) = delete;
    FileWriter &operator=(const FileWriter &) = delete;
    ~FileWriter() { close(fd); }
    void write(const float *z, size_t n, int64_t t_ns) {
        FrameHeader head{t_ns, index++, kFloat32Metres, uint32_t(n * sizeof(float))};
        writeAll(&head, sizeof head);
        writeAll(z, n * sizeof(float));
    }
};

// One producer (Stats::onDepth) and one sender thread share a single mailbox
// slot. submit() never waits for the network: a newer frame replaces an
// unsent one (drop-oldest). The sender connects in the background, retries
// after failures and sends the stream header on every connection. frame_idx
// restarts at 0 on each connection, matching its fresh header.
class Sender {
    struct DepthFrame {
        std::vector<uint16_t> codes;
        int64_t t_ns = 0;
        explicit DepthFrame(size_t n) : codes(n) {}
    };

    sockaddr_in addr;
    StreamHeader header;
    size_t pixels;
    std::thread thread;
    DepthFrame spare, sending;
    Mailbox<DepthFrame> mailbox;
    int fd = -1;
    int sendTimeoutMs;
    uint32_t index = 0;
    bool warnedConnect = false;

    void disconnect(const char *why) {
        if (fd >= 0) {
            fprintf(stderr, "warning: depth stream %s; reconnecting\n", why);
            close(fd);
            fd = -1;
        }
    }
    // Non-blocking connect bounded to 1 s; sends use per-frame absolute deadlines.
    bool connectOnce() {
        int s = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (s < 0) {
            return false;
        }
        int flags = fcntl(s, F_GETFL);
        if (flags < 0 || fcntl(s, F_SETFL, flags | O_NONBLOCK) < 0) {
            close(s);
            return false;
        }
        int rc = ::connect(s, reinterpret_cast<sockaddr *>(&addr), sizeof addr);
        if (rc && errno == EINPROGRESS) {
            pollfd p{s, POLLOUT, 0};
            int err = 0;
            socklen_t len = sizeof err;
            rc = poll(&p, 1, 1000) == 1 && !getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &len) && !err ? 0 : -1;
        }
        if (rc || fcntl(s, F_SETFL, flags) < 0) {
            close(s);
            return false;
        }
        int one = 1;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        fd = s;
        index = 0;
        if (!net::send_all(fd, reinterpret_cast<const uint8_t *>(&header), sizeof header, sendTimeoutMs)) {
            disconnect("header send failed");
            return false;
        }
        fprintf(stderr, "depth stream connected (K1DEP001 %ux%u, meter %.3f)\n", header.width, header.height,
                double(header.meter));
        warnedConnect = false;
        return true;
    }
    void run() {
        int64_t retryAt = 0;
        std::unique_lock<std::mutex> guard(mailbox.mutex());
        while (true) {
            if (fd < 0 && !mailbox.closedLocked() && now() >= retryAt) {
                guard.unlock();
                bool ok = connectOnce();
                guard.lock();
                if (!ok) {
                    if (!warnedConnect) {
                        fprintf(stderr, "warning: depth stream cannot connect; dropping frames and retrying\n");
                        warnedConnect = true;
                    }
                    retryAt = now() + 500000000;
                }
            }
            if (fd < 0) {
                // Nobody to send to: discard the waiting frame rather than send a stale one later.
                if (mailbox.discardLocked()) {
                    ++dropped;
                }
                if (mailbox.closedLocked()) {
                    return;
                }
                mailbox.condition().wait_for(guard, std::chrono::nanoseconds(std::max<int64_t>(0, retryAt - now())));
                continue;
            }
            mailbox.condition().wait(guard, [&] { return mailbox.readyLocked() || mailbox.closedLocked(); });
            if (!mailbox.readyLocked()) {
                return;  // closed with nothing pending
            }
            mailbox.takeLocked(sending);
            guard.unlock();
            auto payload = reinterpret_cast<const uint8_t *>(sending.codes.data());
            auto bytes = uint32_t(sending.codes.size() * sizeof(uint16_t));
            FrameHeader head{sending.t_ns, index, 0, bytes};
            auto deadline = now() + int64_t(sendTimeoutMs) * 1000000LL;
            bool ok = net::send_all_until(fd, reinterpret_cast<const uint8_t *>(&head), sizeof head, deadline) &&
                      net::send_all_until(fd, payload, bytes, deadline);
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

    // A frame send that fails to complete within sendTimeoutSec drops the connection.
    Sender(const std::string &address, const StreamHeader &h, int sendTimeoutSec = 2)
        : addr(net::parse_address(address, "bad --depth-connect address")), header(h),
          pixels(size_t(h.width) * h.height), spare(pixels), sending(pixels), mailbox(DepthFrame(pixels)),
          sendTimeoutMs(sendTimeoutSec * 1000) {
        require(std::isfinite(h.meter) && h.meter > 0, "invalid depth meter");
        thread = std::thread(&Sender::run, this);
    }
    ~Sender() { finish(); }
    // Quantize outside the lock, then publish. Never blocks on the network.
    void submit(const float *z, size_t n, int64_t t_ns) {
        require(n == pixels, "depth size changed");
        quantize(z, n, header.meter, spare.codes.data());
        spare.t_ns = t_ns;
        if (mailbox.put(spare)) {
            auto d = ++dropped;
            if (d == 1 || d % 100 == 0) {
                fprintf(stderr, "warning: depth stream behind, dropped %llu stale frames\n",
                        (unsigned long long)d);
            }
        }
    }
    // Send the frame still waiting (if connected), then stop. Bounded by the send deadline.
    void finish() {
        if (!thread.joinable()) {
            return;
        }
        mailbox.close();
        thread.join();
        if (fd >= 0) {
            shutdown(fd, SHUT_WR);
            close(fd);
            fd = -1;
        }
    }
};

}  // namespace k1dep
