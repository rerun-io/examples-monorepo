#pragma once
#include "depth_stream.hpp"
#include "mailbox.hpp"
#include "net.hpp"
#include "pipeline.hpp"
#include <csignal>
#include <limits>
#include <optional>
#include <sstream>
#include <thread>

// Set by SIGINT/SIGTERM during live capture. The reader stops, the pipeline
// drains and the summary is written. A second signal uses the default action.
// Lock-free atomics are async-signal-safe and visible to the reader thread.
inline std::atomic<bool> interrupted{false};
static_assert(std::atomic<bool>::is_always_lock_free);
inline void install_stop_signals() {
    struct sigaction a{};
    a.sa_handler = [](int) { interrupted.store(true); };
    sigemptyset(&a.sa_mask);
    a.sa_flags = SA_RESETHAND;  // no SA_RESTART: blocking calls see EINTR
    sigaction(SIGINT, &a, nullptr);
    sigaction(SIGTERM, &a, nullptr);
}

// Loopback single-client X5 packet tee (serves one client at a time; reconnectable).
struct Tee {
    int listener = -1;
    int client = -1;
    size_t clients = 0;
    size_t packets = 0;

    explicit Tee(const std::string &address) {
        sockaddr_in addr = net::parse_address(address, "bad --tee-listen address");
        require(ntohl(addr.sin_addr.s_addr) >> 24 == 127, "tee requires loopback");
        listener = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        require(listener >= 0, "socket failed");
        int one = 1;
        setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        auto ptr = reinterpret_cast<sockaddr *>(&addr);
        require(bind(listener, ptr, sizeof addr) == 0 && listen(listener, 1) == 0 &&
                    fcntl(listener, F_SETFL, O_NONBLOCK) == 0,
                "tee listen failed");
    }
    ~Tee() {
        closeClient();
        if (listener >= 0) {
            close(listener);
        }
    }
    Tee(const Tee &) = delete;
    Tee &operator=(const Tee &) = delete;

    // Tee clients may come and go (k1-slam-rs first connects only to read the calibration).
    // A lost client never stops capture or inference: drop it and give the next client a
    // fresh header and calibration.
    void forward(const uint8_t head[8], const Bytes &calib, const uint8_t frameHead[25], const uint8_t *payload,
                 size_t payloadLen) {
        if (client >= 0 && peerClosed()) {
            drop();
        }
        if (client < 0) {
            client = accept(listener, nullptr, nullptr);
            if (client >= 0) {
                ++clients;
                auto deadline = now() + 1000000000LL;
                if (!net::send_all_until(client, head, 8, deadline) ||
                    !net::send_all_until(client, calib.data(), calib.size(), deadline)) {
                    drop();
                }
            }
        }
        if (client >= 0) {
            auto deadline = now() + 1000000000LL;
            if (net::send_all_until(client, frameHead, 25, deadline) &&
                net::send_all_until(client, payload, payloadLen, deadline)) {
                ++packets;
            } else {
                drop();
            }
        }
    }

  private:
    // A tee client never sends, so readable EOF or an error means it hung up.
    bool peerClosed() const {
        uint8_t byte;
        auto r = recv(client, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
        return r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
    }
    void closeClient() {
        if (client >= 0) {
            close(client);
            client = -1;
        }
    }
    void drop() {
        closeClient();
        fprintf(stderr, "warning: tee client disconnected; waiting for reconnect\n");
    }
};

// Use synchronized camera time directly, or the X5 reference's 4 ms
// transport assumption with a rolling minimum if the clocks disagree.
struct ClockMap {
    std::array<int64_t, 120> offsets;
    size_t count = 0;
    bool estimated = false;
    int64_t map(uint64_t stamp) {
        auto mono = now();
        auto lag = now(CLOCK_REALTIME) - int64_t(stamp);
        if (!count) {
            estimated = lag < -5000000 || lag > 250000000;
        }
        offsets[count++ % offsets.size()] = lag - 4000000;
        if (estimated) {
            lag -= *std::min_element(offsets.begin(), offsets.begin() + std::min(offsets.size(), count));
        }
        return mono - lag;
    }
};

inline std::string live(const Options &o, Engine &first, Engine &e) {
    install_stop_signals();
    std::optional<Tee> tee;
    if (!o.tee.empty()) {
        tee.emplace(o.tee);
    }
    net::Socket source;
    source.connect(o.x5);
    uint8_t head[8];
    auto timeout = now() + 5000000000LL;
    require(source.read(head, 8, timeout, interrupted), "X5 header timeout");
    Bytes calib(calib_size(head));
    require(source.read(calib.data(), calib.size(), timeout, interrupted), "X5 calibration timeout");
    auto c = parse_calib(calib);
    first.prepare(c, o.depth, o.norm, o.pipeline, first.prompted && o.logits);
    if (&first != &e) e.prepare(c, true, o.refineNorm, o.pipeline, o.logits);
    std::optional<k1dep::Sender> depthOut;
    if (!o.depthConnect.empty()) {
        auto l = e.tensors[2]->shape;
        require(c.fy > 0 && c.cx > 0 && c.cy > 0, "--depth-connect needs fy/cx/cy in the X5 calibration");
        depthOut.emplace(o.depthConnect, k1dep::scaled(c, l.w, l.h, o.depthMeter));
    }
    StereoPairer pairer(c);
    struct LivePair {
        Pair pair;
        int64_t camera = 0, arrival = 0;
        explicit LivePair(int size) : pair(size) {}
    };
    LivePair incoming(pairer.size), current(pairer.size);
    Stats s(o, first, e, o.duration ? size_t(o.duration) * 240 + 64 : 0);
    if (depthOut) {
        s.onDepth = [&](const float *z, size_t n, int64_t t_ns) { depthOut->submit(z, n, t_ns); };
    }
    ClockMap clock;
    Pipeline pipeline(s);
    Mailbox<LivePair> mailbox(LivePair(pairer.size), pipeline.lock, pipeline.changed);
    std::exception_ptr receiveError;
    std::atomic<bool> stop{false};
    auto start = now();
    auto end = o.duration ? start + int64_t(o.duration) * 1000000000 : std::numeric_limits<int64_t>::max();
    // With a tee client, k1-slam-rs depends on this thread forwarding every
    // packet. Never wait for a pipeline slot then: replace the unconsumed pair.
    const bool blockForSlot = o.pipeline && !tee;
    uint64_t pairIndex = 0;
    bool warnedClock = false;
    std::thread reader([&] {
        try {
            while (!stop && !interrupted && now() < end) {
                uint8_t b[25];
                if (!source.read(b, 25, end, interrupted, true)) {
                    break;
                }
                FrameHeader h(b, c);
                if (!source.read(pairer.packet.data(), h.length, end, interrupted)) {
                    break;
                }
                auto arrival = now();
                ++s.packets;
                if (tee) {
                    tee->forward(head, calib, b, pairer.packet.data(), h.length);
                }
                if (!pairer.push(h, incoming.pair)) {
                    continue;
                }
                auto camera = clock.map(incoming.pair.timestamp);
                if (clock.estimated && !warnedClock) {
                    fprintf(stderr, "warning: X5 clock is not chrony-synced; depth t_ns carries raw X5 stamps "
                                    "that will NOT match k1-slam-rs robot_time\n");
                    warnedClock = true;
                }
                ++s.received;
                if (pairIndex++ % uint64_t(o.stride)) {
                    continue;
                }
                ++s.selected;
                incoming.camera = camera;
                incoming.arrival = arrival;
                mailbox.put(incoming, blockForSlot, &stop);
            }
        } catch (...) {
            receiveError = std::current_exception();
        }
        mailbox.close();
    });
    try {
        while (true) {
            std::unique_lock<std::mutex> guard(pipeline.lock);
            pipeline.changed.wait(
                guard, [&] { return mailbox.readyLocked() || mailbox.closedLocked() || pipeline.completedLocked(); });
            if (!mailbox.readyLocked() && pipeline.completedLocked()) {
                guard.unlock();
                pipeline.drain();
                continue;
            }
            if (!mailbox.readyLocked()) {
                break;
            }
            auto begin = now();
            mailbox.takeLocked(current);
            guard.unlock();
            pipeline.changed.notify_all();
            pipeline.submit(current.pair, current.arrival, current.camera, begin);
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> guard(pipeline.lock);
            stop = true;
        }
        pipeline.changed.notify_all();
        shutdown(source.fd, SHUT_RDWR);
        reader.join();
        throw;
    }
    reader.join();
    pipeline.drain();
    if (depthOut) {
        depthOut->finish();
    }
    if (tee) {
        s.teeClients = tee->clients;
        s.teePackets = tee->packets;
    }
    s.wall = (now() - start) / 1e9;
    s.estimated = clock.estimated;
    if (receiveError) {
        std::rethrow_exception(receiveError);
    }
    std::string extra;
    if (depthOut) {
        std::ostringstream d;
        d.precision(10);
        d << R"(,"depth_meter":)" << o.depthMeter << R"(,"depth_frames_sent":)" << depthOut->sent
          << R"(,"depth_frames_dropped":)" << depthOut->dropped;
        extra = d.str();
    }
    return s.summary(extra);
}
