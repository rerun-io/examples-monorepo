#pragma once
#include "pipeline.hpp"
#include <arpa/inet.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <poll.h>
#include <thread>

struct Socket {
    int fd = -1;
    ~Socket() {
        if (fd >= 0) {
            close(fd);
        }
    }
    void open(const std::string &address, bool listener = false) {
        auto colon = address.find(':');
        require(colon != address.npos, "expected IPv4:port");
        int port = integer(address.substr(colon + 1));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        require(port && port <= 65535 &&
                    inet_pton(AF_INET, address.substr(0, colon).c_str(), &addr.sin_addr) == 1,
                "bad address");
        fd = socket(AF_INET, SOCK_STREAM, 0);
        require(fd >= 0, "socket failed");
        auto ptr = reinterpret_cast<sockaddr *>(&addr);
        if (listener) {
            require(ntohl(addr.sin_addr.s_addr) >> 24 == 127, "tee requires loopback");
            int one = 1;
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
            require(bind(fd, ptr, sizeof addr) == 0 && listen(fd, 1) == 0 &&
                        fcntl(fd, F_SETFL, O_NONBLOCK) == 0,
                    "tee listen failed");
        } else {
            timeval t{5, 0};
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);
            require(connect(fd, ptr, sizeof addr) == 0, "X5 connect failed");
        }
    }
    bool read(uint8_t *p, size_t n, int64_t deadline, bool allowEOF = false) {
        while (n) {
            auto remaining = deadline - now();
            if (remaining <= 0) {
                return false;
            }
            pollfd f{fd, POLLIN, 0};
            auto r = poll(&f, 1, int(std::min<int64_t>(2000, remaining / 1000000 + 1)));
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (!r && now() >= deadline) {
                return false;
            }
            require(r > 0, "X5 read timeout or poll failure");
            auto bytes = recv(fd, p, n, 0);
            if (bytes < 0 && errno == EINTR) {
                continue;
            }
            if (!bytes && allowEOF) {
                return false;
            }
            require(bytes > 0, "X5 stream truncated");
            allowEOF = false;
            p += bytes;
            n -= bytes;
        }
        return true;
    }
    void sendAll(const uint8_t *p, size_t n) {
        while (n) {
            auto bytes = send(fd, p, n, MSG_NOSIGNAL);
            if (bytes < 0 && errno == EINTR) {
                continue;
            }
            require(bytes > 0, "tee disconnected or stalled");
            p += bytes;
            n -= bytes;
        }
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
    Socket source, listener, tee;
    if (!o.tee.empty()) {
        listener.open(o.tee, true);
    }
    source.open(o.x5);
    uint8_t head[8];
    auto timeout = now() + 5000000000LL;
    require(source.read(head, 8, timeout), "X5 header timeout");
    Bytes calib(calib_size(head));
    require(source.read(calib.data(), calib.size(), timeout), "X5 calibration timeout");
    auto c = parse_calib(calib);
    first.prepare(c, o.depth, o.norm, o.pipeline, first.prompted && o.logits);
    if (&first != &e) e.prepare(c, true, o.refineNorm, o.pipeline, o.logits);
    StereoPairer pairer(c);
    Pair incoming(pairer.size), pending(pairer.size), current(pairer.size);
    Stats s(o, first, e, o.duration * 240 + 64);
    ClockMap clock;
    Pipeline pipeline(s);
    auto &lock = pipeline.lock;
    auto &signal = pipeline.changed;
    bool ready = false, finished = false;
    int64_t pendingTime = 0, pendingArrival = 0;
    std::exception_ptr receiveError;
    std::atomic<bool> stop{false};
    auto start = now(), end = start + int64_t(o.duration) * 1000000000;
    std::thread reader([&] {
        try {
            while (!stop && now() < end) {
                uint8_t b[25];
                if (!source.read(b, 25, end, true)) {
                    break;
                }
                FrameHeader h(b, c);
                if (!source.read(pairer.packet.data(), h.length, end)) {
                    break;
                }
                auto arrival = now();
                if (listener.fd >= 0 && tee.fd < 0) {
                    tee.fd = accept(listener.fd, nullptr, nullptr);
                    if (tee.fd >= 0) {
                        timeval t{1, 0};
                        setsockopt(tee.fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);
                        tee.sendAll(head, 8);
                        tee.sendAll(calib.data(), calib.size());
                    }
                }
                if (tee.fd >= 0) {
                    tee.sendAll(b, 25);
                    tee.sendAll(pairer.packet.data(), h.length);
                }
                if (!pairer.push(h, incoming)) {
                    continue;
                }
                auto camera = clock.map(incoming.timestamp);
                ++s.received;
                {
                    std::unique_lock<std::mutex> guard(lock);
                    if (o.pipeline) {
                        signal.wait(guard, [&] { return !ready || stop; });
                        if (stop) {
                            break;
                        }
                    }
                    pendingArrival = arrival;
                    std::swap(pending, incoming);
                    pendingTime = camera;
                    ready = true;
                }
                signal.notify_all();
            }
        } catch (...) {
            receiveError = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> guard(lock);
            finished = true;
        }
        signal.notify_all();
    });
    try {
        while (true) {
            std::unique_lock<std::mutex> guard(lock);
            signal.wait(guard, [&] { return ready || finished || pipeline.completedLocked(); });
            if (!ready && pipeline.completedLocked()) {
                guard.unlock();
                pipeline.drain();
                continue;
            }
            if (!ready) {
                break;
            }
            auto begin = now();
            std::swap(current, pending);
            auto camera = pendingTime;
            auto arrival = pendingArrival;
            ready = false;
            guard.unlock();
            signal.notify_all();
            pipeline.submit(current, arrival, camera, begin);
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> guard(lock);
            stop = true;
        }
        signal.notify_all();
        shutdown(source.fd, SHUT_RDWR);
        reader.join();
        throw;
    }
    reader.join();
    pipeline.drain();
    s.wall = (now() - start) / 1e9;
    s.estimated = clock.estimated;
    if (receiveError) {
        std::rethrow_exception(receiveError);
    }
    return s.summary();
}
