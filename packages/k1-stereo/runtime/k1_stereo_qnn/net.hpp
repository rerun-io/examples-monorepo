#pragma once
#include "source.hpp"
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <fcntl.h>
#include <limits>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

namespace net {

inline sockaddr_in parse_address(const std::string &address, const char *err = "bad address") {
    auto colon = address.rfind(':');
    require(colon != address.npos, err);
    int port = 0;
    auto p = address.data() + colon + 1, end = address.data() + address.size();
    auto r = std::from_chars(p, end, port);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    require(r.ec == std::errc() && r.ptr == end && port > 0 && port <= 65535 &&
                inet_pton(AF_INET, address.substr(0, colon).c_str(), &addr.sin_addr) == 1,
            err);
    return addr;
}

// Send all `n` bytes before `deadline` (CLOCK_MONOTONIC ns). False on peer close, error, or timeout.
inline bool send_all_until(int fd, const uint8_t *p, size_t n, int64_t deadline) {
    while (n) {
        auto remNs = deadline - now();
        if (remNs <= 0) {
            return false;
        }
        auto bytes = send(fd, p, n, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (bytes > 0) {
            p += bytes;
            n -= size_t(bytes);
            continue;
        }
        if (bytes < 0 && errno == EINTR) {
            continue;
        }
        if (!(bytes < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))) {
            return false;
        }
        remNs = deadline - now();
        if (remNs <= 0) {
            return false;
        }
        int waitMs = int(std::min<int64_t>((remNs + 999999) / 1000000, std::numeric_limits<int>::max()));
        pollfd f{fd, POLLOUT, 0};
        int r = poll(&f, 1, waitMs);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0 || (f.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            return false;
        }
    }
    return true;
}

inline bool send_all(int fd, const uint8_t *p, size_t n, int timeoutMs) {
    return send_all_until(fd, p, n, now() + int64_t(timeoutMs) * 1000000LL);
}

struct Socket {
    int fd = -1;
    ~Socket() { reset(); }
    Socket() = default;
    Socket(const Socket &) = delete;
    Socket &operator=(const Socket &) = delete;

    void connect(const std::string &address) {
        sockaddr_in addr = parse_address(address, "bad X5 address");
        fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        require(fd >= 0, "socket failed");
        timeval t{5, 0};
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);
        require(::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof addr) == 0, "X5 connect failed");
    }

    // Returns false at the deadline, when `stop` is set, or (if allowed) at EOF before the first byte.
    // Two seconds without data is an error.
    bool read(uint8_t *p, size_t n, int64_t deadline, const std::atomic<bool> &stop, bool allowEOF = false) {
        auto quietSince = now();
        while (n) {
            auto t = now();
            if (stop.load(std::memory_order_relaxed) || t >= deadline) {
                return false;
            }
            pollfd f{fd, POLLIN, 0};
            auto r = poll(&f, 1, int(std::min<int64_t>(100, (deadline - t) / 1000000 + 1)));
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (!r) {
                require(now() - quietSince < 2000000000LL, "X5 read timeout or poll failure");
                continue;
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
            quietSince = now();
            p += bytes;
            n -= bytes;
        }
        return true;
    }

    void reset() {
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }
};

}  // namespace net
