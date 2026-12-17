#include "profile.hpp"
#include "prompt.hpp"
#include "options.hpp"
#include "pixels.hpp"
#include "depth_stream.hpp"
#include "sample_window.hpp"

#include <cassert>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <functional>
#include <thread>

static Options parse(std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto &a : args)
        argv.push_back(a.data());
    return Options(int(argv.size()), argv.data());
}
static bool rejects(std::vector<std::string> args) {
    try {
        parse(args);
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

static const std::vector<std::string> kLive{"runner", "live", "--x5", "127.0.0.1:7654", "--backend", "cpu",
                                           "--model-lib", "g.so", "--perf-profile", "none"};
static std::vector<std::string> live_args(std::vector<std::string> extra) {
    auto a = kLive;
    a.insert(a.end(), extra.begin(), extra.end());
    return a;
}

static void live_tests() {
    // k1-slam-rs x5_cam.rs: left + (right - left) / 2, signed division toward zero.
    assert(pair_time(1000, 1000) == 1000);
    assert(pair_time(1000, 1010) == 1005 && pair_time(1000, 1011) == 1005);
    assert(pair_time(1011, 1000) == 1006 && pair_time(1010, 1000) == 1005);
    uint64_t base = 1765800000123456789ULL;
    assert(pair_time(base + 1001, base) == base + 501 && pair_time(base, base + 1001) == base + 500);
    {
        // Right packet first, left later and 1001 ns ahead: the old midpoint gave base + 500.
        Calib c{4, 2, 1., .1};
        StereoPairer pairer(c);
        Pair pair(pairer.size);
        uint8_t h[25] = {};
        auto header = [&](uint8_t ch, uint64_t t) {
            uint32_t magic = 0xc0ffee42, length = 12;
            uint16_t w = 4, hh = 2;
            memcpy(h, &magic, 4);
            h[4] = ch;
            memcpy(h + 9, &t, 8);
            memcpy(h + 17, &w, 2);
            memcpy(h + 19, &hh, 2);
            memcpy(h + 21, &length, 4);
            return FrameHeader(h, c);
        };
        assert(!pairer.push(header(1, base), pair));
        assert(pairer.push(header(0, base + 1001), pair) && pair.timestamp == base + 501);
        assert(!pairer.push(header(0, base + 16666667), pair));
        assert(pairer.push(header(1, base + 16666667 + 3), pair) && pair.timestamp == base + 16666667 + 1);
    }
    puts("PASS pair time equals k1-slam-rs left + (right - left) / 2 for both arrival orders");
    auto o = parse(kLive);
    assert(o.stride == 1 && o.duration == 15);
    o = parse(live_args({"--stride", "4", "--duration", "0", "--tee-listen", "127.0.0.1:7655", "--pipeline"}));
    assert(o.stride == 4 && o.duration == 0 && o.pipeline && o.tee == "127.0.0.1:7655");
    for (auto bad : std::vector<std::vector<std::string>>{
             {"--stride", "0"}, {"--stride", "-1"}, {"--stride", "x"}, {"--duration", "86401"}})
        assert(rejects(live_args(bad)));
    assert(rejects({"runner", "replay", "--x5", "-", "--backend", "cpu", "--model-lib", "g.so", "--stride", "2"}));
    puts("PASS live --stride and --duration 0 parsing");
}

// K1DEP001 depth stream (depth_stream.hpp).
// Loopback listener on an ephemeral port. Returns fd and "127.0.0.1:port".
static int listen_loopback(std::string &address) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof a;
    assert(fd >= 0 && !bind(fd, (sockaddr *)&a, sizeof a) && !listen(fd, 1) &&
           !getsockname(fd, (sockaddr *)&a, &len));
    address = "127.0.0.1:" + std::to_string(ntohs(a.sin_port));
    return fd;
}
static Bytes read_all(int fd) {
    Bytes out;
    uint8_t buf[65536];
    ssize_t n;
    while ((n = recv(fd, buf, sizeof buf, 0)) > 0)
        out.insert(out.end(), buf, buf + n);
    return out;
}
static bool wait_for(const std::function<bool()> &pred, int timeoutMs = 5000) {
    auto deadline = now() + int64_t(timeoutMs) * 1000000LL;
    while (!pred()) {
        if (now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

static void x5_stream_source_tests() {
    auto writeAll = [](int fd, const void *buf, size_t n) {
        auto p = static_cast<const uint8_t *>(buf);
        while (n) {
            ssize_t w = ::write(fd, p, n);
            assert(w > 0);
            p += w;
            n -= size_t(w);
        }
    };
    auto makeCalibPacket = [](Calib c) {
        Bytes pkt(8 + 490, 0);
        uint32_t magic = 0xca11b42e, len = 490;
        uint16_t w = uint16_t(c.w), h = uint16_t(c.h);
        memcpy(pkt.data(), &magic, 4);
        memcpy(pkt.data() + 4, &len, 4);
        memcpy(pkt.data() + 8 + 318, &w, 2);
        memcpy(pkt.data() + 8 + 320, &h, 2);
        memcpy(pkt.data() + 8 + 322, &c.fx, 8);
        memcpy(pkt.data() + 8 + 330, &c.fy, 8);
        memcpy(pkt.data() + 8 + 338, &c.cx, 8);
        memcpy(pkt.data() + 8 + 346, &c.cy, 8);
        memcpy(pkt.data() + 8 + 354, &c.baseline, 8);
        return pkt;
    };
    auto writeFrame = [&](int fd, uint8_t ch, uint32_t id, uint64_t ts, uint16_t w, uint16_t h, const Bytes &data) {
        uint8_t hdr[25] = {};
        uint32_t magic = 0xc0ffee42, len = uint32_t(data.size());
        memcpy(hdr, &magic, 4);
        hdr[4] = ch;
        memcpy(hdr + 5, &id, 4);
        memcpy(hdr + 9, &ts, 8);
        memcpy(hdr + 17, &w, 2);
        memcpy(hdr + 19, &h, 2);
        memcpy(hdr + 21, &len, 4);
        writeAll(fd, hdr, sizeof hdr);
        writeAll(fd, data.data(), data.size());
    };
    {
        int fds[2];
        assert(pipe(fds) == 0);
        auto calib = makeCalibPacket({4, 2, 207.5, 0.07, 207.5, 2.0, 1.0});
        writeAll(fds[1], calib.data(), calib.size());
        // Pair 1: luma-only (w*h = 8 bytes); pair 2: right before left, NV12 (12 bytes).
        writeFrame(fds[1], 0, 0, 1000, 4, 2, Bytes{1, 2, 3, 4, 5, 6, 7, 8});
        writeFrame(fds[1], 1, 0, 1000, 4, 2, Bytes{8, 7, 6, 5, 4, 3, 2, 1});
        writeFrame(fds[1], 1, 1, 2000, 4, 2, Bytes{3, 3, 3, 3, 3, 3, 3, 3, 128, 128, 128, 128});
        writeFrame(fds[1], 0, 1, 2000, 4, 2, Bytes{9, 9, 9, 9, 9, 9, 9, 9, 128, 128, 128, 128});
        close(fds[1]);

        X5StreamSource src(fds[0], true);
        assert(src.c.w == 4 && src.c.h == 2 && std::abs(src.c.fx - 207.5) < 1e-4 &&
               std::abs(src.c.baseline - 0.07) < 1e-5);
        Pair p(src.pairer.size);
        assert(src.next(p) && p.timestamp == 1000 && p.eye[0][0] == 1 && p.eye[1][0] == 8);
        assert(src.next(p) && p.timestamp == 2000 && p.eye[0][0] == 9 && p.eye[1][0] == 3);
        assert(!src.next(p));
    }
    {
        int fds[2];
        assert(pipe(fds) == 0);
        writeAll(fds[1], "BAD!00000000", 12);
        close(fds[1]);
        bool threw = false;
        try {
            X5StreamSource src(fds[0], true);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        assert(threw && close(fds[0]) == -1 && errno == EBADF);
    }
    puts("PASS X5StreamSource reads calib, pairs luma and NV12 frames across arrival orders, rejects bad magic");
}

static void depth_stream_tests() {
    const uint64_t base = 1765800000123456789ULL;

    using k1dep::code;
    const float m = 125;
    assert(code(0.f, m) == 0 && code(-0.f, m) == 0 && code(-1.f, m) == 0);
    assert(code(NAN, m) == 0 && code(INFINITY, m) == 0 && code(-INFINITY, m) == 0);
    assert(code(1e-30f, m) == 1 && code(.5f / m, m) == 1 && code(.99f / m, m) == 1 && code(1.f / m, m) == 1);
    assert(code(1.5f / m, m) == 2 && code(1.49f / m, m) == 1);
    assert(code(1023.f / m, m) == 1023 && code(1023.6f / m, m) == 1023 && code(8.2f, m) == 1023);
    assert(code(1e30f, m) == 1023 && code(FLT_MAX, m) == 1023);
    assert(code(1.f, m) == 125 && code(2.5f, m) == 313 && code(1.f, 100) == 100);
    for (int k = 1; k <= 1023; k++) {
        float z = float(k) / m;
        assert(code(z, m) == k && std::abs(code(z, m) / m - z) <= .5f / m);
    }
    for (float z = .01f; z < 8.18f; z += .0037f)
        assert(std::abs(code(z, m) / m - z) <= .5f / m + 1e-6f);
    std::vector<float> zs{0, NAN, .001f, 1, 9, -2};
    std::vector<uint16_t> codes(zs.size());
    k1dep::quantize(zs.data(), zs.size(), m, codes.data());
    assert((codes == std::vector<uint16_t>{0, 0, 1, 125, 1023, 0}));
    puts("PASS K1DEP001 quantization: 0, NaN, inf, < 1/meter, > 1023/meter, round trip code/meter");

    Calib cam{544, 448, 207.543, .0698242, 207.4, 272.25, 224.75};
    auto same = k1dep::scaled(cam, 544, 448, m);
    assert(same.fx == float(207.543) && same.fy == float(207.4) && same.cx == float(272.25) &&
           same.cy == float(224.75) && same.baseline == float(.0698242));
    auto half = k1dep::scaled(cam, 272, 224, m);
    assert(half.fx == float(207.543 / 2) && half.fy == 103.7f && half.cx == float(272.75 / 2 - .5) &&
           half.cy == float(225.25 / 2 - .5));
    const auto *head = reinterpret_cast<const uint8_t *>(&same);
    assert(sizeof same == 48 && !memcmp(head, "K1DEP001", 8));
    assert(field<uint32_t>(head, 8) == 1 && field<uint32_t>(head, 12) == 544 &&
           field<uint32_t>(head, 16) == 448);
    assert(field<float>(head, 20) == same.fx && field<float>(head, 24) == same.fy &&
           field<float>(head, 28) == same.cx && field<float>(head, 32) == same.cy &&
           field<float>(head, 36) == same.baseline && field<float>(head, 40) == 125.f &&
           field<uint32_t>(head, 44) == 0);
    k1dep::FrameHeader frame{int64_t(base), 7, 0, 544 * 448 * 2};
    uint8_t expected[20] = {0x15, 0x4d, 0xbe, 0x97, 0xbe, 0x61, 0x81, 0x18, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0x70, 0x07, 0};
    const auto *fbytes = reinterpret_cast<const uint8_t *>(&frame);
    assert(sizeof frame == 20 && !memcmp(fbytes, expected, 20));
    assert(field<int64_t>(fbytes, 0) == int64_t(base) && field<uint32_t>(fbytes, 16) == 487424);
    puts("PASS K1DEP001 48-byte stream header and 20-byte frame header layout (little-endian)");

    for (auto a : {"1.2.3.4", "127.0.0.1:0", "127.0.0.1:65536", "127.0.0.1:x", "localhost:7656"}) {
        bool threw = false;
        try {
            net::parse_address(a);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        assert(threw);
    }
    {
        // Trickle reader drains 1 byte every 50 ms: net::send_all must still abort at its absolute deadline.
        std::string address;
        int server = listen_loopback(address);
        int bufSize = 4096;
        setsockopt(server, SOL_SOCKET, SO_RCVBUF, &bufSize, sizeof bufSize);
        std::atomic<bool> stopReader{false};
        std::thread trickle([&] {
            int fd = accept(server, nullptr, nullptr);
            uint8_t byte = 0;
            while (!stopReader) {
                if (recv(fd, &byte, 1, 0) <= 0) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            close(fd);
        });
        net::Socket client;
        client.connect(address);
        setsockopt(client.fd, SOL_SOCKET, SO_SNDBUF, &bufSize, sizeof bufSize);
        Bytes bulk(4 * 1024 * 1024, 0x5a);
        auto t0 = now();
        bool ok = net::send_all(client.fd, bulk.data(), bulk.size(), 300);
        auto elapsedMs = (now() - t0) / 1000000LL;
        assert(!ok && elapsedMs >= 250 && elapsedMs < 2000);
        stopReader = true;
        client.reset();
        trickle.join();
        close(server);
    }
    puts("PASS net::send_all aborts within its absolute deadline against a trickle reader");
    {
        // Receiver gets the header and every frame byte for byte, frame_idx 0.. and exact t_ns.
        std::string address;
        int server = listen_loopback(address);
        Bytes stream;
        std::thread receiver([&] {
            int fd = accept(server, nullptr, nullptr);
            stream = read_all(fd);
            close(fd);
        });
        auto k = k1dep::scaled(cam, 4, 2, m);
        std::vector<float> z{0, NAN, .004f, 1, 2, 8.184f, 100, -1};
        {
            k1dep::Sender sender(address, k);
            for (int i = 0; i < 5; i++) {
                sender.submit(z.data(), z.size(), int64_t(base) + i);
                assert(wait_for([&] { return sender.sent.load() == uint64_t(i + 1); }));
            }
            sender.finish();
            assert(sender.sent == 5 && sender.dropped == 0);
        }
        receiver.join();
        close(server);
        assert(stream.size() == 48 + 5 * (20 + 16));
        assert(!memcmp(stream.data(), &k, 48));
        const uint16_t want[] = {0, 0, 1, 125, 250, 1023, 1023, 0};
        for (int i = 0; i < 5; i++) {
            auto f = stream.data() + 48 + i * 36;
            assert(field<int64_t>(f, 0) == int64_t(base) + i && field<uint32_t>(f, 8) == uint32_t(i) &&
                   field<uint32_t>(f, 12) == 0 && field<uint32_t>(f, 16) == 16 && !memcmp(f + 20, want, 16));
        }
    }
    {
        // No receiver: every frame counts as dropped and finish() completes cleanly.
        std::string address;
        int server = listen_loopback(address);
        close(server);
        std::vector<float> z(544 * 448, 1.f);
        k1dep::Sender sender(address, k1dep::scaled(cam, 544, 448, m));
        for (int i = 0; i < 20; i++)
            sender.submit(z.data(), z.size(), i);
        sender.finish();
        assert(sender.sent == 0 && sender.dropped == 20);
    }
    {
        // Receiver accepts but never reads: the socket fills, the sender drops the stalled
        // connection at its deadline, and every submitted frame is accounted for.
        std::string address;
        int server = listen_loopback(address);
        int bytes = 4096;
        setsockopt(server, SOL_SOCKET, SO_RCVBUF, &bytes, sizeof bytes);
        std::vector<float> z(544 * 448, 2.f);
        k1dep::Sender sender(address, k1dep::scaled(cam, 544, 448, m), 1);
        for (int i = 0; i < 60; i++) {
            sender.submit(z.data(), z.size(), i);
        }
        auto t0 = now();
        sender.finish();
        assert(now() - t0 < 5000000000LL);
        assert(sender.dropped > 0 && sender.sent + sender.dropped == 60);
        printf("  stalled receiver: sent %llu, dropped %llu\n", (unsigned long long)sender.sent,
               (unsigned long long)sender.dropped);
        close(server);
    }
    puts("PASS K1DEP001 sender: exact loopback bytes, no receiver, stalled receiver never blocks submit");

    auto o = parse(kLive);
    assert(o.depthConnect.empty() && o.depthMeter == 125.f);
    o = parse(live_args({"--depth-connect", "127.0.0.1:7656", "--depth-meter", "100.5"}));
    assert(o.depthConnect == "127.0.0.1:7656" && o.depthMeter == 100.5f);
    for (auto bad : std::vector<std::vector<std::string>>{{"--depth-meter", "100"},
                                                          {"--depth-connect", "127.0.0.1:7656", "--depth-meter", "0"},
                                                          {"--depth-connect", "127.0.0.1:7656", "--depth-meter", "-3"},
                                                          {"--depth-connect", "127.0.0.1:7656", "--depth-meter", "nan"},
                                                          {"--depth-connect", "127.0.0.1:7656", "--depth-meter", "12x"},
                                                          {"--no-compress", "1"}})
        assert(rejects(live_args(bad)));
    assert(rejects({"runner", "replay", "--x5", "-", "--backend", "cpu", "--model-lib", "g.so",
                    "--depth-connect", "127.0.0.1:1"}));
    puts("PASS live --depth-connect and --depth-meter parsing");
}


static void pack(void *d, Layout l, Codec c, const Resize &r, const uint8_t *src, bool color, Norm n) {
    Packer(l, c, r, n).pack(d, src, color);
}
static void sample_window_tests() {
    SampleWindow window(4);
    for (int i = 0; i < 10; ++i) {
        window.push({0, 0, 0, double(i), 0, 0, 0, 0});
    }
    // Only the newest 4 frames (6..9) stay; the run still counts all 10.
    assert(window.total == 10 && window.ring.size() == 4);
    assert(window.percentile(&Sample::total, 1) == 9 && window.percentile(&Sample::total, .25) == 6);
    assert(window.percentile(&Sample::total, .5) == 7);
    puts("PASS sample window keeps the newest frames, bounded memory, whole-run count");
}
int main(int argc, char **argv) {
    assert(argc == 2 && "usage: test_k1_stereo_qnn X5_CAPTURE");
    x5_stream_source_tests();
    sample_window_tests();
    live_tests();
    depth_stream_tests();
    {
        Profile profile;
        for (int i = 0; i < 40; ++i)
            profile.ops.push_back({"node\"\\\n", double(i), 1});
        std::string json = profile.json();
        assert(std::count(json.begin(), json.end(), '{') == 31);
        assert(json.find(R"("identifier":"node\"\\\u000a")") != std::string::npos);
        size_t pos = 0;
        for (int i = 39; i >= 10; --i) {
            pos = json.find("\"value_us\":" + std::to_string(i) + ",", pos);
            assert(pos != std::string::npos);
        }
        puts("PASS profile JSON escaping and top 30 in descending order");
    }
    {
        std::vector<float> values(256 * 192, 0);
        for (int i = 0; i <= 100; ++i)
            values[i] = 1.f + i * .05f;
        values[101] = NAN;
        values[102] = .15f;
        values[103] = 10.f;
        Codec q{QNN_DATATYPE_UFIXED_POINT_8, 1.f / 255};
        Bytes packed(values.size());
        Prompt prompt(256, 192);
        auto range = prompt.pack(values, q, packed);
        assert(std::abs(range.low - 1.1f) < 1e-5 && std::abs(range.high - 5.9f) < 1e-5);
        assert(!packed[0] && packed[100] == 255 && !packed[101] && !packed[103]);
        for (int i = 2; i <= 98; ++i)
            assert(std::abs(range.metric(q.decode(packed[i])) - values[i]) < .01f);
        values.assign(values.size(), 3);
        assert(prompt.pack(values, q, packed).metric(.5f) == 3);
        values.assign(values.size(), 0);
        assert(prompt.pack(values, q, packed).metric(.5f) == 0);
        puts("PASS prompt p2/p98, quantized metric round trip, constant and invalid frames");
    }
    for (std::string name : {"burst", "high", "balanced", "power_saver", "invalid"}) {
        std::string args[] = {"runner",    "replay", "--x5",         "-",     "--backend",      "htp",
                              "--context", "ctx",    "--target-fps", "59.94", "--perf-profile", name};
        char *cargv[12];
        for (int i = 0; i < 12; ++i)
            cargv[i] = args[i].data();
        assert(Options(8, cargv).perf == "burst");
        try {
            Options opt(12, cargv);
            assert(name != "invalid" && opt.targetFps == 59.94);
            auto d = powerConfig(opt.perf, 17).dcvsV3Config;
            assert(d.contextId == 17 && d.setDcvsEnable && d.setBusParams && d.setCoreParams);
            assert(d.dcvsEnable == (name == "balanced" || name == "power_saver"));
            auto corner = name == "burst"      ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER
                          : name == "high"     ? DCVS_VOLTAGE_VCORNER_TURBO
                          : name == "balanced" ? DCVS_VOLTAGE_VCORNER_NOM
                                               : DCVS_VOLTAGE_VCORNER_SVS;
            assert(d.coreVoltageCornerTarget == corner && d.busVoltageCornerMax == corner);
            assert(d.powerMode == (name == "balanced" ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN
                                   : name == "power_saver"
                                       ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE
                                       : QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE));
        } catch (const std::runtime_error &) {
            assert(name == "invalid");
        }
    }
    assert(parse({"runner", "replay", "--x5", "-", "--backend", "htp", "--context", "ctx", "--perf-profile", "none"}).perf == "none");
    puts("PASS power profile parsing, DCVS modes and voltage corners, fractional FPS, no power vote");
    auto check = [](Calib c) {
        assert(c.w == 544 && c.h == 448 && std::abs(c.fx - 207.543) < .0001 &&
               std::abs(c.baseline - .069824) < .000001);
    };
    std::ifstream capture(argv[1], std::ios::binary);
    assert(capture && "cannot open X5_CAPTURE");
    auto read = [&](uint8_t *b, int n) { assert(capture.read((char *)b, n)); };
    uint8_t head[8];
    read(head, 8);
    Bytes payload(calib_size(head));
    read(payload.data(), payload.size());
    auto c = parse_calib(payload);
    check(c);
    assert(std::abs(c.fy - 207.543) < .0001 && std::abs(c.cx - 232.8936) < .0001 && std::abs(c.cy - 228.9288) < .0001);
    StereoPairer queue(c);
    Pair pair(queue.size);
    int pairs = 0;
    uint64_t last = 0;
    for (int i = 0; i < 40; i++) {
        uint8_t b[25];
        read(b, 25);
        FrameHeader h(b, c);
        if (!i) {
            assert(h.channel == 0 && h.id == 0xc2216 && h.timestamp == 0x18f14e200170cb93ULL);
        }
        read(queue.packet.data(), h.length);
        if (queue.push(h, pair)) {
            assert(pair.timestamp > last && pair.eye[0] != pair.eye[1]);
            last = pair.timestamp;
            pairs++;
        }
    }
    assert(pairs == 6 && capture.peek() == EOF);
    puts("PASS CalibPayload fy/cx/cy at 330/338/346, 40 X5 packets, 6 stereo pairs within 2 ms");
    auto red = rgb(Bytes{81, 81, 81, 81, 90, 240}.data(), 2, 2, 0, 0);
    assert(red[0] >= 254 && red[1] == 0 && red[2] == 0);
    Bytes y{0, 40, 80, 120};
    Resize resize({2, 2, 1, 1}, 3, 3);
    assert(resize.sample(y.data(), 1, 1, false)[0] == 60);
    assert(resize.sample(y.data(), 0, 0, false)[0] == 0);
    assert(resize.sample(y.data(), 2, 2, false)[0] == 120);
    puts("PASS NV12 RGB and bilinear resize");
    for (auto type : {QNN_DATATYPE_UFIXED_POINT_8, QNN_DATATYPE_UFIXED_POINT_16, QNN_DATATYPE_SFIXED_POINT_8,
                      QNN_DATATYPE_SFIXED_POINT_16, QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_32}) {
        Codec codec{type, .25f, -3};
        assert(codec.decode(codec.encode(4.25f)) == 4.25f);
    }
    Codec u8{QNN_DATATYPE_UFIXED_POINT_8, .25f, -3};
    assert(u8.encode(4.25f) == 20 && u8.encode(1000) == 255 && u8.encode(-4) == 0);
    Codec f16{QNN_DATATYPE_FLOAT_16};
    assert(f16.encode(1) == 0x3c00);
    for (bool planar : {true, false}) {
        uint32_t dims[] = {1, planar ? 3u : 2u, 2, planar ? 2u : 3u};
        Layout layout(dims, 4);
        float data[12] = {};
        pack(data, layout, {QNN_DATATYPE_FLOAT_32}, Resize({2, 2, 1, 1}, 2, 2), y.data(), false, Norm::Unit);
        assert(data[planar ? 5 : 4] == 40.f / 255 && data[planar ? 11 : 9] == 120.f / 255);
    }
    Calib camera{544, 448, 200, .07};
    assert(metric(2, camera, 272, false) == 3.5f && metric(.5, camera, 544, false) == 0 &&
           metric(2, camera, 272, true) == 2);
    puts("PASS u8/u16/i8/i16/f16/f32, NCHW/NHWC, scaled disparity and depth");
    uint32_t dims[] = {1, 2, 2, 3};
    uint8_t raw[12] = {};
    pack(raw, Layout(dims, 4), {QNN_DATATYPE_UFIXED_POINT_8}, Resize({2, 2, 1, 1}, 2, 2), y.data(), false,
         Norm::Raw);
    for (int i = 0; i < 12; i++) {
        assert(raw[i] == y[i / 3]);
    }
    float normalized[12] = {};
    pack(normalized, Layout(dims, 4), {QNN_DATATYPE_FLOAT_32}, Resize({2, 2, 1, 1}, 2, 2), y.data(), false,
         Norm::ImageNet);
    assert(std::abs(normalized[0] + 2.117904f) < 1e-5 && std::abs(normalized[2] + 1.8044444f) < 1e-5);
    Bytes nv12{81, 81, 81, 81, 90, 240};
    pack(raw, Layout(dims, 4), {QNN_DATATYPE_UFIXED_POINT_8}, Resize({2, 2, 1, 1}, 2, 2), nv12.data(), true,
         Norm::Raw);
    for (int i = 0; i < 12; i += 3) {
        assert(raw[i] >= 254 && raw[i + 1] == 0 && raw[i + 2] == 0);
    }
    puts("PASS raw255 luma replication and ImageNet channels");
    // The original scalar interpolation retains fractional pixels until encoding.
    Bytes scene(c.pixels() * 3 / 2);
    uint32_t state = 7;
    for (auto &b : scene) {
        state = 1664525 * state + 1013904223;
        b = state >> 24;
    }
    for (int w : {544, 384}) {
        int h = w == 544 ? 448 : 320;
        uint32_t shape[] = {1, unsigned(h), unsigned(w), 3};
        Resize r(c, w, h);
        for (bool color : {false, true}) {
            for (Codec codec :
                 {Codec{QNN_DATATYPE_UFIXED_POINT_8}, Codec{QNN_DATATYPE_UFIXED_POINT_16, 0.00389105f},
                  Codec{QNN_DATATYPE_FLOAT_16}, Codec{QNN_DATATYPE_FLOAT_32}}) {
                Bytes out(w * h * 3 * codec.bytes());
                Packer packer(Layout(shape, 4), codec, r, Norm::Raw);
                packer.pack(out.data(), scene.data(), color);
                for (int j = 0; j < h; j++) {
                    for (int i = 0; i < w; i++) {
                        auto ref = r.sample(scene.data(), i, j, color);
                        for (int k = 0; k < 3; k++) {
                            uint32_t actual = 0;
                            memcpy(&actual, out.data() + ((j * w + i) * 3 + k) * codec.bytes(),
                                   codec.bytes());
                            auto target = codec.encode(ref[k]);
                            if (codec.type == QNN_DATATYPE_FLOAT_16 || codec.type == QNN_DATATYPE_FLOAT_32) {
                                assert(actual == target);
                            } else {
                                assert(std::abs(int64_t(actual) - target) <= 1);
                            }
                        }
                    }
                }
            }
        }
    }
    puts("PASS scalar comparison, luma/NV12 x 544x448/384x320 x u8/u16/f16/f32");
    auto checkBytes = [&](int w, int h, Codec codec, bool color, Norm norm = Norm::Raw) {
        uint32_t shape[] = {1, unsigned(h), unsigned(w), 3};
        Resize r(c, w, h);
        Packer packer(Layout(shape, 4), codec, r, norm);
        Bytes out(3 * w * h);
        packer.pack(out.data(), scene.data(), color);
        int worst = 0;
        for (int j = 0; j < h; j++) {
            for (int i = 0; i < w; i++) {
                auto ref = r.sample(scene.data(), i, j, color);
                for (int k = 0; k < 3; k++) {
                    int actual = out[3 * (j * w + i) + k];
                    int expected = codec.encode(packer.normalize(ref[k], k));
                    if (codec.type == QNN_DATATYPE_SFIXED_POINT_8) {
                        actual = int8_t(actual);
                        expected = int8_t(expected);
                    }
                    worst = std::max(worst, std::abs(actual - expected));
                }
            }
        }
        return worst;
    };
    assert(checkBytes(544, 448, {QNN_DATATYPE_UFIXED_POINT_8, .998047f}, true) == 0);
    assert(checkBytes(544, 448, {QNN_DATATYPE_UFIXED_POINT_8, .99f, -2}, true) == 0);
    assert(checkBytes(544, 448, {QNN_DATATYPE_SFIXED_POINT_8, .03f, 4}, true, Norm::ImageNet) == 0);
    for (auto norm : {Norm::ImageNet, Norm::Unit}) {
        assert(checkBytes(544, 448, {QNN_DATATYPE_UFIXED_POINT_8, .0185f, -113}, false, norm) == 0);
        assert(checkBytes(544, 448, {QNN_DATATYPE_SFIXED_POINT_8, .0185f, 15}, false, norm) == 0);
        assert(checkBytes(544, 448, {QNN_DATATYPE_UFIXED_POINT_8, 1.f / 255}, false, norm) == 0);
    }
    puts("PASS exact native 544x448 luma RGB parity, ImageNet/unit01 x U8/S8");
    for (bool color : {false, true}) {
        assert(checkBytes(448, 352, {QNN_DATATYPE_UFIXED_POINT_8, .998055f}, color) <= 1);
        assert(checkBytes(448, 352, {QNN_DATATYPE_SFIXED_POINT_8, .998055f, 128}, color) <= 1);
        assert(checkBytes(448, 352, {QNN_DATATYPE_UFIXED_POINT_8}, color) == 0);
        assert(checkBytes(451, 353, {QNN_DATATYPE_SFIXED_POINT_8, .03f, 4}, color, Norm::ImageNet) <= 1);
        assert(checkBytes(451, 353, {QNN_DATATYPE_UFIXED_POINT_8, .004f, -5}, color, Norm::Unit) <= 1);
    }
    puts("PASS byte scalar parity, NV12 544x448 scale 0.998047 and resized luma/NV12 448x352 scale 0.998055");
}
