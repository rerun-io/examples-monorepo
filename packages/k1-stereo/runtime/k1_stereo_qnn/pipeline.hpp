#pragma once
#include "stats.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>

// Only the inference worker enters QNN. The CPU can prepare slot i+1 while
// slot i executes, then publish i+1 before finishing slot i. The next write
// to slot i happens only after finish() returns.
class Pipeline {
    Stats &stats;
    std::thread worker;
    std::condition_variable work;
    Frame active;
    std::exception_ptr failure;
    bool occupied = false, done = false, stop = false;
    int next = 0;
    bool profiled = false;

    void preprocess(const Pair &p, int slot) {
        stats.first.preprocess(p, stats.opt.color, slot);
        if (stats.bridge)
            stats.e.preprocess(p, stats.opt.color, slot);
    }
    void infer(Frame &f, bool warm = false) {
        auto start = now();
        std::optional<Profile> capture;
        if (!warm && !profiled && !stats.opt.profileJson.empty())
            capture.emplace();
        Profile *profile = capture ? &*capture : nullptr;
        if (stats.bridge) {
            auto &first = stats.first;
            first.execute(f.slot, profile);
            auto mid = now();
            first.postprocess(f.slot);
            auto &prompt = *stats.e.tensors[1];
            stats.e.ranges[f.slot] = stats.bridge->pack(first.depth, prompt.codec, prompt.data[f.slot]);
            auto ready = now();
            stats.e.execute(f.slot, profile, 2);
            f.stage1 = mid - start;
            f.bridge = ready - mid;
            f.stage2 = now() - ready;
        } else {
            stats.e.execute(f.slot, profile);
        }
        if (capture) {
            auto str = capture->json();
            save(stats.opt.profileJson, str.data(), str.size());
            profiled = true;
        }
        f.infer = now() - start;
    }
    void run(int threads) {
        // The chain decodes the coarse graph on this thread. OpenMP settings are thread-local.
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        std::unique_lock<std::mutex> guard(lock);
        while (true) {
            work.wait(guard, [&] { return stop || (occupied && !done); });
            if (stop) {
                return;
            }
            guard.unlock();
            try {
                infer(active);
            } catch (...) {
                guard.lock();
                failure = std::current_exception();
                done = true;
                changed.notify_all();
                return;
            }
            guard.lock();
            done = true;
            changed.notify_all();
        }
    }
    void exchange(const Frame *prepared) {
        std::unique_lock<std::mutex> guard(lock);
        changed.wait(guard, [&] { return !occupied || done; });
        if (failure) {
            std::rethrow_exception(failure);
        }
        auto previous = active;
        bool finish = occupied;
        occupied = prepared != nullptr;
        done = false;
        if (prepared) {
            active = *prepared;
        }
        guard.unlock();
        if (prepared) {
            work.notify_one();
        }
        if (finish) {
            stats.finish(previous);
        }
    }

  public:
    // Live capture and graph completion wake the same event loop. This keeps
    // postprocessing independent of when the next packet arrives.
    std::mutex lock;
    std::condition_variable changed;
    bool completedLocked() const { return done; }
    explicit Pipeline(Stats &s) : stats(s) {
        if (stats.opt.pipeline) {
            worker = std::thread(&Pipeline::run, this, omp_get_max_threads());
        }
    }
    ~Pipeline() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> guard(lock);
                stop = true;
            }
            work.notify_one();
            worker.join();
        }
    }
    void warmup(const Pair &p) {
        Frame f;
        preprocess(p, 0);
        infer(f, true);
        stats.e.postprocess();
    }
    void submit(const Pair &p, int64_t start, int64_t camera = 0, int64_t preStart = 0) {
        Frame f{next, start, camera};
        f.t_ns = int64_t(p.timestamp);
        preprocess(p, next);
        f.pre = now() - (preStart ? preStart : start);
        if (stats.opt.pipeline) {
            exchange(&f);
            next ^= 1;
        } else {
            infer(f);
            stats.finish(f);
        }
    }
    void pace(int64_t start, double fps) {
        const int64_t period = int64_t(1e9 / fps);
        auto remaining = [&] { return std::chrono::nanoseconds(period - (now() - start)); };
        if (stats.opt.pipeline) {
            // Finish early results immediately. If still busy at the deadline,
            // let preprocessing overlap the outstanding execution as usual.
            std::unique_lock<std::mutex> guard(lock);
            if (!changed.wait_for(guard, remaining(), [&] { return done; }))
                return;
            guard.unlock();
            drain();
        }
        std::this_thread::sleep_for(remaining());
    }
    void drain() {
        if (stats.opt.pipeline) {
            exchange(nullptr);
        }
    }
};
