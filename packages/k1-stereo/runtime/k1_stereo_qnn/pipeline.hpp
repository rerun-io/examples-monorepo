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

    void infer(Frame &f) {
        auto start = now();
        stats.e.execute(f.slot);
        f.infer = now() - start;
    }
    void run() {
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
            worker = std::thread(&Pipeline::run, this);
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
    void submit(const Pair &p, int64_t start, int64_t camera = 0, int64_t preStart = 0) {
        Frame f{next, start, camera};
        stats.e.preprocess(p, stats.opt.color, next);
        f.pre = now() - (preStart ? preStart : start);
        if (stats.opt.pipeline) {
            exchange(&f);
            next ^= 1;
        } else {
            infer(f);
            stats.finish(f);
        }
    }
    void drain() {
        if (stats.opt.pipeline) {
            exchange(nullptr);
        }
    }
};
