#pragma once
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <utility>

// One-slot "newest wins" mailbox exchanging a reusable value T between one producer
// and one consumer. May bind to an external mutex/condition_variable when the consumer
// waits on multiple wakeup sources (e.g., live capture and pipeline completion).
template <class T>
class Mailbox {
    std::mutex ownLock;
    std::condition_variable ownCv;
    std::mutex &lock;
    std::condition_variable &cv;
    T slot;
    bool full = false;
    bool closed = false;

  public:
    explicit Mailbox(T initial) : lock(ownLock), cv(ownCv), slot(std::move(initial)) {}
    Mailbox(T initial, std::mutex &m, std::condition_variable &c)
        : lock(m), cv(c), slot(std::move(initial)) {}

    std::mutex &mutex() { return lock; }
    std::condition_variable &condition() { return cv; }
    bool readyLocked() const { return full; }
    bool closedLocked() const { return closed; }

    // Swap `item` into the slot. If `blockForSlot` is true, wait until empty, closed, or cancelled.
    // Returns true if an unconsumed item was replaced.
    bool put(T &item, bool blockForSlot = false, const std::atomic<bool> *cancel = nullptr) {
        bool replaced = false;
        {
            std::unique_lock<std::mutex> guard(lock);
            if (blockForSlot) {
                cv.wait(guard, [&] { return !full || closed || (cancel && cancel->load()); });
                if (closed || (cancel && cancel->load())) {
                    return false;
                }
            }
            std::swap(slot, item);
            replaced = full;
            full = true;
        }
        cv.notify_all();
        return replaced;
    }

    // Discard an unconsumed item while holding `lock`. Returns true if one was dropped.
    bool discardLocked() {
        bool was = full;
        full = false;
        return was;
    }

    // Take the waiting item while holding `lock` (precondition: readyLocked()).
    void takeLocked(T &out) {
        std::swap(out, slot);
        full = false;
    }

    void close() {
        {
            std::lock_guard<std::mutex> guard(lock);
            closed = true;
        }
        cv.notify_all();
    }
};
