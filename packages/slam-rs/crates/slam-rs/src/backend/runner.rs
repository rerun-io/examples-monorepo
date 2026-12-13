//! The back end's Realtime and Offline modes over one synchronous [`BackendWork`] step.
// Offline uses a bounded zero-drop worker (preserving determinism while overlapping loop closing);
// Realtime runs unbounded stamps and drops oldest queued loop queries past `max_queued_queries`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use super::{MapEvent, StepTiming};
use crate::config::BackendMode;
use crate::estimator::MapStamp;
use crate::types::FrameId;

pub trait BackendWork: Send + 'static {
    type View: Send + Sync + 'static;
    type Delta: Send + Sync + 'static;
    fn step(&mut self, stamp: MapStamp) -> Vec<MapEvent>;
    fn query(&mut self, keyframe: FrameId) -> Vec<MapEvent>;
    fn drop_query(&mut self, _keyframe: FrameId) {}
    fn view(&self) -> Self::View;
    fn delta(&self, since: u64) -> Self::Delta;
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackendCounters {
    pub stamps: u64,
    pub queries_run: u64,
    pub queries_dropped: u64,
    pub max_pending_stamps: u64,
    pub step: StepTiming,
    pub query: StepTiming,
    pub publish: StepTiming,
    pub pgo: StepTiming,
}

#[derive(Debug)]
pub struct BackendView<V> {
    pub view: Arc<V>,
    pub counters: BackendCounters,
}

impl<V> Clone for BackendView<V> {
    fn clone(&self) -> Self {
        Self {
            view: Arc::clone(&self.view),
            counters: self.counters,
        }
    }
}

/// The work and what is waiting for it, behind the runner's mutex.
struct State<B> {
    work: B,
    counters: BackendCounters,
    /// Keyframes whose loop query has not run yet, oldest first.
    queries: VecDeque<FrameId>,
}

impl<B: BackendWork> State<B> {
    /// Step one stamp and queue a query for each keyframe it added; past
    /// `max_queries` queued, drop the oldest.
    fn step(&mut self, stamp: MapStamp, max_queries: usize) {
        let started = std::time::Instant::now();
        let events: Vec<MapEvent> = self.work.step(stamp);
        self.counters.step.record(crate::duration_ns(started));
        self.counters.stamps += 1;
        for event in events {
            if let MapEvent::KeyframeAdded(id) = event {
                self.queries.push_back(id);
            }
        }
        while self.queries.len() > max_queries {
            if let Some(dropped) = self.queries.pop_front() {
                self.work.drop_query(dropped);
            }
            self.counters.queries_dropped += 1;
        }
    }

    /// Run the oldest queued query: `None` if none was queued, else whether
    /// it changed the work.
    fn query_one(&mut self) -> Option<bool> {
        let keyframe: FrameId = self.queries.pop_front()?;
        let started = std::time::Instant::now();
        let events: Vec<MapEvent> = self.work.query(keyframe);
        self.counters.query.record(crate::duration_ns(started));
        self.counters.queries_run += 1;
        for event in &events {
            if let MapEvent::LoopVerified {
                pgo_ns: Some(ns), ..
            } = event
            {
                self.counters.pgo.record(*ns);
            }
        }
        Some(!events.is_empty())
    }

    /// Take a view now, with the counters it goes with.
    fn view(&self) -> BackendView<B::View> {
        BackendView {
            view: Arc::new(self.work.view()),
            counters: self.counters,
        }
    }
}

// Board lock only guards copies / Arc swaps so readers never wait on a step or query.
struct Board<V, D> {
    posted: Mutex<Posted<V, D>>,
    wanted: AtomicBool,
    delta_wanted: AtomicBool,
    since: AtomicU64,
}

struct Posted<V, D> {
    latest: BackendView<V>,
    delta: Arc<D>,
    counters: BackendCounters,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(_) => panic!("the back-end thread panicked"),
    }
}

impl<V, D> Board<V, D> {
    fn post<B: BackendWork<View = V, Delta = D>>(
        &self,
        state: &mut State<B>,
        due: bool,
        force: bool,
    ) {
        let take_view: bool = force || (due && self.wanted.swap(false, Ordering::AcqRel));
        let take_delta: bool = force || (due && self.delta_wanted.swap(false, Ordering::AcqRel));
        let started = std::time::Instant::now();
        let view: Option<B::View> = take_view.then(|| state.work.view());
        let delta: Option<Arc<D>> =
            take_delta.then(|| Arc::new(state.work.delta(self.since.load(Ordering::Acquire))));
        if take_view || take_delta {
            state.counters.publish.record(crate::duration_ns(started));
        }
        let latest: Option<BackendView<V>> = view.map(|view| BackendView {
            view: Arc::new(view),
            counters: state.counters,
        });
        let mut posted = lock(&self.posted);
        posted.counters = state.counters;
        if let Some(latest) = latest {
            posted.latest = latest;
        }
        if let Some(delta) = delta {
            posted.delta = delta;
        }
    }
}

/// Stamps waiting past which a Realtime run warns, once: steps average about
/// 0.6 ms (MIPB08), so 64 waiting means the thread has fallen well behind.
const WARN_PENDING_STAMPS: u64 = 64;

enum Message {
    Stamp(MapStamp),
    /// Answer once every earlier stamp is stepped and every queued query ran.
    Flush(mpsc::SyncSender<()>),
}

// Backpressure cap for Offline mode (~30-80 MiB peak RAM without evicting keyframe images).
pub(crate) const OFFLINE_QUEUE_BOUND: usize = 32;

enum QueueSender {
    Unbounded(Sender<Message>),
    Bounded(mpsc::SyncSender<Message>),
}

impl QueueSender {
    fn send(&self, msg: Message) -> Result<(), mpsc::SendError<Message>> {
        match self {
            Self::Unbounded(tx) => tx.send(msg),
            Self::Bounded(tx) => tx.send(msg),
        }
    }
}

struct Thread<B: BackendWork> {
    sender: Option<QueueSender>,
    handle: Option<JoinHandle<()>>,
    pending: Arc<AtomicU64>,
    max_pending: u64,
    board: Arc<Board<B::View, B::Delta>>,
}

pub struct BackendRunner<B: BackendWork> {
    mode: BackendMode,
    state: Arc<Mutex<State<B>>>,
    thread: Thread<B>,
}

impl<B: BackendWork> BackendRunner<B> {
    pub fn new(work: B, mode: BackendMode, max_queued_queries: usize) -> std::io::Result<Self> {
        let state = Arc::new(Mutex::new(State {
            work,
            counters: BackendCounters::default(),
            queries: VecDeque::new(),
        }));
        let pending = Arc::new(AtomicU64::new(0));
        let (first, first_delta): (BackendView<B::View>, B::Delta) = {
            let state = lock(&state);
            (state.view(), state.work.delta(0))
        };
        let board = Arc::new(Board {
            posted: Mutex::new(Posted {
                counters: first.counters,
                latest: first,
                delta: Arc::new(first_delta),
            }),
            wanted: AtomicBool::new(false),
            delta_wanted: AtomicBool::new(false),
            since: AtomicU64::new(0),
        });
        let (sender, handle) = if mode == BackendMode::Realtime {
            let (tx, rx) = mpsc::channel::<Message>();
            let (s, p, b) = (Arc::clone(&state), Arc::clone(&pending), Arc::clone(&board));
            let h = std::thread::Builder::new()
                .name("slam-rs-backend".into())
                .spawn(move || {
                    crate::sched::tune_little_worker_thread();
                    run_realtime(&s, &b, &rx, &p, max_queued_queries)
                })?;
            (QueueSender::Unbounded(tx), h)
        } else {
            // Bounded zero-drop worker: preserves Offline determinism and bounds RAM without evicting images.
            let (tx, rx) = mpsc::sync_channel::<Message>(OFFLINE_QUEUE_BOUND);
            let s = Arc::clone(&state);
            let h = std::thread::Builder::new()
                .name("slam-rs-backend-offline".into())
                .spawn(move || {
                    crate::sched::tune_little_worker_thread();
                    run_offline(&s, &rx)
                })?;
            (QueueSender::Bounded(tx), h)
        };
        Ok(Self {
            mode,
            state,
            thread: Thread {
                sender: Some(sender),
                handle: Some(handle),
                pending,
                max_pending: 0,
                board,
            },
        })
    }

    pub fn mode(&self) -> BackendMode {
        self.mode
    }

    pub fn submit(&mut self, stamp: MapStamp) {
        if self.mode == BackendMode::Offline {
            if let Some(sender) = self.thread.sender.as_ref() {
                let _ = sender.send(Message::Stamp(stamp));
            }
            return;
        }
        let pending: u64 = self.thread.pending.fetch_add(1, Ordering::Relaxed) + 1;
        if pending > WARN_PENDING_STAMPS && self.thread.max_pending <= WARN_PENDING_STAMPS {
            log::warn!(
                "the back-end thread is {pending} map stamps behind tracking (a slow host?); stamps are never dropped, so the backlog grows until it catches up"
            );
        }
        self.thread.max_pending = self.thread.max_pending.max(pending);
        if let Some(sender) = self.thread.sender.as_ref()
            && sender.send(Message::Stamp(stamp)).is_err()
        {
            // The thread panicked; `flush` re-raises its panic.
            self.thread.pending.fetch_sub(1, Ordering::Relaxed);
        }
    }

    pub fn flush(&mut self) {
        let (ack, done) = mpsc::sync_channel::<()>(1);
        let delivered: bool = self
            .thread
            .sender
            .as_ref()
            .is_some_and(|sender| sender.send(Message::Flush(ack)).is_ok());
        if delivered && done.recv().is_ok() {
            return;
        }
        // The thread ended before it answered: it panicked.
        self.thread.sender = None;
        if let Some(handle) = self.thread.handle.take()
            && let Err(panic) = handle.join()
        {
            std::panic::resume_unwind(panic);
        }
    }

    fn flush_offline_sync(&self) {
        if self.mode == BackendMode::Offline
            && let Some(sender) = self.thread.sender.as_ref()
        {
            let (ack, done) = mpsc::sync_channel::<()>(1);
            if sender.send(Message::Flush(ack)).is_ok() {
                let _ = done.recv();
            }
        }
    }

    pub fn view(&self) -> BackendView<B::View> {
        if self.mode == BackendMode::Offline {
            self.flush_offline_sync();
            return lock(&self.state).view();
        }
        self.thread.board.wanted.store(true, Ordering::Release);
        let mut latest: BackendView<B::View> = lock(&self.thread.board.posted).latest.clone();
        latest.counters.max_pending_stamps = self.thread.max_pending;
        latest
    }

    pub fn delta(&self, since: u64) -> Arc<B::Delta> {
        if self.mode == BackendMode::Offline {
            self.flush_offline_sync();
            return Arc::new(lock(&self.state).work.delta(since));
        }
        self.thread.board.since.store(since, Ordering::Release);
        self.thread
            .board
            .delta_wanted
            .store(true, Ordering::Release);
        Arc::clone(&lock(&self.thread.board.posted).delta)
    }

    pub fn counters(&self) -> BackendCounters {
        if self.mode == BackendMode::Offline {
            self.flush_offline_sync();
            return lock(&self.state).counters;
        }
        let mut counters: BackendCounters = lock(&self.thread.board.posted).counters;
        counters.max_pending_stamps = self.thread.max_pending;
        counters
    }

    pub fn update<R>(&mut self, change: impl FnOnce(&mut B) -> R) -> R {
        self.flush();
        let mut state = lock(&self.state);
        let out: R = change(&mut state.work);
        if self.mode == BackendMode::Realtime {
            self.thread.board.post(&mut state, true, true);
        }
        out
    }

    pub fn read<R>(&self, read: impl FnOnce(&B, &BackendCounters) -> R) -> R {
        self.flush_offline_sync();
        let state = lock(&self.state);
        let mut counters: BackendCounters = state.counters;
        if self.mode == BackendMode::Realtime {
            counters.max_pending_stamps = self.thread.max_pending;
        }
        read(&state.work, &counters)
    }

    #[cfg(test)]
    pub(crate) fn stall_handle_for_test(&self) -> StallHandle<B> {
        StallHandle(Arc::clone(&self.state))
    }
}

#[cfg(test)]
pub(crate) struct StallHandle<B>(Arc<Mutex<State<B>>>);

#[cfg(test)]
impl<B> StallHandle<B> {
    pub(crate) fn stall(&self) -> impl Drop + '_ {
        lock(&self.0)
    }
}

// Exclude wall-clock timings and Realtime queue depth (`Vio`'s Debug is a determinism fingerprint).
impl<B: BackendWork + std::fmt::Debug> std::fmt::Debug for BackendRunner<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.flush_offline_sync();
        let mut out = f.debug_struct("BackendRunner");
        out.field("mode", &self.mode);
        match self.state.lock() {
            Ok(state) => out
                .field("work", &state.work)
                .field("stamps", &state.counters.stamps)
                .field("queries_run", &state.counters.queries_run)
                .field("queries_dropped", &state.counters.queries_dropped),
            Err(_) => out.field("work", &"<the back-end thread panicked>"),
        };
        out.finish()
    }
}

impl<B: BackendWork> Drop for BackendRunner<B> {
    fn drop(&mut self) {
        self.thread.sender = None;
        if let Some(handle) = self.thread.handle.take()
            && handle.join().is_err()
        {
            log::error!("the back-end thread panicked");
        }
    }
}

fn run_offline<B: BackendWork>(state: &Mutex<State<B>>, receiver: &Receiver<Message>) {
    for message in receiver {
        match message {
            Message::Stamp(stamp) => {
                let mut state = lock(state);
                state.step(stamp, usize::MAX);
                while state.query_one().is_some() {}
            }
            Message::Flush(ack) => {
                let _ = ack.send(());
            }
        }
    }
}

fn run_realtime<B: BackendWork>(
    state: &Mutex<State<B>>,
    board: &Board<B::View, B::Delta>,
    receiver: &Receiver<Message>,
    pending: &AtomicU64,
    max_queries: usize,
) {
    let query = || {
        let mut state = lock(state);
        let changed: Option<bool> = state.query_one();
        if let Some(changed) = changed {
            board.post(&mut state, changed, false);
        }
        changed.is_some()
    };
    loop {
        let message = match receiver.try_recv() {
            Ok(message) => message,
            Err(TryRecvError::Disconnected) => return,
            Err(TryRecvError::Empty) => {
                if query() {
                    continue;
                }
                match receiver.recv() {
                    Ok(message) => message,
                    Err(_) => return,
                }
            }
        };
        match message {
            Message::Stamp(stamp) => {
                let mut state = lock(state);
                state.step(stamp, max_queries);
                let waiting: u64 = pending.fetch_sub(1, Ordering::Relaxed) - 1;
                board.post(&mut state, waiting == 0, false);
            }
            Message::Flush(ack) => {
                while query() {}
                board.post(&mut lock(state), true, true);
                let _ = ack.send(());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::collections::BTreeMap;
    use std::time::Duration;

    use super::*;
    use crate::estimator::KeyframeStamp;

    /// Records what it was given; each step and query sleeps `delay`. A gate,
    /// when set, holds every step until opened.
    #[derive(Debug, Default)]
    struct Recorder {
        steps: Vec<i64>,
        queries: Vec<FrameId>,
        delay: Duration,
        gate: Option<Arc<AtomicBool>>,
    }

    impl BackendWork for Recorder {
        type View = Vec<i64>;
        /// The steps after the first `since`.
        type Delta = Vec<i64>;

        fn view(&self) -> Vec<i64> {
            self.steps.clone()
        }

        fn delta(&self, since: u64) -> Vec<i64> {
            self.steps
                .iter()
                .skip(usize::try_from(since).unwrap())
                .copied()
                .collect()
        }

        fn step(&mut self, stamp: MapStamp) -> Vec<MapEvent> {
            if let Some(gate) = &self.gate {
                while !gate.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            std::thread::sleep(self.delay);
            let MapStamp::Keyframe(stamp) = stamp else {
                return Vec::new();
            };
            self.steps.push(stamp.t_ns);
            vec![MapEvent::KeyframeAdded(stamp.t_ns)]
        }

        fn query(&mut self, keyframe: FrameId) -> Vec<MapEvent> {
            std::thread::sleep(self.delay);
            self.queries.push(keyframe);
            Vec::new()
        }
    }

    fn stamp(t_ns: i64) -> MapStamp {
        MapStamp::Keyframe(Box::new(KeyframeStamp {
            t_ns,
            keyframe_poses: BTreeMap::new(),
            landmarks: Vec::new(),
            keypoints: Vec::new(),
            images: None,
        }))
    }

    #[test]
    fn offline_steps_and_queries_every_stamp_before_submit_returns() {
        let mut runner = BackendRunner::new(Recorder::default(), BackendMode::Offline, 1).unwrap();
        for t_ns in 0..10 {
            runner.submit(stamp(t_ns));
            runner.read(|work, counters| {
                assert_eq!(work.steps.len() as i64, t_ns + 1);
                assert_eq!(work.queries.last(), Some(&t_ns));
                assert_eq!(counters.stamps as i64, t_ns + 1);
            });
        }
        runner.read(|work, counters| {
            assert_eq!(work.queries, (0..10).collect::<Vec<_>>());
            assert_eq!(counters.queries_run, 10);
            assert_eq!(counters.queries_dropped, 0);
            assert_eq!(counters.max_pending_stamps, 0);
        });
    }

    #[test]
    fn realtime_with_time_to_spare_does_what_offline_does() {
        let mut runner = BackendRunner::new(Recorder::default(), BackendMode::Realtime, 4).unwrap();
        for t_ns in 0..20 {
            runner.submit(stamp(t_ns));
            std::thread::sleep(Duration::from_millis(1));
        }
        runner.flush();
        runner.read(|work, counters| {
            assert_eq!(work.steps, (0..20).collect::<Vec<_>>());
            assert_eq!(work.queries, (0..20).collect::<Vec<_>>());
            assert_eq!(counters.stamps, 20);
            assert_eq!(counters.queries_dropped, 0);
        });
    }

    /// A step held closed while tracking submits 50 stamps: no submit waits,
    /// every stamp is stepped in order, and the queries beyond the bound are
    /// dropped (oldest first) and counted.
    #[test]
    fn a_slow_realtime_back_end_drops_old_queries_never_stamps_and_never_blocks() {
        let gate = Arc::new(AtomicBool::new(false));
        let work = Recorder {
            delay: Duration::from_millis(2),
            gate: Some(Arc::clone(&gate)),
            ..Recorder::default()
        };
        let mut runner = BackendRunner::new(work, BackendMode::Realtime, 3).unwrap();
        let started = std::time::Instant::now();
        for t_ns in 0..50 {
            runner.submit(stamp(t_ns));
        }
        // 50 steps of 2 ms each would take 100 ms; the gate holds them all.
        assert!(started.elapsed() < Duration::from_millis(50));
        gate.store(true, Ordering::Release);
        runner.flush();
        runner.read(|work, counters| {
            assert_eq!(work.steps, (0..50).collect::<Vec<_>>());
            assert_eq!(counters.stamps, 50);
            assert_eq!(counters.max_pending_stamps, 50);
            assert!(counters.queries_dropped >= 47 - 3, "{counters:?}");
            assert_eq!(counters.queries_run + counters.queries_dropped, 50);
            assert_eq!(work.queries.len() as u64, counters.queries_run);
            // What survived is the newest, in order.
            assert_eq!(work.queries.last(), Some(&49));
            assert!(work.queries.windows(2).all(|pair| pair[0] < pair[1]));
        });
    }

    /// A step held closed on the back-end thread (holding the work's lock):
    /// a view and the counters come back at once, at the last posted moment,
    /// and once the step ends and the runner is flushed the view is current.
    #[test]
    fn a_held_step_never_makes_a_view_or_the_counters_wait() {
        let gate = Arc::new(AtomicBool::new(true));
        let work = Recorder {
            gate: Some(Arc::clone(&gate)),
            ..Recorder::default()
        };
        let mut runner = BackendRunner::new(work, BackendMode::Realtime, 4).unwrap();
        let first = runner.view();
        assert!(first.view.is_empty());
        runner.submit(stamp(0));
        runner.flush();
        gate.store(false, Ordering::Release);
        runner.submit(stamp(1));
        // Wait until the thread is inside the held step: it is idle after the
        // flush, so the only one to take the work's lock now is step 1.
        let started = std::time::Instant::now();
        while runner.state.try_lock().is_ok() {
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "the step never started"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let reading = std::time::Instant::now();
        let held = runner.view();
        let counters: BackendCounters = runner.counters();
        assert!(reading.elapsed() < Duration::from_millis(50));
        assert!(runner.state.try_lock().is_err(), "the step is still held");
        assert_eq!(*held.view, vec![0]);
        assert_eq!(held.counters.stamps, 1);
        assert_eq!(counters.stamps, 1);
        gate.store(true, Ordering::Release);
        runner.flush();
        let current = runner.view();
        assert_eq!(*current.view, vec![0, 1]);
        assert_eq!(current.counters.stamps, 2);
        assert_eq!(current.counters.queries_run, 2);
        assert!(
            current.counters.publish.steps >= 2,
            "{:?}",
            current.counters
        );
    }

    /// A delta reader never waits for a held step, starts from `delta(0)`,
    /// and gets the step's changes from its own revision once the step is done.
    #[test]
    fn a_realtime_delta_never_waits_and_catches_up_after_the_held_step() {
        let gate = Arc::new(AtomicBool::new(true));
        let work = Recorder {
            gate: Some(Arc::clone(&gate)),
            ..Recorder::default()
        };
        let mut runner = BackendRunner::new(work, BackendMode::Realtime, 4).unwrap();
        assert!(runner.delta(0).is_empty(), "the delta posted at the start");
        runner.submit(stamp(0));
        runner.flush();
        assert_eq!(*runner.delta(0), vec![0], "a flush posts a current delta");
        gate.store(false, Ordering::Release);
        runner.submit(stamp(1));
        let started = std::time::Instant::now();
        while runner.state.try_lock().is_ok() {
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "the step never started"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let reading = std::time::Instant::now();
        let held = runner.delta(1);
        assert!(reading.elapsed() < Duration::from_millis(50));
        assert!(runner.state.try_lock().is_err(), "the step is still held");
        assert_eq!(
            *held,
            vec![0],
            "the newest posted delta, from the older revision: a superset"
        );
        gate.store(true, Ordering::Release);
        // The step posts a delta from the reader's revision without a flush.
        let started = std::time::Instant::now();
        while *runner.delta(1) != vec![1] {
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "no delta was posted after the step"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Realtime copies the map only when a reader asked: without a `view` call
    /// only the flush posts one.
    #[test]
    fn a_realtime_view_is_posted_only_when_a_reader_asks() {
        let mut runner = BackendRunner::new(Recorder::default(), BackendMode::Realtime, 4).unwrap();
        for t_ns in 0..5 {
            runner.submit(stamp(t_ns));
        }
        runner.flush();
        assert_eq!(runner.counters().publish.steps, 1, "the flush's post alone");
        assert_eq!(*runner.view().view, vec![0, 1, 2, 3, 4]);
        for t_ns in 5..8 {
            runner.submit(stamp(t_ns));
        }
        runner.flush();
        // At most one post for the one request, then the flush's.
        assert!((2..=3).contains(&runner.counters().publish.steps));
    }

    /// Offline takes a view on demand, never posts one, and the view's
    /// counters are the ones of that moment.
    #[test]
    fn an_offline_view_is_taken_on_demand() {
        let mut runner = BackendRunner::new(Recorder::default(), BackendMode::Offline, 1).unwrap();
        for t_ns in 0..3 {
            runner.submit(stamp(t_ns));
        }
        let view = runner.view();
        assert_eq!(*view.view, vec![0, 1, 2]);
        assert_eq!(view.counters, runner.counters());
        assert_eq!(view.counters.stamps, 3);
        assert_eq!(view.counters.publish.steps, 0);
    }

    #[test]
    fn dropping_a_realtime_runner_joins_its_thread() {
        let work = Recorder {
            delay: Duration::from_millis(1),
            ..Recorder::default()
        };
        let mut runner = BackendRunner::new(work, BackendMode::Realtime, 2).unwrap();
        for t_ns in 0..5 {
            runner.submit(stamp(t_ns));
        }
        let state = Arc::clone(&runner.state);
        drop(runner);
        // The thread stepped what it already had, then ended and let go.
        assert_eq!(Arc::strong_count(&state), 1);
        assert_eq!(lock(&state).work.steps, (0..5).collect::<Vec<_>>());
    }

    #[derive(Debug)]
    struct Panics;

    impl BackendWork for Panics {
        type View = ();
        type Delta = ();

        fn view(&self) {}

        fn delta(&self, _: u64) {}

        fn step(&mut self, _: MapStamp) -> Vec<MapEvent> {
            panic!("step failed");
        }
        fn query(&mut self, _: FrameId) -> Vec<MapEvent> {
            Vec::new()
        }
    }

    #[test]
    fn a_panic_on_the_back_end_thread_reaches_flush_and_spares_submit() {
        let mut runner = BackendRunner::new(Panics, BackendMode::Realtime, 2).unwrap();
        runner.submit(stamp(0));
        std::thread::sleep(Duration::from_millis(20));
        runner.submit(stamp(1));
        let flushed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runner.flush()));
        let message: String = flushed
            .unwrap_err()
            .downcast_ref::<&str>()
            .map(|text| (*text).to_owned())
            .unwrap_or_default();
        assert_eq!(message, "step failed");
        drop(runner);
    }

    #[test]
    fn a_stalled_offline_back_end_blocks_producer_and_preserves_every_image() {
        use std::sync::atomic::AtomicUsize;

        use kornia_image::Image;

        use crate::estimator::{ImageSlot, KeyframeImages, KeyframeStamp};
        use crate::lie::Se3;

        struct ImageRecorder {
            gate: Arc<AtomicBool>,
            received: Vec<bool>,
        }

        impl BackendWork for ImageRecorder {
            type View = Vec<bool>;
            type Delta = Vec<bool>;

            fn step(&mut self, stamp: MapStamp) -> Vec<MapEvent> {
                while !self.gate.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                if let MapStamp::Keyframe(kf) = stamp {
                    self.received
                        .push(kf.images.as_ref().and_then(ImageSlot::take).is_some());
                }
                Vec::new()
            }

            fn query(&mut self, _keyframe: FrameId) -> Vec<MapEvent> {
                Vec::new()
            }

            fn view(&self) -> Self::View {
                self.received.clone()
            }

            fn delta(&self, _since: u64) -> Self::Delta {
                self.received.clone()
            }
        }

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let gate = Arc::new(AtomicBool::new(false));
        let release_gate = ReleaseOnDrop(Arc::clone(&gate));
        let work = ImageRecorder {
            gate: Arc::clone(&gate),
            received: Vec::new(),
        };
        let mut runner = BackendRunner::new(work, BackendMode::Offline, 4).unwrap();
        let total = OFFLINE_QUEUE_BOUND + 8;
        let submitted = Arc::new(AtomicUsize::new(0));
        let submitted_bg = Arc::clone(&submitted);
        let producer = std::thread::spawn(move || {
            for i in 0..total {
                let images =
                    KeyframeImages::from_u16_images(&[
                        Image::from_size_val([4, 4].into(), 1u16).unwrap()
                    ]);
                let kf = MapStamp::Keyframe(Box::new(KeyframeStamp {
                    t_ns: i as i64,
                    keyframe_poses: BTreeMap::from([(i as i64, Se3::identity())]),
                    landmarks: Vec::new(),
                    keypoints: Vec::new(),
                    images: Some(ImageSlot::new(images)),
                }));
                runner.submit(kf);
                submitted_bg.fetch_add(1, Ordering::Release);
            }
            runner
        });

        let started = std::time::Instant::now();
        while submitted.load(Ordering::Acquire) < OFFLINE_QUEUE_BOUND {
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "producer never filled Offline queue"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(10));
        assert!(
            submitted.load(Ordering::Acquire) < total,
            "producer must block on OFFLINE_QUEUE_BOUND instead of queuing unboundedly"
        );

        drop(release_gate);
        let mut runner = producer.join().unwrap();
        runner.flush();
        runner.read(|work, counters| {
            assert_eq!(counters.stamps, total as u64);
            assert_eq!(counters.queries_dropped, 0);
            assert_eq!(work.received.len(), total);
            assert!(
                work.received.iter().all(|&has_image| has_image),
                "every Offline stamp must keep its images"
            );
        });
    }
}
