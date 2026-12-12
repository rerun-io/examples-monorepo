//! Big.LITTLE affinity and per-thread `uclamp.min` tuning on Linux ARM SoCs (e.g. RK3588).
//!
//! No system-wide governors or services are modified: `sched_setaffinity` and
//! `SYS_sched_setattr(SCHED_FLAG_UTIL_CLAMP_MIN)` apply only to the calling thread (and any
//! child threads it later spawns; set `SLAM_RS_NO_PIN=1` to opt out of pinning/uclamp while
//! keeping big.LITTLE hardware detection intact).

use std::sync::OnceLock;

/// Big/little core groups detected from `/sys/devices/system/cpu/cpu*/cpu_capacity`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CoreLayout {
    /// Every core with at least half the top capacity (e.g. RK3588 A76 cores `4..=7`).
    pub(crate) big: Vec<usize>,
    /// Lower-capacity cores (e.g. RK3588 A55 cores `0..=3`).
    pub(crate) little: Vec<usize>,
}

/// Cached big.LITTLE hardware layout, or `None` on symmetric machines and non-Linux.
///
/// Intentionally independent of `SLAM_RS_NO_PIN` so device-safety decisions (such as defaulting
/// global BA to CPU on big.LITTLE Mali SoCs) cannot be accidentally disabled by a pinning opt-out.
pub(crate) fn detect_big_little() -> Option<&'static CoreLayout> {
    static LAYOUT: OnceLock<Option<CoreLayout>> = OnceLock::new();
    LAYOUT.get_or_init(detect_big_little_uncached).as_ref()
}

/// Whether thread pinning and `uclamp.min` tuning are opted out via `SLAM_RS_NO_PIN`.
#[cfg(target_os = "linux")]
fn pinning_disabled() -> bool {
    std::env::var_os("SLAM_RS_NO_PIN").is_some_and(|v| v != "0" && !v.is_empty())
}

/// Number of big cores on a big.LITTLE machine, or `None` on symmetric hosts.
pub(crate) fn big_core_count() -> Option<usize> {
    detect_big_little().map(|layout| layout.big.len())
}

/// Number of little cores on a big.LITTLE machine, or `None` on symmetric hosts.
#[cfg(feature = "backend")]
pub(crate) fn little_core_count() -> Option<usize> {
    detect_big_little().map(|layout| layout.little.len())
}

#[cfg(target_os = "linux")]
fn detect_big_little_uncached() -> Option<CoreLayout> {
    let mut capacities = Vec::new();
    for cpu in 0..256 {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
        match std::fs::read_to_string(&path) {
            Ok(text) => capacities.push((cpu, text.trim().parse::<u32>().ok()?)),
            Err(_)
                if cpu > 0
                    && !std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{cpu}"))
                        .exists() =>
            {
                break;
            }
            Err(_) => return None,
        }
    }
    let max = capacities.iter().map(|(_, c)| *c).max()?;
    let (big_pairs, little_pairs): (Vec<_>, Vec<_>) =
        capacities.into_iter().partition(|(_, c)| 2 * *c >= max);
    let big: Vec<usize> = big_pairs.into_iter().map(|(cpu, _)| cpu).collect();
    let little: Vec<usize> = little_pairs.into_iter().map(|(cpu, _)| cpu).collect();
    (!big.is_empty() && !little.is_empty()).then_some(CoreLayout { big, little })
}

#[cfg(not(target_os = "linux"))]
fn detect_big_little_uncached() -> Option<CoreLayout> {
    None
}

#[cfg(target_os = "linux")]
fn pin_and_boost(pick: fn(&CoreLayout) -> &[usize]) {
    if !pinning_disabled()
        && let Some(layout) = detect_big_little()
    {
        pin_current_thread(pick(layout));
        set_uclamp_min(1024);
    }
}

/// Pin the calling thread to big cores and request `uclamp.min = 1024` on big.LITTLE Linux hosts.
/// Best-effort: no-ops on symmetric machines, non-Linux, `SLAM_RS_NO_PIN=1`, or kernels without uclamp.
pub(crate) fn tune_worker_thread() {
    #[cfg(target_os = "linux")]
    pin_and_boost(|layout| &layout.big);
}

/// Pin the calling thread to idle little cores (e.g. RK3588 A55 `0..=3`) with `uclamp.min = 1024`
/// for background loop-closing work so it never contends with big A76 Frontend/Estimator cores.
#[cfg(feature = "backend")]
pub(crate) fn tune_little_worker_thread() {
    #[cfg(target_os = "linux")]
    pin_and_boost(|layout| &layout.little);
}

#[cfg(target_os = "linux")]
fn pin_current_thread(cpus: &[usize]) {
    // SAFETY: zeroed cpu_set_t is valid; every cpu index is bounds-checked against CPU_SETSIZE;
    // pid 0 targets the calling thread only.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in cpus {
            if cpu < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(target_os = "linux")]
fn set_uclamp_min(min: u32) {
    #[repr(C)]
    struct SchedAttr {
        size: u32,
        sched_policy: u32,
        sched_flags: u64,
        sched_nice: i32,
        sched_priority: u32,
        sched_runtime: u64,
        sched_deadline: u64,
        sched_period: u64,
        sched_util_min: u32,
        sched_util_max: u32,
    }
    const SCHED_FLAG_KEEP_POLICY: u64 = 0x08;
    const SCHED_FLAG_KEEP_PARAMS: u64 = 0x10;
    const SCHED_FLAG_UTIL_CLAMP_MIN: u64 = 0x20;
    let attr = SchedAttr {
        size: std::mem::size_of::<SchedAttr>() as u32,
        sched_policy: 0,
        sched_flags: SCHED_FLAG_KEEP_POLICY | SCHED_FLAG_KEEP_PARAMS | SCHED_FLAG_UTIL_CLAMP_MIN,
        sched_nice: 0,
        sched_priority: 0,
        sched_runtime: 0,
        sched_deadline: 0,
        sched_period: 0,
        sched_util_min: min.min(1024),
        sched_util_max: 1024,
    };
    // SAFETY: sched_setattr(pid 0 = calling thread) only reads the fully initialized SchedAttr.
    unsafe {
        let _ = libc::syscall(
            libc::SYS_sched_setattr,
            0,
            std::ptr::addr_of!(attr),
            0u32,
        );
    }
}
