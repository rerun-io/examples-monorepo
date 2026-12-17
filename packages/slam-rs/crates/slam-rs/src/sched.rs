//! Thread affinity, big.LITTLE capacity partitioning, `uclamp.min`, and platform thread defaults.
//!
//! Environment knobs:
//! - `SLAM_RS_RESERVED_CPUS` (for example `4,5` or `4-5`): CPUs this process must never pin to,
//!   such as cores reserved for a robot's real-time control loop.
//! - `SLAM_RS_NO_PIN=1`: disables Linux affinity pinning; `uclamp.min` boosting still applies.
//!
//! On Linux big.LITTLE ARM SoCs, [`detect_big_little`] partitions CPUs with a 75% capacity cutoff
//! and [`tune_worker_thread`] / [`tune_little_worker_thread`] pin and
//! boost threads inside the process's initial affinity mask minus [`reserved_cpus`]. On Apple
//! Silicon, thread counts read `hw.perflevel{0,1}.physicalcpu` and tuning sets Darwin QoS classes.

use std::sync::OnceLock;

/// Big and little CPU index sets on a heterogeneous Linux system, by `cpu_capacity` and cpufreq policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreLayout {
    /// One cpufreq policy of top-capacity cores (for example CPUs 6–7 on RK3588, where Cap B bins
    /// 6–7 at 1024 vs 4–5 at 1003; on Cap A all four A76s report 1024). Keeping latency-critical
    /// workers on one policy lets schedutil clock it cleanly; falls back to all top-capacity cores
    /// when `cpufreq/related_cpus` is unavailable.
    pub fastest: Vec<usize>,
    /// High-capacity ("big") CPU indices (`>= 75%` of max capacity).
    pub big: Vec<usize>,
    /// Low-capacity ("little") CPU indices (`< 75%` of max capacity).
    pub little: Vec<usize>,
}

/// Detect Linux big.LITTLE CPU clusters once per process from sysfs `cpu_capacity`.
///
/// Returns `None` on homogeneous systems and on non-Linux targets (including Darwin, which routes
/// threads via QoS rather than CPU affinity indices).
pub fn detect_big_little() -> Option<&'static CoreLayout> {
    static LAYOUT: OnceLock<Option<CoreLayout>> = OnceLock::new();
    LAYOUT.get_or_init(detect_uncached).as_ref()
}

/// Number of usable big / performance cores available to this process, if heterogeneous.
pub fn big_core_count() -> Option<usize> {
    #[cfg(target_vendor = "apple")]
    {
        darwin_perflevels().map(|(big, _)| big)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let layout = detect_big_little()?;
        let n = allowed_subset(&layout.big).len();
        (n > 0).then_some(n)
    }
}

/// Number of usable little / efficiency cores available to this process, if heterogeneous.
pub fn little_core_count() -> Option<usize> {
    #[cfg(target_vendor = "apple")]
    {
        darwin_perflevels().map(|(_, little)| little)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let layout = detect_big_little()?;
        let n = allowed_subset(&layout.little).len();
        (n > 0).then_some(n)
    }
}

/// Default worker count for the VIO estimator and frontend pool across CLI and live apps.
pub fn default_estimator_threads() -> usize {
    big_core_count().unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(2, |n| {
            #[cfg(target_os = "linux")]
            {
                // High-core homogeneous desktops scale cleanly to 6 VIO workers;
                // Apple Silicon / smaller CPUs stay capped at 4 (P-core cluster).
                if n.get() >= 12 {
                    6
                } else {
                    n.get().clamp(2, 4)
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                n.get().clamp(2, 4)
            }
        })
    })
}

/// Default worker count for global BA when the user left `gba_threads` at its 2-thread default.
pub fn default_gba_threads() -> usize {
    // On Linux big.LITTLE ARM SoCs (e.g. RK3588 with 4 big A76 cores), promote the default
    // 2-thread GBA pool to big cores without touching slow LITTLE cores; on Apple Silicon
    // E-cores contribute real offline GBA throughput (M4: 8 threads beats 4 P-cores by ~15%),
    // so keep the 2..=8 clamp.
    if !cfg!(target_vendor = "apple")
        && let Some(big) = big_core_count()
    {
        return big.max(2);
    }
    let cap = if cfg!(target_os = "linux") { 12 } else { 8 };
    std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, cap))
}

/// Default worker count for async loop closing when `LoopClosingConfig::threads` is unset.
pub fn default_loop_closing_threads() -> usize {
    // Two Apple E-cores keep loop closing off the critical path without contending with
    // live P-core tracking for shared cache bandwidth.
    let little = little_core_count().map(|n| {
        if cfg!(target_vendor = "apple") {
            n.min(2)
        } else {
            n
        }
    });
    little.unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(2, |n| (n.get() / 4).clamp(2, 4))
    })
}

#[cfg(any(not(target_vendor = "apple"), test))]
fn filter_cpus(target: &[usize], allowed: Option<&[usize]>, reserved: &[usize]) -> Vec<usize> {
    target
        .iter()
        .copied()
        .filter(|cpu| allowed.is_none_or(|mask| mask.contains(cpu)) && !reserved.contains(cpu))
        .collect()
}

#[cfg(not(target_vendor = "apple"))]
fn allowed_subset(target: &[usize]) -> Vec<usize> {
    #[cfg(target_os = "linux")]
    let allowed = initial_affinity_cpus();
    #[cfg(not(target_os = "linux"))]
    let allowed = None;
    filter_cpus(target, allowed, reserved_cpus())
}

/// One CPU list item: `4` or `0-2`.
fn parse_cpu_range(item: &str) -> Option<std::ops::RangeInclusive<usize>> {
    let (a, b) = item.split_once('-').unwrap_or((item, item));
    let (a, b): (usize, usize) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
    (a <= b).then_some(a..=b)
}

/// Parse a CPU list such as `4,5` or `0-2,6`. Malformed items are skipped with a warning.
pub fn parse_cpu_list(text: &str) -> Vec<usize> {
    let mut cpus: Vec<usize> = Vec::new();
    for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match parse_cpu_range(item) {
            Some(range) => cpus.extend(range),
            None => log::warn!("slam-rs: ignoring malformed CPU list item {item:?}"),
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

/// Strictly parse a CPU list: `4-7`, `0,2-3`, or `none`/`off`/empty (`Ok(None)`).
///
/// # Errors
///
/// Returns the trimmed input text when any item or range is malformed.
pub fn parse_cpu_list_strict(text: &str) -> Result<Option<Vec<usize>>, String> {
    let text = text.trim();
    if text.is_empty() || text == "none" || text == "off" {
        return Ok(None);
    }
    let mut cpus = Vec::new();
    for item in text.split(',') {
        cpus.extend(parse_cpu_range(item).ok_or_else(|| text.to_owned())?);
    }
    cpus.sort_unstable();
    cpus.dedup();
    Ok(Some(cpus))
}

/// CPUs excluded from pinning, parsed once per process from `SLAM_RS_RESERVED_CPUS`.
pub fn reserved_cpus() -> &'static [usize] {
    static RESERVED: OnceLock<Vec<usize>> = OnceLock::new();
    RESERVED.get_or_init(|| {
        std::env::var("SLAM_RS_RESERVED_CPUS")
            .map(|text| parse_cpu_list(&text))
            .unwrap_or_default()
    })
}

/// Pin targets: `preferred` inside `allowed` minus `reserved`, spilling to `spill` if empty.
#[cfg(any(target_os = "linux", test))]
fn pin_targets(
    preferred: &[usize],
    spill: &[usize],
    allowed: Option<&[usize]>,
    reserved: &[usize],
) -> Vec<usize> {
    let first = filter_cpus(preferred, allowed, reserved);
    if first.is_empty() {
        filter_cpus(spill, allowed, reserved)
    } else {
        first
    }
}

#[cfg(target_os = "linux")]
fn initial_affinity_cpus() -> Option<&'static [usize]> {
    static ALLOWED: OnceLock<Option<Vec<usize>>> = OnceLock::new();
    ALLOWED.get_or_init(current_affinity_cpus).as_deref()
}

#[cfg(target_os = "linux")]
fn current_affinity_cpus() -> Option<Vec<usize>> {
    // SAFETY: pid 0 queries the calling thread's affinity mask into a zeroed `cpu_set_t`.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return None;
        }
        let cpus: Vec<usize> = (0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| libc::CPU_ISSET(cpu, &set))
            .collect();
        Some(cpus)
    }
}

/// Split `(cpu, capacity)` entries into big (`>= 75%` of max) and little clusters,
/// with `fastest` narrowed to one cpufreq policy via `policy_of`.
///
/// A 50% cutoff misses heterogeneous ARM SoCs like Grace/GB10 where little A725 cores
/// report ~70% of big X925 capacity (`718..731` vs `997..1024`).
#[cfg(any(target_os = "linux", test))]
fn partition_by_capacity(
    caps: &[(usize, u32)],
    mut policy_of: impl FnMut(usize) -> Option<Vec<usize>>,
) -> Option<CoreLayout> {
    let max = caps.iter().map(|&(_, c)| c).max()?;
    let top: Vec<usize> = caps
        .iter()
        .filter(|&&(_, c)| c == max)
        .map(|&(cpu, _)| cpu)
        .collect();
    let fastest = match top.last().and_then(|&cpu| policy_of(cpu)) {
        Some(policy) => top
            .iter()
            .copied()
            .filter(|cpu| policy.contains(cpu))
            .collect(),
        None => top,
    };
    let (big, little): (Vec<_>, Vec<_>) =
        caps.iter().copied().partition(|&(_, c)| 4 * c >= 3 * max);
    let big: Vec<usize> = big.into_iter().map(|(c, _)| c).collect();
    let little: Vec<usize> = little.into_iter().map(|(c, _)| c).collect();
    (!big.is_empty() && !little.is_empty()).then_some(CoreLayout {
        fastest,
        big,
        little,
    })
}

#[cfg(target_os = "linux")]
fn detect_uncached() -> Option<CoreLayout> {
    let mut caps = Vec::new();
    for cpu in 0..256 {
        match std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity")) {
            Ok(t) => caps.push((cpu, t.trim().parse::<u32>().ok()?)),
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
    partition_by_capacity(&caps, |cpu| {
        let text = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{cpu}/cpufreq/related_cpus"
        ))
        .ok()?;
        text.split_whitespace().map(|c| c.parse().ok()).collect()
    })
}

#[cfg(target_vendor = "apple")]
fn sysctl_u32(name: &std::ffi::CStr) -> Option<usize> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut val: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    // SAFETY: `name` is NUL-terminated; `val` is writable for `size` bytes; `newp` is null (read-only).
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut val).cast::<std::ffi::c_void>(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && size == std::mem::size_of::<u32>() && val > 0).then_some(val as usize)
}

/// Apple Silicon exposes P-cores as `perflevel0` and E-cores as `perflevel1`; homogeneous Macs
/// lack `perflevel1` and return `None`. Kept separate from `CoreLayout` because Darwin routes
/// threads via QoS rather than Linux CPU affinity indices.
#[cfg(target_vendor = "apple")]
fn darwin_perflevels() -> Option<(usize, usize)> {
    static COUNTS: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    *COUNTS.get_or_init(|| {
        let big = sysctl_u32(c"hw.perflevel0.physicalcpu")?;
        let little = sysctl_u32(c"hw.perflevel1.physicalcpu")?;
        Some((big, little))
    })
}

#[cfg(not(target_os = "linux"))]
fn detect_uncached() -> Option<CoreLayout> {
    None
}

/// Pin the calling thread (and threads it spawns afterwards) to `cpus`.
///
/// No-op on non-Linux targets.
///
/// # Errors
///
/// Returns an `io::Error` if any CPU index exceeds `CPU_SETSIZE` or `sched_setaffinity` fails.
pub fn pin_current_thread(cpus: &[usize]) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: pid 0 targets the calling thread; every cpu index is bounds-checked against `CPU_SETSIZE`.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            for &cpu in cpus {
                if cpu >= libc::CPU_SETSIZE as usize {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("cpu {cpu} out of range"),
                    ));
                }
                libc::CPU_SET(cpu, &mut set);
            }
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
                return Err(std::io::Error::last_os_error());
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cpus;
    Ok(())
}

/// Pin the calling thread to the intersection of `target` and `allowed` (if any), excluding nothing else.
///
/// Returns `false` without calling `sched_setaffinity` if the intersection is empty.
#[cfg(target_os = "linux")]
pub fn pin_cpus_within(target: &[usize], allowed: Option<&[usize]>) -> bool {
    let effective = filter_cpus(target, allowed, &[]);
    if effective.is_empty() {
        log::warn!(
            "slam-rs: skipping thread pin; detected CPUs {target:?} do not intersect allowed affinity {allowed:?}"
        );
        return false;
    }
    let _ = pin_current_thread(&effective);
    true
}

/// Set the calling thread's `uclamp.min` (`0..=1024`; threads spawned afterwards inherit it).
///
/// No-op on non-Linux targets.
///
/// # Errors
///
/// Returns an `io::Error` when `sched_setattr` fails (for example kernel lacks `CONFIG_UCLAMP_TASK`
/// or permissions forbid raising `uclamp.min`).
pub fn set_uclamp_min(min: u32) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        #[derive(Default)]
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
        let attr = SchedAttr {
            size: std::mem::size_of::<SchedAttr>() as u32,
            // KEEP_POLICY (0x08) | KEEP_PARAMS (0x10) | UTIL_CLAMP_MIN (0x20)
            sched_flags: 0x38,
            sched_util_min: min.min(1024),
            sched_util_max: 1024,
            ..Default::default()
        };
        // SAFETY: pid 0 targets the calling thread; `attr` is initialized with its declared size.
        let rc =
            unsafe { libc::syscall(libc::SYS_sched_setattr, 0, std::ptr::addr_of!(attr), 0u32) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = min;
    Ok(())
}

/// Ask the scheduler to treat the calling thread as needing a big core (`uclamp.min = 1024`).
///
/// GPU-lane threads block on the device for part of every frame, so their tracked
/// utilisation stays low and EAS keeps them on little cores, where the estimator runs
/// about 3x slower (K1: 2.6 vs 0.8 ms per frame). Some kernels (Android GKI) refuse
/// this to unprivileged processes; the call then has no effect, and pinning is what
/// keeps the thread on a big core.
#[cfg(target_os = "linux")]
pub fn boost_calling_thread() {
    let _ = set_uclamp_min(1024);
}

#[cfg(target_os = "linux")]
fn pin_and_boost(
    pick: fn(&CoreLayout) -> &[usize],
    spill: fn(&CoreLayout) -> &[usize],
    boost_unpinned: bool,
) {
    let Some(layout) = detect_big_little() else {
        return;
    };
    let no_pin = std::env::var_os("SLAM_RS_NO_PIN").is_some_and(|v| v != "0" && !v.is_empty());
    if no_pin {
        if boost_unpinned {
            boost_calling_thread();
        }
        return;
    }
    // Snapshot the process's initial allowed affinity once before any thread pins itself.
    let allowed = initial_affinity_cpus();
    let targets = pin_targets(pick(layout), spill(layout), allowed, reserved_cpus());
    if pin_cpus_within(&targets, allowed) {
        boost_calling_thread();
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn set_darwin_qos(class: u32) {
    // SAFETY: `pthread_set_qos_class_self_np` is a Darwin libsystem C symbol that only sets
    // the calling thread's scheduling QoS hint (P-core vs E-core cluster selection).
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    // SAFETY: `class` is a valid Darwin `qos_class_t` constant and relative priority 0 is valid.
    unsafe {
        let _ = pthread_set_qos_class_self_np(class, 0);
    }
}

/// Tune the calling thread for latency-critical VIO / frontend / GBA work.
///
/// On Linux big.LITTLE SoCs, pins to allowed big cores (excluding [`reserved_cpus`]) unless
/// `SLAM_RS_NO_PIN` is set, and requests `uclamp.min` via [`boost_calling_thread`]. On macOS/iOS,
/// sets `QOS_CLASS_USER_INTERACTIVE`.
pub fn tune_worker_thread() {
    #[cfg(target_os = "linux")]
    pin_and_boost(|l| &l.big, |l| &l.little, true);
    // QOS_CLASS_USER_INTERACTIVE (0x21) keeps VIO/frontend/GBA on Apple Silicon P-cores.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    set_darwin_qos(0x21);
}

/// Tune the calling thread for background work (async loop closing) off the big-core critical path.
///
/// On Linux big.LITTLE SoCs, pins to allowed little cores (excluding [`reserved_cpus`]). On
/// macOS/iOS, sets `QOS_CLASS_UTILITY`.
pub fn tune_little_worker_thread() {
    // Unpinned, a boost would pull these background workers onto the big cores.
    #[cfg(target_os = "linux")]
    pin_and_boost(|l| &l.little, |l| &l.big, false);
    // QOS_CLASS_UTILITY (0x11) routes async loop closing to Apple Silicon E-cores.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    set_darwin_qos(0x11);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_by_capacity_handles_rk3588_qcs8550_gb10_and_homogeneous() {
        for (caps, want_big, want_little) in [
            (
                &[(0, 400), (1, 400), (4, 1024), (5, 1024)][..],
                &[4, 5][..],
                &[0, 1][..],
            ),
            (&[(0, 280), (3, 855), (7, 1024)][..], &[3, 7][..], &[0][..]),
            (
                &[(0, 718), (10, 731), (5, 997), (19, 1024)][..],
                &[5, 19][..],
                &[0, 10][..],
            ),
        ] {
            let Some(layout) = partition_by_capacity(caps, |_| None) else {
                panic!("expected big/little partition for {caps:?}");
            };
            assert_eq!(layout.big, want_big);
            assert_eq!(layout.little, want_little);
        }
        assert!(partition_by_capacity(&[(0, 1024), (1, 1024)], |_| None).is_none());
    }

    #[test]
    fn fastest_cores_pick_one_cpufreq_policy_on_rk3588_cap_a_and_b() {
        let policy = |cpu: usize| {
            Some(match cpu {
                0..=3 => vec![0, 1, 2, 3],
                4 | 5 => vec![4, 5],
                _ => vec![6, 7],
            })
        };
        let cap_a: Vec<(usize, u32)> = (0..8)
            .map(|cpu| (cpu, if cpu < 4 { 414 } else { 1024 }))
            .collect();
        let cap_b: Vec<(usize, u32)> = (0..8)
            .map(|cpu| (cpu, [414, 414, 414, 414, 1003, 1003, 1024, 1024][cpu]))
            .collect();
        for caps in [&cap_a, &cap_b] {
            let layout = partition_by_capacity(caps, policy);
            assert_eq!(
                layout,
                Some(CoreLayout {
                    fastest: vec![6, 7],
                    big: vec![4, 5, 6, 7],
                    little: vec![0, 1, 2, 3],
                })
            );
        }
        assert_eq!(
            partition_by_capacity(&cap_a, |_| None).map(|l| l.fastest),
            Some(vec![4, 5, 6, 7])
        );
    }

    #[test]
    fn parse_cpu_list_strict_accepts_ranges_and_rejects_bad_items() {
        assert_eq!(parse_cpu_list_strict("4-7"), Ok(Some(vec![4, 5, 6, 7])));
        assert_eq!(parse_cpu_list_strict("0,2-3,2"), Ok(Some(vec![0, 2, 3])));
        assert_eq!(parse_cpu_list_strict("none"), Ok(None));
        assert_eq!(parse_cpu_list_strict("off"), Ok(None));
        assert_eq!(parse_cpu_list_strict(""), Ok(None));
        assert!(parse_cpu_list_strict("7-4").is_err());
        assert!(parse_cpu_list_strict("a").is_err());
    }

    #[test]
    fn default_thread_counts_are_at_least_two() {
        let est = default_estimator_threads();
        assert!(est >= 2, "estimator default {est}");
        if let Some(big) = big_core_count() {
            assert_eq!(est, big);
        }
        assert!(default_gba_threads() >= 2);
        assert!(default_loop_closing_threads() >= 1);
    }

    #[test]
    fn parse_cpu_list_reads_items_and_ranges() {
        assert_eq!(parse_cpu_list("4,5"), vec![4, 5]);
        assert_eq!(parse_cpu_list(" 5 , 4-5,0-1 "), vec![0, 1, 4, 5]);
        assert_eq!(parse_cpu_list("x,3,7-6,"), vec![3]);
        assert!(parse_cpu_list("").is_empty());
    }

    #[test]
    fn pin_targets_never_include_reserved_cpus() {
        // QCS8550 (Booster K1): big = A715/A710 + X3 (3..=7), little = A510 (0..=2);
        // the robot's real-time control owns cores 4 and 5.
        let big = [3, 4, 5, 6, 7];
        let little = [0, 1, 2];
        let reserved = [4, 5];
        assert_eq!(pin_targets(&big, &little, None, &reserved), vec![3, 6, 7]);
        // An allowed mask that still contains the reserved cores does not bring them back.
        let mask = [0, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(
            pin_targets(&big, &little, Some(&mask), &reserved),
            vec![3, 6, 7]
        );
        // With no usable big core left, the thread spills to the little cluster, never to 4-5.
        assert_eq!(
            pin_targets(&[4, 5], &little, Some(&mask), &reserved),
            vec![0, 1, 2]
        );
        assert!(pin_targets(&[4, 5], &[5], Some(&mask), &reserved).is_empty());
        // Little workers stay off the reserved cores too.
        assert_eq!(
            pin_targets(&little, &big, Some(&[0, 3, 4]), &reserved),
            vec![0]
        );
        assert_eq!(
            pin_targets(&[1, 2], &big, Some(&[0, 3, 4]), &reserved),
            vec![3]
        );
        assert_eq!(
            pin_targets(&big, &little, Some(&[0, 3, 7]), &[]),
            vec![3, 7]
        );
    }

    #[test]
    fn filter_cpus_preserves_order_and_handles_disjoint() {
        assert_eq!(
            filter_cpus(&[4, 5, 6, 7], Some(&[2, 4, 6]), &[]),
            vec![4, 6]
        );
        assert!(filter_cpus(&[4, 5, 6, 7], Some(&[0, 1, 2, 3]), &[]).is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pin_respects_restricted_affinity_mask() {
        let handle = std::thread::spawn(|| {
            let Some(initial) = current_affinity_cpus() else {
                return;
            };
            let c0 = initial[0];
            // SAFETY: pid 0 targets only this spawned thread; `c0` came from `sched_getaffinity`.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut set);
                libc::CPU_SET(c0, &mut set);
                assert_eq!(
                    libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set),
                    0
                );
            }
            let restricted = current_affinity_cpus().unwrap_or_default();
            assert_eq!(restricted, vec![c0]);

            assert!(pin_cpus_within(&initial, Some(&restricted)));
            assert_eq!(current_affinity_cpus().unwrap_or_default(), restricted);

            let forbidden = initial.iter().copied().find(|&c| c != c0).unwrap_or(c0 + 1);
            assert!(!pin_cpus_within(&[forbidden], Some(&restricted)));
            assert_eq!(current_affinity_cpus().unwrap_or_default(), restricted);

            let child_cpus = std::thread::spawn(move || {
                let child_allowed = current_affinity_cpus().unwrap_or_default();
                let _ = pin_cpus_within(&initial, Some(&child_allowed));
                current_affinity_cpus().unwrap_or_default()
            })
            .join();
            assert_eq!(child_cpus.ok(), Some(restricted));
        });
        assert!(handle.join().is_ok());
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn darwin_perflevel_detection_matches_hardware() {
        assert!(
            detect_big_little().is_none(),
            "Darwin must not populate Linux CoreLayout with synthetic CPU indices"
        );
        let total = std::thread::available_parallelism().map_or(1, usize::from);
        if sysctl_u32(c"hw.perflevel1.physicalcpu").is_some() {
            let Some(big) = big_core_count() else {
                panic!("Apple Silicon reports P-cores");
            };
            assert!(big >= 1 && big < total, "big={big}, total={total}");
            #[cfg(feature = "backend")]
            {
                let Some(little) = little_core_count() else {
                    panic!("Apple Silicon reports E-cores");
                };
                assert!(little >= 1 && big + little <= total);
            }
        }
    }
}
