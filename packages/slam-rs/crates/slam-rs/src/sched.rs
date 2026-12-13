//! Big.LITTLE thread affinity and `uclamp.min` on Linux ARM SoCs (`SLAM_RS_NO_PIN=1` opts out).

use std::sync::OnceLock;

pub(crate) struct CoreLayout {
    pub(crate) big: Vec<usize>,
    #[cfg_attr(not(feature = "backend"), allow(dead_code))]
    pub(crate) little: Vec<usize>,
}

pub(crate) fn detect_big_little() -> Option<&'static CoreLayout> {
    static LAYOUT: OnceLock<Option<CoreLayout>> = OnceLock::new();
    LAYOUT.get_or_init(detect_uncached).as_ref()
}

pub(crate) fn big_core_count() -> Option<usize> {
    let layout = detect_big_little()?;
    let n = allowed_subset(&layout.big).len();
    (n > 0).then_some(n)
}

#[cfg(feature = "backend")]
pub(crate) fn little_core_count() -> Option<usize> {
    let layout = detect_big_little()?;
    let n = allowed_subset(&layout.little).len();
    (n > 0).then_some(n)
}

#[cfg(any(target_os = "linux", test))]
fn intersect_cpus(target: &[usize], allowed: &[usize]) -> Vec<usize> {
    target
        .iter()
        .copied()
        .filter(|cpu| allowed.contains(cpu))
        .collect()
}

fn allowed_subset(target: &[usize]) -> Vec<usize> {
    #[cfg(target_os = "linux")]
    if let Some(allowed) = initial_affinity_cpus() {
        return intersect_cpus(target, allowed);
    }
    target.to_vec()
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

/// Split `(cpu, capacity)` entries into big (`>= 75%` of max) and little clusters.
/// A 50% cutoff misses heterogeneous ARM SoCs like Grace/GB10 where little A725 cores
/// report ~70% of big X925 capacity (`718..731` vs `997..1024`).
#[cfg(any(target_os = "linux", test))]
fn partition_by_capacity(caps: &[(usize, u32)]) -> Option<CoreLayout> {
    let max = caps.iter().map(|&(_, c)| c).max()?;
    let (big, little): (Vec<_>, Vec<_>) =
        caps.iter().copied().partition(|&(_, c)| 4 * c >= 3 * max);
    let big: Vec<usize> = big.into_iter().map(|(c, _)| c).collect();
    let little: Vec<usize> = little.into_iter().map(|(c, _)| c).collect();
    (!big.is_empty() && !little.is_empty()).then_some(CoreLayout { big, little })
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
    partition_by_capacity(&caps)
}

#[cfg(not(target_os = "linux"))]
fn detect_uncached() -> Option<CoreLayout> {
    None
}

#[cfg(target_os = "linux")]
fn pin_cpus_within(target: &[usize], allowed: Option<&[usize]>) -> bool {
    let effective: Vec<usize> = match allowed {
        Some(mask) => intersect_cpus(target, mask),
        None => target.to_vec(),
    };
    if effective.is_empty() {
        log::warn!(
            "slam-rs: skipping thread pin; detected CPUs {target:?} do not intersect allowed affinity {allowed:?}"
        );
        return false;
    }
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
    let attr = SchedAttr {
        size: std::mem::size_of::<SchedAttr>() as u32,
        sched_policy: 0,
        // KEEP_POLICY (0x08) | KEEP_PARAMS (0x10) | UTIL_CLAMP_MIN (0x20)
        sched_flags: 0x38,
        sched_nice: 0,
        sched_priority: 0,
        sched_runtime: 0,
        sched_deadline: 0,
        sched_period: 0,
        sched_util_min: 1024,
        sched_util_max: 1024,
    };
    // SAFETY: pid 0 targets the calling thread; cpus are bounds-checked; `attr` is initialized.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in &effective {
            if cpu < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        let _ = libc::syscall(libc::SYS_sched_setattr, 0, std::ptr::addr_of!(attr), 0u32);
    }
    true
}

#[cfg(target_os = "linux")]
fn pin_and_boost(pick: fn(&CoreLayout) -> &[usize]) {
    let disabled = std::env::var_os("SLAM_RS_NO_PIN").is_some_and(|v| v != "0" && !v.is_empty());
    let Some(layout) = (!disabled).then(detect_big_little).flatten() else {
        return;
    };
    // Snapshot the process's initial allowed affinity once before any thread pins itself.
    let allowed = initial_affinity_cpus();
    let _ = pin_cpus_within(pick(layout), allowed);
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

pub(crate) fn tune_worker_thread() {
    #[cfg(target_os = "linux")]
    pin_and_boost(|l| &l.big);
    // QOS_CLASS_USER_INTERACTIVE (0x21) keeps VIO/frontend/GBA on Apple Silicon P-cores.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    set_darwin_qos(0x21);
}

#[cfg(feature = "backend")]
pub(crate) fn tune_little_worker_thread() {
    #[cfg(target_os = "linux")]
    pin_and_boost(|l| &l.little);
    // QOS_CLASS_UTILITY (0x11) routes async loop closing to Apple Silicon E-cores.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    set_darwin_qos(0x11);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_by_capacity_handles_rk3588_qcs8550_gb10_and_homogeneous() {
        // RK3588 (A55=400, A76=1024)
        let Some(rk) = partition_by_capacity(&[(0, 400), (1, 400), (4, 1024), (5, 1024)]) else {
            panic!("RK3588 must partition into big/little");
        };
        assert_eq!(rk.big, vec![4, 5]);
        assert_eq!(rk.little, vec![0, 1]);
        // QCS8550 (A510=280, A715=855, X3=1024)
        let Some(qcs) = partition_by_capacity(&[(0, 280), (3, 855), (7, 1024)]) else {
            panic!("QCS8550 must partition into big/little");
        };
        assert_eq!(qcs.big, vec![3, 7]);
        assert_eq!(qcs.little, vec![0]);
        // GB10 / DGX Spark (A725=718..731, X925=997..1024)
        let Some(gb10) = partition_by_capacity(&[(0, 718), (10, 731), (5, 997), (19, 1024)]) else {
            panic!("GB10 must partition into big/little");
        };
        assert_eq!(gb10.big, vec![5, 19]);
        assert_eq!(gb10.little, vec![0, 10]);
        // Homogeneous
        assert!(partition_by_capacity(&[(0, 1024), (1, 1024)]).is_none());
    }

    #[test]
    fn intersect_cpus_preserves_order_and_handles_disjoint() {
        assert_eq!(intersect_cpus(&[4, 5, 6, 7], &[2, 4, 6]), vec![4, 6]);
        assert!(intersect_cpus(&[4, 5, 6, 7], &[0, 1, 2, 3]).is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pin_respects_restricted_affinity_mask() {
        // Run on a dedicated thread so the test process's affinity mask is never mutated.
        let handle = std::thread::spawn(|| {
            let Some(initial) = current_affinity_cpus() else {
                return;
            };
            assert!(!initial.is_empty(), "process has no allowed CPUs");
            let c0 = initial[0];

            // Restrict this thread to a single allowed CPU (simulating taskset / cgroup cpuset).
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

            // Requesting a superset of CPUs must stay strictly inside `restricted`.
            assert!(pin_cpus_within(&initial, Some(&restricted)));
            let after_overlap = current_affinity_cpus().unwrap_or_default();
            assert!(!after_overlap.is_empty());
            assert!(
                after_overlap.iter().all(|c| restricted.contains(c)),
                "thread escaped restricted mask {restricted:?}: landed on {after_overlap:?}"
            );

            // Requesting a disjoint CPU set must skip pinning and leave the thread inside `restricted`.
            let forbidden = initial.iter().copied().find(|&c| c != c0).unwrap_or(c0 + 1);
            assert!(!pin_cpus_within(&[forbidden], Some(&restricted)));
            let after_disjoint = current_affinity_cpus().unwrap_or_default();
            assert!(
                after_disjoint.iter().all(|c| restricted.contains(c)),
                "disjoint pin escaped restricted mask {restricted:?}: {after_disjoint:?}"
            );

            // A child thread spawned under the restricted mask also never escapes it.
            let child_cpus = std::thread::spawn(move || {
                let child_allowed = current_affinity_cpus().unwrap_or_default();
                let _ = pin_cpus_within(&initial, Some(&child_allowed));
                current_affinity_cpus().unwrap_or_default()
            })
            .join();
            let Ok(child_cpus) = child_cpus else {
                panic!("child thread panicked");
            };
            assert!(
                !child_cpus.is_empty() && child_cpus.iter().all(|c| restricted.contains(c)),
                "child thread escaped restricted mask {restricted:?}: {child_cpus:?}"
            );
        });
        assert!(handle.join().is_ok());
    }
}
