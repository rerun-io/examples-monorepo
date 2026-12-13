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
    detect_big_little().map(|l| l.big.len())
}

#[cfg(feature = "backend")]
pub(crate) fn little_core_count() -> Option<usize> {
    detect_big_little().map(|l| l.little.len())
}

#[cfg(target_os = "linux")]
fn detect_uncached() -> Option<CoreLayout> {
    let mut caps = Vec::new();
    for cpu in 0..256 {
        match std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity")) {
            Ok(t) => caps.push((cpu, t.trim().parse::<u32>().ok()?)),
            Err(_) if cpu > 0 && !std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{cpu}")).exists() => break,
            Err(_) => return None,
        }
    }
    let max = caps.iter().map(|&(_, c)| c).max()?;
    let (big, little): (Vec<_>, Vec<_>) = caps.into_iter().partition(|&(_, c)| 2 * c >= max);
    let big: Vec<usize> = big.into_iter().map(|(c, _)| c).collect();
    let little: Vec<usize> = little.into_iter().map(|(c, _)| c).collect();
    (!big.is_empty() && !little.is_empty()).then_some(CoreLayout { big, little })
}

#[cfg(not(target_os = "linux"))]
fn detect_uncached() -> Option<CoreLayout> {
    None
}

#[cfg(target_os = "linux")]
fn pin_and_boost(pick: fn(&CoreLayout) -> &[usize]) {
    let disabled = std::env::var_os("SLAM_RS_NO_PIN").is_some_and(|v| v != "0" && !v.is_empty());
    let Some(layout) = (!disabled).then(detect_big_little).flatten() else {
        return;
    };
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
        for &cpu in pick(layout) {
            if cpu < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        let _ = libc::syscall(libc::SYS_sched_setattr, 0, std::ptr::addr_of!(attr), 0u32);
    }
}

pub(crate) fn tune_worker_thread() {
    #[cfg(target_os = "linux")]
    pin_and_boost(|l| &l.big);
}

#[cfg(feature = "backend")]
pub(crate) fn tune_little_worker_thread() {
    #[cfg(target_os = "linux")]
    pin_and_boost(|l| &l.little);
}
