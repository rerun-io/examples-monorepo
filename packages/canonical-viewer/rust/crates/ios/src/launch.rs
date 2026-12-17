//! Launch arguments of the iOS app (Xcode scheme, `devicectl --`, `simctl launch`, or the host's own `main()`).

use std::path::Path;

use kornia_staging_vt::HwMode;

/// What the viewer opens and how it starts.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LaunchConfig {
    pub urls_or_paths: Vec<String>,
    pub hide_panels: bool,
    /// Opt-in periodic `[ios-perf]` stderr telemetry (`--perf-log`).
    pub perf_log: bool,
    /// Hardware video decoding preference (`--hw-acceleration`, `--require-hw`, `--prefer-software`).
    pub hw_mode: HwMode,
    pub memory_limit_mb: Option<u64>,
}

impl LaunchConfig {
    /// `args` without the program name. `bundle_dir` resolves `bundle:<file>` targets.
    pub fn parse(args: impl IntoIterator<Item = String>, bundle_dir: Option<&Path>) -> Self {
        let mut config = Self::default();
        let mut args = args.into_iter().peekable();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--url" => {
                    if let Some(value) = args.next() {
                        config
                            .urls_or_paths
                            .push(resolve_target(&value, bundle_dir));
                    }
                }
                "--hide-panels" => config.hide_panels = true,
                "--perf-log" => config.perf_log = true,
                "--no-perf-log" => config.perf_log = false,
                "--require-hw" => config.hw_mode = HwMode::RequireHardware,
                "--prefer-software" => config.hw_mode = HwMode::PreferSoftware,
                "--hw-acceleration" => {
                    if let Some(value) = args.next()
                        && let Some(mode) = parse_hw_mode(&value)
                    {
                        config.hw_mode = mode;
                    }
                }
                "--memory-limit-mb" => {
                    config.memory_limit_mb = args.next().and_then(|value| value.parse().ok());
                }
                // UIKit and the host app take `-Name value` pairs (`-NSDocumentRevisionsDebugMode YES`, `-auto live`):
                // their values are not targets.
                other if other.starts_with('-') => {
                    if args
                        .peek()
                        .is_some_and(|next| !next.starts_with('-') && !looks_like_target(next))
                    {
                        args.next();
                    }
                }
                positional => config
                    .urls_or_paths
                    .push(resolve_target(positional, bundle_dir)),
            }
        }
        config
    }
}

fn parse_hw_mode(raw: &str) -> Option<HwMode> {
    match raw.to_ascii_lowercase().as_str() {
        "auto" => Some(HwMode::Auto),
        "prefer-hardware" | "prefer_hardware" | "hw" => Some(HwMode::PreferHardware),
        "require-hardware" | "require_hardware" => Some(HwMode::RequireHardware),
        "prefer-software" | "prefer_software" | "sw" => Some(HwMode::PreferSoftware),
        _ => None,
    }
}

fn looks_like_target(arg: &str) -> bool {
    ["rerun", "http://", "https://", "file://", "bundle:", "/"]
        .iter()
        .any(|prefix| arg.starts_with(prefix))
        || Path::new(arg)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("rrd") || ext.eq_ignore_ascii_case("rbl"))
}

/// `bundle:<file>` is a file inside the app bundle; anything else passes through.
pub fn resolve_target(arg: &str, bundle_dir: Option<&Path>) -> String {
    match (arg.strip_prefix("bundle:"), bundle_dir) {
        (Some(rel), Some(dir)) => dir.join(rel).to_string_lossy().into_owned(),
        _ => arg.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> LaunchConfig {
        LaunchConfig::parse(
            args.iter().map(|a| (*a).to_owned()),
            Some(Path::new("/app/Viewer.app")),
        )
    }

    #[test]
    fn slam_viewer_arguments() {
        let config = parse(&[
            "-auto",
            "live",
            "--url",
            "rerun+http://127.0.0.1:9876/proxy",
            "--hide-panels",
            "--memory-limit-mb",
            "2100",
            "-arkit",
            "1",
        ]);
        assert_eq!(
            config,
            LaunchConfig {
                urls_or_paths: vec!["rerun+http://127.0.0.1:9876/proxy".to_owned()],
                hide_panels: true,
                perf_log: false,
                hw_mode: HwMode::Auto,
                memory_limit_mb: Some(2100),
            }
        );
    }

    #[test]
    fn a_dash_flag_does_not_eat_a_following_target() {
        let config = parse(&[
            "-NSDocumentRevisionsDebugMode",
            "rerun+http://h:1/proxy",
            "bundle:a.rbl",
        ]);
        assert_eq!(
            config.urls_or_paths,
            ["rerun+http://h:1/proxy", "/app/Viewer.app/a.rbl"]
        );
    }

    #[test]
    fn hw_acceleration_and_perf_log_flags() {
        let req = parse(&["--perf-log", "--require-hw", "/tmp/x.rrd"]);
        assert!(req.perf_log);
        assert_eq!(req.hw_mode, HwMode::RequireHardware);
        assert_eq!(req.urls_or_paths, ["/tmp/x.rrd"]);

        let sw = parse(&["--prefer-software"]);
        assert_eq!(sw.hw_mode, HwMode::PreferSoftware);

        let pref_hw = parse(&["--hw-acceleration", "prefer-hardware"]);
        assert_eq!(pref_hw.hw_mode, HwMode::PreferHardware);
    }

    #[test]
    fn a_bad_memory_limit_is_ignored() {
        assert_eq!(parse(&["--memory-limit-mb", "lots"]).memory_limit_mb, None);
    }
}
