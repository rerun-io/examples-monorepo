//! The launch arguments of the iOS app (Xcode scheme, `devicectl --`, `simctl launch`, or the host's own `main()`).

use std::path::Path;

/// What the viewer opens and how it starts.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LaunchConfig {
    pub urls_or_paths: Vec<String>,
    pub hide_panels: bool,
    pub perf_log: bool,
    /// Fail instead of falling back to software when `VideoToolbox` has no hardware decoder.
    pub require_hw: bool,
    /// `VideoToolbox` frames as CPU `NV12` instead of Metal textures (a fallback for debugging).
    pub cpu_copy: bool,
    pub memory_limit_mb: Option<u64>,
}

impl LaunchConfig {
    /// `args` without the program name. `bundle_dir` resolves `bundle:<file>` targets.
    pub fn parse(args: impl IntoIterator<Item = String>, bundle_dir: Option<&Path>) -> Self {
        let mut config = Self {
            perf_log: true,
            ..Default::default()
        };
        let mut args = args.into_iter().peekable();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--url" | "--grpc-url" | "--open" => {
                    if let Some(value) = args.next() {
                        config
                            .urls_or_paths
                            .push(resolve_target(&value, bundle_dir));
                    }
                }
                "--hide-panels" => config.hide_panels = true,
                "--no-perf-log" => config.perf_log = false,
                "--require-hw" => config.require_hw = true,
                "--cpu-copy" => config.cpu_copy = true,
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
                perf_log: true,
                require_hw: false,
                cpu_copy: false,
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
    fn flags_without_values() {
        let config = parse(&["--no-perf-log", "--require-hw", "--cpu-copy", "/tmp/x.rrd"]);
        assert!(!config.perf_log && config.require_hw && config.cpu_copy);
        assert_eq!(config.urls_or_paths, ["/tmp/x.rrd"]);
    }

    #[test]
    fn a_bad_memory_limit_is_ignored() {
        assert_eq!(parse(&["--memory-limit-mb", "lots"]).memory_limit_mb, None);
    }
}
