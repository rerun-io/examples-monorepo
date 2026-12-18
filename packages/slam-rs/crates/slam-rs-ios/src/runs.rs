//! Retention of the per-run folders under `Documents/runs/` (`<label>-<unix seconds>`).

use std::path::{Path, PathBuf};

/// Run folders kept when a new run starts, the new one included.
pub const KEEP_RUNS: usize = 10;

/// Delete all but the newest `keep` run folders in `runs`, never one in `protected`.
///
/// A run folder is a directory whose name ends in `-<unix seconds>`; it is ordered by that stamp
/// (then by name). Anything else in `runs` is not a run and stays. A missing `runs` deletes nothing.
///
/// Returns the deleted folders.
///
/// # Errors
///
/// The first folder that cannot be listed or removed.
pub fn prune_runs(runs: &Path, keep: usize, protected: &[PathBuf]) -> std::io::Result<Vec<PathBuf>> {
    let entries = match std::fs::read_dir(runs) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut found: Vec<(u64, String, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(stamp) = name
            .rsplit_once('-')
            .and_then(|(_, stamp)| stamp.parse::<u64>().ok())
        else {
            continue;
        };
        found.push((stamp, name, entry.path()));
    }
    found.sort_unstable_by(|a, b| (b.0, &b.1).cmp(&(a.0, &a.1)));
    let mut deleted = Vec::new();
    for (_, _, path) in found.into_iter().skip(keep) {
        if protected.contains(&path) {
            continue;
        }
        std::fs::remove_dir_all(&path)?;
        deleted.push(path);
    }
    Ok(deleted)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn runs_dir(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("slam-ios-runs-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn left(runs: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(runs)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn the_newest_ten_stay_by_their_stamp_not_their_name() {
        let runs = runs_dir("keep");
        // Names sort the other way round from the stamps: `z…` is the oldest run.
        for (index, stamp) in (1_700_000_000_u64..1_700_000_012).enumerate() {
            let label = char::from(b'z' - index as u8);
            std::fs::create_dir(runs.join(format!("{label}-gpu-viewer-{stamp}"))).unwrap();
        }
        std::fs::create_dir(runs.join("notes")).unwrap();
        std::fs::write(runs.join("readme-1"), "a file, not a run").unwrap();

        let deleted = prune_runs(&runs, KEEP_RUNS, &[]).unwrap();

        let mut deleted: Vec<String> =
            deleted.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        deleted.sort();
        assert_eq!(deleted, ["y-gpu-viewer-1700000001", "z-gpu-viewer-1700000000"]);
        let kept = left(&runs);
        assert_eq!(kept.len(), KEEP_RUNS + 2);
        assert!(kept.contains(&"notes".to_owned()) && kept.contains(&"readme-1".to_owned()));
        std::fs::remove_dir_all(&runs).unwrap();
    }

    #[test]
    fn a_protected_run_survives_even_past_the_limit() {
        let runs = runs_dir("protected");
        for stamp in 1_700_000_000_u64..1_700_000_003 {
            std::fs::create_dir(runs.join(format!("live-slam-{stamp}"))).unwrap();
        }
        let running = runs.join("live-slam-1700000000");

        let deleted = prune_runs(&runs, 0, std::slice::from_ref(&running)).unwrap();

        assert_eq!(deleted.len(), 2);
        assert_eq!(left(&runs), ["live-slam-1700000000"]);
        std::fs::remove_dir_all(&runs).unwrap();
    }

    #[test]
    fn no_runs_folder_is_nothing_to_prune() {
        let missing = std::env::temp_dir().join(format!("slam-ios-runs-missing-{}", std::process::id()));
        assert!(prune_runs(&missing, KEEP_RUNS, &[]).unwrap().is_empty());
    }
}
