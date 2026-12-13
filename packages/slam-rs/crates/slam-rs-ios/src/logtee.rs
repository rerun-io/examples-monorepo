//! Every byte the process writes to stderr (the SLAMIOS lines, the `log` records, the viewer's own logging) also goes to
//! a log file: the app's (`Documents/logs/app-<stamp>.log`) and, while a run is on, that run's `log.txt` beside its
//! layers. A file, not a recording: it must survive a crash before a layer flushes. stderr itself keeps flowing (to the
//! devicectl console when one is attached).

use std::fs::File;
use std::io::{Read as _, Write as _};
use std::os::fd::FromRawFd as _;
use std::path::Path;
use std::sync::Mutex;

static RUN_LOG: Mutex<Option<File>> = Mutex::new(None);

/// Route stderr through a pipe whose reader copies to the original stderr, `app_log` and the current run's log.
pub fn start(app_log: &Path) -> Result<(), String> {
    if let Some(dir) = app_log.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut app = File::create(app_log).map_err(|e| format!("{}: {e}", app_log.display()))?;
    let mut fds = [0i32; 2];
    // SAFETY: plain POSIX calls on descriptors this function owns; failures are checked.
    let original = unsafe {
        if libc::pipe(fds.as_mut_ptr()) != 0 {
            return Err("pipe failed".into());
        }
        let original = libc::dup(libc::STDERR_FILENO);
        if original < 0 || libc::dup2(fds[1], libc::STDERR_FILENO) < 0 {
            return Err("dup2 failed".into());
        }
        libc::close(fds[1]);
        original
    };
    // SAFETY: both descriptors were just created and are owned by these Files alone.
    let (mut reader, mut console) = unsafe { (File::from_raw_fd(fds[0]), File::from_raw_fd(original)) };
    std::thread::Builder::new()
        .name("slam-log".into())
        .spawn(move || {
            let mut buffer = [0u8; 8192];
            while let Ok(n) = reader.read(&mut buffer) {
                if n == 0 {
                    break;
                }
                let chunk = &buffer[..n];
                let _ = console.write_all(chunk);
                let _ = app.write_all(chunk);
                if let Some(run) = RUN_LOG.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                    let _ = run.write_all(chunk);
                }
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Start (Some) or end (None) the copy into a run's `log.txt`.
pub fn set_run_log(path: Option<&Path>) {
    let file = path.and_then(|p| File::create(p).ok());
    *RUN_LOG.lock().unwrap_or_else(|p| p.into_inner()) = file;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_log_is_created_and_closed() {
        let path = std::env::temp_dir().join(format!("slam-ios-run-log-{}.txt", std::process::id()));
        set_run_log(Some(&path));
        assert!(path.exists());
        set_run_log(None);
        assert!(RUN_LOG.lock().unwrap_or_else(|p| p.into_inner()).is_none());
        let _ = std::fs::remove_file(path);
    }
}
