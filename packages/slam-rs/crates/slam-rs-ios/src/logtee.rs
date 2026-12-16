//! Tee stderr into `Documents/logs/app-<stamp>.log` and the active run's `log.txt` while keeping stderr flowing.

use std::fs::File;
use std::io::{Read as _, Write as _};
use std::os::fd::FromRawFd as _;
use std::path::Path;
use std::sync::Mutex;

static RUN_LOG: Mutex<Option<File>> = Mutex::new(None);

/// Route stderr through a pipe whose reader copies to the original stderr, `app_log`, and the current run log.
pub fn start(app_log: &Path) -> Result<(), String> {
    if let Some(dir) = app_log.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut app = File::create(app_log).map_err(|e| format!("{}: {e}", app_log.display()))?;
    let mut fds = [0i32; 2];
    // SAFETY: plain POSIX calls on descriptors owned by this function; all failures are checked.
    let original = unsafe {
        if libc::pipe(fds.as_mut_ptr()) != 0 {
            return Err("pipe failed".into());
        }
        let saved = libc::dup(2);
        if saved < 0 {
            libc::close(fds[0]);
            libc::close(fds[1]);
            return Err("dup(2) failed".into());
        }
        if libc::dup2(fds[1], 2) < 0 {
            libc::close(fds[0]);
            libc::close(fds[1]);
            libc::close(saved);
            return Err("dup2(2) failed".into());
        }
        libc::close(fds[1]);
        File::from_raw_fd(saved)
    };
    let mut reader = unsafe { File::from_raw_fd(fds[0]) };
    let mut original = original;
    std::thread::Builder::new()
        .name("slam-logtee".into())
        .spawn(move || {
            let mut buf = [0u8; 4096];
            while let Ok(n) = reader.read(&mut buf) {
                if n == 0 {
                    break;
                }
                let chunk = &buf[..n];
                let _ = original.write_all(chunk);
                let _ = app.write_all(chunk);
                let _ = app.flush();
                if let Ok(mut guard) = RUN_LOG.lock()
                    && let Some(run) = guard.as_mut()
                {
                    let _ = run.write_all(chunk);
                    let _ = run.flush();
                }
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Direct subsequent stderr bytes into `path` (or stop per-run logging when `None`).
pub fn set_run_log(path: Option<&Path>) {
    let file = path.and_then(|p| {
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        File::create(p).ok()
    });
    if let Ok(mut guard) = RUN_LOG.lock() {
        *guard = file;
    }
}
