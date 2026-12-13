//! `rerun_ios_main` and the C ABI the host app's overlay calls.

use std::ffi::{CStr, c_char};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use re_viewer::external::parking_lot::Mutex;
use re_viewer::external::re_sdk_types::blueprint::components::PanelState;
use re_viewer::external::{eframe, egui};

use crate::launch::{LaunchConfig, resolve_target};

#[global_allocator]
static GLOBAL: re_memory::AccountingAllocator<std::alloc::System> =
    re_memory::AccountingAllocator::new(std::alloc::System);

#[expect(unsafe_code)]
unsafe extern "C" {
    fn rerun_ios_phys_footprint_bytes() -> u64;
    fn rerun_ios_process_cpu_seconds() -> f64;
    fn rerun_ios_thermal_state() -> i32;
}

fn phys_footprint_mb() -> f64 {
    // SAFETY: the host's side-effect-free task_info(TASK_VM_INFO) query.
    #[expect(unsafe_code)]
    let bytes = unsafe { rerun_ios_phys_footprint_bytes() };
    bytes as f64 / (1024.0 * 1024.0)
}

fn process_cpu_seconds() -> f64 {
    // SAFETY: the host's side-effect-free Mach CPU time query.
    #[expect(unsafe_code)]
    unsafe {
        rerun_ios_process_cpu_seconds()
    }
}

fn thermal_state() -> &'static str {
    // SAFETY: the host's side-effect-free NSProcessInfo.thermalState query.
    #[expect(unsafe_code)]
    match unsafe { rerun_ios_thermal_state() } {
        0 => "nominal",
        1 => "fair",
        2 => "serious",
        3 => "critical",
        _ => "unknown",
    }
}

/// Commands from the overlay, run on the viewer's thread before its next frame.
enum BridgeCommand {
    Open(String),
    CloseAllRecordings,
    SetExtraInsets { top: f32, bottom: f32 },
}

static COMMANDS: Mutex<Vec<BridgeCommand>> = Mutex::new(Vec::new());
static EGUI_CTX: OnceLock<egui::Context> = OnceLock::new();

fn push(command: BridgeCommand) {
    COMMANDS.lock().push(command);
    if let Some(ctx) = EGUI_CTX.get() {
        ctx.request_repaint();
    }
}

/// Opens a gRPC URL (`rerun+http://…/proxy`) or a `.rrd`/`.rbl` (absolute path or `bundle:<file>`). Any thread.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn rerun_ios_open_url(url: *const c_char) {
    if url.is_null() {
        return;
    }
    // SAFETY: the caller passes a NUL-terminated string that lives for this call.
    let Ok(url) = unsafe { CStr::from_ptr(url) }.to_str() else {
        return;
    };
    push(BridgeCommand::Open(resolve_target(
        url,
        bundle_dir().as_deref(),
    )));
}

/// Closes every recording and drops the file, HTTP and gRPC receivers, so the next open starts a fresh stream.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn rerun_ios_close_all_recordings() {
    push(BridgeCommand::CloseAllRecordings);
}

/// Reserves `top` and `bottom` points (beyond the OS safe area) for the host's overlay.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn rerun_ios_set_extra_insets(top: f32, bottom: f32) {
    let clean = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    push(BridgeCommand::SetExtraInsets {
        top: clean(top),
        bottom: clean(bottom),
    });
}

fn bundle_dir() -> Option<std::path::PathBuf> {
    Some(std::env::current_exe().ok()?.parent()?.to_path_buf())
}

/// [`re_viewer::App`] plus the overlay's commands and a perf line every 2 s (frame rate, memory, CPU, thermal state).
struct IosViewerApp {
    inner: re_viewer::App,
    perf_log: bool,
    launch: Instant,
    window_start: Instant,
    frames_in_window: u32,
    max_phys_mb: f64,
    last_cpu_s: f64,
}

impl IosViewerApp {
    fn drain_commands(&mut self) {
        let pending = std::mem::take(&mut *COMMANDS.lock());
        for command in pending {
            match command {
                BridgeCommand::Open(target) => {
                    re_log::info!("[ios] open {target}");
                    self.inner.open_url_or_file(&target);
                }
                BridgeCommand::CloseAllRecordings => self.inner.close_all_recordings(),
                BridgeCommand::SetExtraInsets { top, bottom } => {
                    self.inner.set_extra_safe_area_insets(top, bottom);
                }
            }
        }
    }

    fn record_frame(&mut self) {
        self.frames_in_window += 1;
        let now = Instant::now();
        let elapsed = now.duration_since(self.window_start);
        if elapsed < Duration::from_secs(2) {
            return;
        }
        let phys_mb = phys_footprint_mb();
        self.max_phys_mb = self.max_phys_mb.max(phys_mb);
        let cpu_s = process_cpu_seconds();
        if self.perf_log {
            let heap_mb = re_memory::accounting_allocator::global_allocs()
                .map_or(0.0, |s| s.size as f64 / (1024.0 * 1024.0));
            // stderr, not re_log: an info log would show as a viewer notification every 2 s.
            eprintln!(
                "[ios-perf] elapsed_s={:.1} fps={:.1} phys_mb={phys_mb:.1} max_phys_mb={:.1} rust_heap_mb={heap_mb:.1} cpu_pct={:.0} thermal={}",
                now.duration_since(self.launch).as_secs_f64(),
                f64::from(self.frames_in_window) / elapsed.as_secs_f64(),
                self.max_phys_mb,
                (cpu_s - self.last_cpu_s) / elapsed.as_secs_f64() * 100.0,
                thermal_state(),
            );
        }
        self.last_cpu_s = cpu_s;
        self.frames_in_window = 0;
        self.window_start = now;
    }
}

impl eframe::App for IosViewerApp {
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        self.inner.clear_color(visuals)
    }

    fn persist_egui_memory(&self) -> bool {
        self.inner.persist_egui_memory()
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        self.inner.save(storage);
    }

    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.drain_commands();
        self.inner.logic(ctx, frame);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.record_frame();
        self.inner.ui(ui, frame);
    }
}

/// The app's entry point: call it from `main()`; it runs `UIKit` and never returns.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn rerun_ios_main() {
    let launch = Instant::now();
    if std::env::var_os("RUST_LOG").is_none() {
        // SAFETY: process start, before any thread exists.
        #[expect(unsafe_code)]
        unsafe {
            std::env::set_var(
                "RUST_LOG",
                "info,winit=error,wgpu_core=warn,wgpu_hal=warn,naga=warn",
            );
        }
    }
    re_log::setup_logging();
    canonical_viewer::install_hooks();

    let config = LaunchConfig::parse(std::env::args().skip(1), bundle_dir().as_deref());
    for (enabled, var) in [
        (config.require_hw, "RERUN_VIDEOTOOLBOX_REQUIRE_HW"),
        (config.cpu_copy, "RERUN_VIDEOTOOLBOX_CPU_COPY"),
    ] {
        if enabled {
            // SAFETY: process start, before the decoder threads exist.
            #[expect(unsafe_code)]
            unsafe {
                std::env::set_var(var, "1");
            }
        }
    }
    // Below the iOS memory limit of a 4 GB device unless the host asks otherwise.
    let memory_limit_mb = config.memory_limit_mb.unwrap_or(1000);
    re_log::info!("[ios] canonical viewer: {config:?}");

    let main_thread_token = re_viewer::MainThreadToken::i_promise_i_am_on_the_main_thread();
    // run_native_app never returns on iOS (UIApplicationMain), so the runtime lives for the process.
    let runtime: &'static tokio::runtime::Runtime = Box::leak(Box::new(
        tokio::runtime::Runtime::new().expect("a tokio runtime"),
    ));
    let _guard = runtime.enter();
    let runtime_handle = re_viewer::AsyncRuntimeHandle::new_native(runtime.handle().clone());

    let mut startup_options = re_viewer::StartupOptions {
        persist_state: false,
        hide_welcome_screen: !config.urls_or_paths.is_empty(),
        check_for_updates_on_startup: Some(false),
        ..Default::default()
    };
    if config.hide_panels {
        let panels = &mut startup_options.panel_state_overrides;
        panels.top = Some(PanelState::Hidden);
        panels.blueprint = Some(PanelState::Hidden);
        panels.selection = Some(PanelState::Hidden);
        panels.time = Some(PanelState::Collapsed);
    }

    let result = re_viewer::run_native_app(
        main_thread_token,
        Box::new(move |cc| {
            EGUI_CTX.get_or_init(|| cc.egui_ctx.clone());
            if let Some(render_state) = &cc.wgpu_render_state {
                let info = render_state.adapter.get_info();
                re_log::info!("[ios] wgpu adapter {:?} ({:?})", info.name, info.backend);
            }
            let mut app = re_viewer::App::new(
                main_thread_token,
                // As main.rs: the Rerun release version, which the SDK checks when it connects.
                re_build_info::BuildInfo {
                    version: re_build_info::CrateVersion::LOCAL,
                    ..re_build_info::cargo_build_info!()
                },
                re_viewer::AppEnvironment::Custom("ios".to_owned()),
                startup_options,
                cc,
                None,
                runtime_handle,
            );
            app.app_options_mut().memory_limit =
                re_memory::MemoryLimit::from_bytes(memory_limit_mb * 1_000_000);
            // A local .rbl applies to the live gRPC recording only when it streams into the store hub directly.
            app.app_options_mut().use_viewer_catalog = false;
            for target in &config.urls_or_paths {
                app.open_url_or_file(target);
            }
            Ok(Box::new(IosViewerApp {
                inner: app,
                perf_log: config.perf_log,
                launch,
                window_start: Instant::now(),
                frames_in_window: 0,
                max_phys_mb: 0.0,
                last_cpu_s: process_cpu_seconds(),
            }))
        }),
        Some("metal"),
    );
    if let Err(err) = result {
        re_log::error!("[ios] the viewer exited with an error: {err}");
    }
}
