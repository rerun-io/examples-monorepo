//! robocap-panel: a small web panel on the cap (port 8090). It starts and stops the live run and shows the device and the
//! pipeline: temperatures, CPU per core and per cluster, NPU/GPU/DDR/VPU load and clocks, battery and charger, Wi-Fi and its
//! throughput, memory, disk, the vendor recorder, and robocap-live's 1 Hz status line.
//!
//! One embedded page and a JSON API, std + serde_json only, so the binary stays small on the cap's 14 GB root:
//! - `GET /` the page; `GET /api/status` one JSON snapshot (cumulative counters; the page turns them into rates);
//! - `GET /api/log` the run log's last lines; `POST /api/start` (form fields, see [`run::StartRequest`]); `POST /api/stop`;
//! - `GET /api/wifi` the cap's Wi-Fi ([`wifi`]); `POST /api/wifi/{scan,join,forget}` only from the hotspot or the cap itself
//!   ([`may_change_wifi`]);
//! - `GET /api/viewer` where the named Rerun viewer is now; `POST /api/viewer` saves its name ([`viewer`]).
//!
//! Start runs [`checks`], then spawns this same binary as the run supervisor (`robocap-panel handoff`, [`handoff`]: it pauses the
//! vendor recorder, always restores it, stops the run at its temperature and time limits) around `bin/robocap-live`, detached in
//! its own session, and writes `run/live.{pid,log,cmd}` so a restarted panel finds the run. The robocap-live command line is built
//! from the form ([`run::StartRequest::command`]). Stop sends SIGTERM to the supervisor (never to the vendor recorder, never by
//! name). Start, stop and the run's end share one record ([`run::Run`]). The panel itself starts at boot once `robocap-panel
//! install-boot` linked `/etc/init.d/S87robocap-panel` to this binary ([`service`]); a run never starts at boot.
//!
//! Usage: robocap-panel [--port 8090] [--bind 0.0.0.0] [--root /root/robocap-live]
//!        robocap-panel handoff <max seconds> <command...>      (the run supervisor; the panel starts it)
//!        robocap-panel start|stop|status|install-boot|remove-boot [--port 8090]   (the panel as a service, [`service`])

use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

#[path = "../../robocap-live/src/log_markers.rs"]
mod log_markers;
mod handoff;
mod run;
mod service;
mod viewer;
mod wifi;

use handoff::{LAUNCHER, MAX_START_TEMP_C, RECORDER, RUN_ENDED, STOP_TEMP_C, WARN_TEMP_C};
use run::{Checks, Owner, Phase, Run, RunConfig, StartRequest, alive, live_processes, phase, run_pid};

const PAGE: &str = include_str!("panel.html");
/// The Home Screen icon (180x180, what iOS asks for).
const ICON: &[u8] = include_bytes!("icon-180.png");
/// wpa_supplicant's control socket for the cap's Wi-Fi client (`ctrl_interface=/var/run/wpa_supplicant`).
const WPA_CTRL: &str = "/var/run/wpa_supplicant/wlan0";
/// The regmap file of the bq25790 charger. Only registers 0x19-0x21 are read (as robocap-guard does): 0x22-0x27 clear on read.
const CHARGER_REGMAP: &str = "/sys/kernel/debug/regmap/6-006b/registers";
/// Start warns below this charger input limit and refuses below this battery voltage, with less free disk, or at
/// [`MAX_START_TEMP_C`] ([`checks`]). `/api/status` hands every limit to the page, which colours from them.
const MIN_INPUT_LIMIT_MA: u32 = 2000;
const MIN_VBAT_V: f64 = 7.9;
const MIN_FREE_BYTES: u64 = 1 << 30;
/// The cap's address on its own hotspot (the vendor's dnsmasq hands out the rest of 192.168.11.0/24).
const HOTSPOT_IP: Ipv4Addr = Ipv4Addr::new(192, 168, 11, 1);

struct Panel {
    root: PathBuf,
    /// This binary and `handoff`: how start runs the supervisor.
    supervisor: Vec<String>,
    /// Panel-level run configuration from CLI flags (save dir, cap-local gRPC port, thermal caps).
    run_config: RunConfig,
    /// The run this panel starts and stops.
    run: Arc<Run>,
    /// `df -k /` for the page, re-read every 30 s (start's own check reads it fresh).
    disk: Cached<(Option<u64>, Option<u64>)>,
    /// `iw dev wlan0 link`, re-read every 5 s.
    wifi_link: Cached<String>,
    /// The cap's Wi-Fi client.
    wpa: wifi::Wpa,
}

/// A fact that costs a child process, re-read at most every `max_age` (the page polls every second, from every open tab).
struct Cached<T> {
    max_age: Duration,
    slot: Mutex<Option<(Instant, T)>>,
}

impl<T: Clone> Cached<T> {
    fn new(max_age: Duration) -> Self {
        Self { max_age, slot: Mutex::new(None) }
    }

    /// The cached value while it is younger than `max_age`, else a new one from `read`.
    fn get(&self, read: impl FnOnce() -> T) -> T {
        let Ok(mut slot) = self.slot.lock() else { return read() };
        match slot.as_ref() {
            Some((at, value)) if at.elapsed() < self.max_age => value.clone(),
            _ => {
                let value = read();
                *slot = Some((Instant::now(), value.clone()));
                value
            }
        }
    }
}

struct CliArgs {
    port: u16,
    bind: String,
    root: PathBuf,
    run_config: RunConfig,
}

fn parse_cli_args(raw: &[String]) -> Result<CliArgs, String> {
    let mut port = 8090u16;
    let mut bind = "0.0.0.0".to_string();
    let mut root = PathBuf::from("/root/robocap-live");
    let mut run_config = RunConfig::default();
    let mut i = 0;
    while i < raw.len() {
        let flag = raw[i].as_str();
        let value = raw
            .get(i + 1)
            .ok_or_else(|| format!("{flag}: missing value"))?
            .as_str();
        i += 2;
        let require_nonempty = || {
            if value.is_empty() {
                Err(format!("{flag}: value must not be empty"))
            } else {
                Ok(value)
            }
        };
        match flag {
            "--port" => {
                port = value
                    .parse::<u16>()
                    .ok()
                    .filter(|&p| p > 0)
                    .ok_or_else(|| format!("--port {value:?}: expected 1..=65535"))?;
            }
            "--bind" => bind = require_nonempty()?.to_string(),
            "--root" => root = PathBuf::from(require_nonempty()?),
            "--live-bin" => run_config.live_bin = Some(PathBuf::from(require_nonempty()?)),
            "--display" => run_config.display = Some(PathBuf::from(require_nonempty()?)),
            "--save-dir" => run_config.save_dir = Some(PathBuf::from(require_nonempty()?)),
            "--save-min-free-gib" => {
                run_config.save_min_free_gib = value
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or_else(|| format!("--save-min-free-gib {value:?}: expected positive finite GiB"))?;
            }
            "--grpc-server-port" => {
                run_config.grpc_server_port = Some(
                    value
                        .parse::<u16>()
                        .ok()
                        .filter(|&p| p > 0)
                        .ok_or_else(|| format!("--grpc-server-port {value:?}: expected 1..=65535"))?,
                );
            }
            "--max-a76-khz" => {
                run_config.max_a76_khz = Some(
                    value
                        .parse::<u32>()
                        .ok()
                        .filter(|&v| v > 0)
                        .ok_or_else(|| format!("--max-a76-khz {value:?}: expected positive integer kHz"))?,
                );
            }
            "--max-a55-khz" => {
                run_config.max_a55_khz = Some(
                    value
                        .parse::<u32>()
                        .ok()
                        .filter(|&v| v > 0)
                        .ok_or_else(|| format!("--max-a55-khz {value:?}: expected positive integer kHz"))?,
                );
            }
            "--max-npu-hz" => {
                run_config.max_npu_hz = Some(
                    value
                        .parse::<u64>()
                        .ok()
                        .filter(|&v| v > 0)
                        .ok_or_else(|| format!("--max-npu-hz {value:?}: expected positive integer Hz"))?,
                );
            }
            "--threads-a55" => run_config.threads_a55 = Some(require_nonempty()?.to_string()),
            _ => return Err(format!("unknown argument {flag:?}")),
        }
    }
    Ok(CliArgs { port, bind, root, run_config })
}

fn main() {
    let all: Vec<String> = std::env::args().skip(1).collect();
    if all.first().is_some_and(|a| a == "handoff") {
        std::process::exit(handoff::main(&all[1..]));
    }
    if let Some(code) = service::main(&all) {
        std::process::exit(code);
    }
    let CliArgs { port, bind, root, run_config } = match parse_cli_args(&all) {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("robocap-panel: {error}");
            eprintln!(
                "usage: robocap-panel [--port 8090] [--bind 0.0.0.0] [--root /root/robocap-live] \
                 [--live-bin PATH] [--display PATH] [--save-dir DIR] [--save-min-free-gib 4.0] \
                 [--grpc-server-port PORT] [--max-a76-khz KHZ] [--max-a55-khz KHZ] [--max-npu-hz HZ] [--threads-a55 MASK]"
            );
            std::process::exit(2);
        }
    };
    let listener = match TcpListener::bind((bind.as_str(), port)) {
        Ok(listener) => listener,
        Err(error) => {
            eprintln!("robocap-panel: bind {bind}:{port}: {error}");
            std::process::exit(1);
        }
    };
    eprintln!("robocap-panel: http://{bind}:{port}/ (root {})", root.display());
    let exe = match std::env::current_exe() {
        Ok(exe) => exe.display().to_string(),
        Err(error) => {
            eprintln!("robocap-panel: cannot find its own binary for the run supervisor: {error}");
            std::process::exit(1);
        }
    };
    let panel = Arc::new(Panel {
        root,
        supervisor: vec![exe, "handoff".to_string()],
        run_config,
        run: Arc::default(),
        disk: Cached::new(Duration::from_secs(30)),
        wifi_link: Cached::new(Duration::from_secs(5)),
        wpa: wifi::Wpa::new(WPA_CTRL),
    });
    let state_root = panel.root.clone();
    std::thread::spawn(move || handoff::cache_vendor_state(&state_root));
    for stream in listener.incoming().flatten() {
        let panel = panel.clone();
        std::thread::spawn(move || {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
            if let Err(error) = handle(stream, &panel) {
                eprintln!("robocap-panel: {error}");
            }
        });
    }
}

/// One HTTP/1.1 request (Connection: close).
fn handle(mut stream: TcpStream, panel: &Arc<Panel>) -> std::io::Result<()> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Ok(());
        }
        buffer.extend_from_slice(&chunk[..n]);
        if let Some(at) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
            break at + 4;
        }
        if buffer.len() > 16 * 1024 {
            return respond(&mut stream, 431, "text/plain", "request head too large");
        }
    };
    let head = String::from_utf8_lossy(&buffer[..head_end]).to_string();
    let mut lines = head.lines();
    let mut request = lines.next().unwrap_or_default().split_whitespace();
    let (method, path) = (request.next().unwrap_or_default().to_string(), request.next().unwrap_or_default().to_string());
    let header = |name: &str| {
        head.lines().skip(1).find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.trim().eq_ignore_ascii_case(name).then(|| value.trim().to_string())
        })
    };
    let length: usize = header("content-length").and_then(|v| v.parse().ok()).unwrap_or(0).min(64 * 1024);
    while buffer.len() < head_end + length {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..n]);
    }
    let body = String::from_utf8_lossy(&buffer[head_end..(head_end + length).min(buffer.len())]).to_string();
    let peer = stream.peer_addr().map(|a| a.ip()).unwrap_or(IpAddr::from([0, 0, 0, 0]));
    let field = |name: &str| run::form_field(&body, name);
    let wifi_allowed = may_change_wifi(peer);
    if method == "POST" && !same_origin(header("origin").as_deref(), header("host").as_deref()) {
        return respond(&mut stream, 403, "text/plain", "cross-origin request refused");
    }
    match (method.as_str(), path.split('?').next().unwrap_or_default()) {
        ("GET", "/") => respond(&mut stream, 200, "text/html; charset=utf-8", PAGE),
        ("GET", "/icon-180.png") => respond(&mut stream, 200, "image/png", ICON),
        ("GET", "/api/wifi") => {
            let state = panel.wpa.state().unwrap_or_else(|error| json!({"error": error}));
            let hotspot = json!({"ssid": hotspot_ssid(), "ip": HOTSPOT_IP.to_string()});
            respond(&mut stream, 200, "application/json", json!({"wifi": state, "hotspot": hotspot, "may_change": wifi_allowed}).to_string())
        }
        ("POST", "/api/wifi/scan" | "/api/wifi/join" | "/api/wifi/forget") if !wifi_allowed => {
            respond_result(&mut stream, Err("Wi-Fi changes only work over the cap's hotspot".into()))
        }
        ("POST", "/api/wifi/scan") => respond_result(&mut stream, panel.wpa.scan()),
        ("POST", "/api/wifi/join") => {
            let result = panel.wpa.join(&field("ssid").unwrap_or_default(), &field("password").unwrap_or_default());
            respond_result(&mut stream, result)
        }
        ("POST", "/api/wifi/forget") => {
            let result = field("id").and_then(|id| id.parse().ok()).ok_or("forget: no network id".to_string()).and_then(|id| panel.wpa.forget(id));
            respond_result(&mut stream, result)
        }
        ("GET", "/api/viewer") => respond(&mut stream, 200, "application/json", viewer::find(&panel.root).to_string()),
        ("POST", "/api/viewer") => respond_result(&mut stream, viewer::save_name(&panel.root, &field("name").unwrap_or_default())),
        ("GET", "/api/status") => respond(&mut stream, 200, "application/json", status(panel).to_string()),
        ("GET", "/api/log") => respond(&mut stream, 200, "text/plain; charset=utf-8", log_tail(panel, 60)),
        ("POST", "/api/start") => {
            let preflight = || checks(&DeviceState::read(run_pid(&panel.root), &processes(), disk_bytes("/").1, hottest_c()));
            let result = StartRequest::parse(&body)
                .and_then(|request| run::start(&panel.run, &panel.root, &panel.supervisor, &panel.run_config, &request, preflight));
            respond_result(&mut stream, result)
        }
        ("POST", "/api/stop") => respond_result(&mut stream, run::stop(&panel.run, &panel.root)),
        _ => respond(&mut stream, 404, "text/plain", "not found"),
    }
}

/// A browser's POST must come from this page (a fetch from another site carries its own Origin); curl sends no Origin.
fn same_origin(origin: Option<&str>, host: Option<&str>) -> bool {
    match (origin, host) {
        (None, _) => true,
        (Some(origin), Some(host)) => origin.split_once("://").is_some_and(|(_, rest)| rest == host),
        (Some(_), None) => false,
    }
}

/// Who may change the cap's Wi-Fi: a device on the cap's own hotspot or the cap itself. A change made from the LAN could cut that
/// browser off from the cap.
fn may_change_wifi(peer: IpAddr) -> bool {
    match peer {
        IpAddr::V4(v4) => v4.is_loopback() || v4.octets()[..3] == HOTSPOT_IP.octets()[..3],
        IpAddr::V6(v6) => v6.is_loopback(),
    }
}

fn respond_result(stream: &mut TcpStream, result: Result<Value, String>) -> std::io::Result<()> {
    match result {
        Ok(value) => respond(stream, 200, "application/json", json!({"ok": true, "result": value}).to_string()),
        Err(error) => respond(stream, 409, "application/json", json!({"ok": false, "error": error}).to_string()),
    }
}

fn respond(stream: &mut TcpStream, code: u16, kind: &str, body: impl AsRef<[u8]>) -> std::io::Result<()> {
    let body = body.as_ref();
    let reason = match code {
        200 => "OK",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        _ => "Error",
    };
    write!(stream, "HTTP/1.1 {code} {reason}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", body.len())?;
    stream.write_all(body)
}

/// The hotspot's name: the last `ssid=` line of the config the vendor's S79hostapd writes at boot.
fn hotspot_ssid() -> Option<String> {
    fs::read_to_string("/tmp/hostapd.conf").ok()?.lines().rev().find_map(|l| l.strip_prefix("ssid=").map(str::to_string))
}

fn read_trim(path: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(path).ok().map(|text| text.trim().to_string())
}

fn read_number(path: impl AsRef<Path>) -> Option<f64> {
    read_trim(path)?.parse().ok()
}

/// A program's stdout; empty when it cannot run.
fn stdout_of(program: &str, args: &[&str]) -> String {
    Command::new(program).args(args).stderr(Stdio::null()).output().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default()
}

/// devfreq `load`: "37@300000000Hz" -> (37 %, 300 MHz).
fn parse_devfreq_load(text: &str) -> Option<(u32, f64)> {
    let (load, hz) = text.trim().split_once('@')?;
    Some((load.trim().parse().ok()?, hz.trim().trim_end_matches("Hz").parse::<f64>().ok()? / 1e6))
}

/// rknpu `load`: "NPU load:  Core0:  9%, Core1: 22%, Core2: 21%," -> [9, 22, 21].
fn parse_npu_load(text: &str) -> Vec<u32> {
    text.split("Core").skip(1).filter_map(|part| part.split(':').nth(1)?.trim().split('%').next()?.trim().parse().ok()).collect()
}

/// bq25790 registers 0x19-0x1b as the regmap file prints them ("19: 01" ...): (ICO input limit mA, IINDPM active).
fn parse_charger(text: &str) -> (Option<u32>, Option<bool>) {
    let register = |name: &str| {
        text.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key.trim() == name).then(|| u32::from_str_radix(value.trim(), 16).ok()).flatten()
        })
    };
    let limit = register("19").zip(register("1a")).map(|(high, low)| ((high % 2) * 256 + low) * 10);
    (limit, register("1b").map(|status| status & 0x80 != 0))
}

/// Registers 0x19-0x21 only: lines of 7 bytes ("19: 01\n"), as robocap-guard's `dd bs=7 skip=25 count=9`.
fn read_charger() -> (Option<u32>, Option<bool>) {
    let mut text = String::new();
    let read = fs::File::open(CHARGER_REGMAP)
        .and_then(|mut file| file.seek(SeekFrom::Start(25 * 7)).and_then(|_| file.take(9 * 7).read_to_string(&mut text)));
    if read.is_err() {
        return (None, None);
    }
    parse_charger(&text)
}

/// One process: pid, name (its `comm`), session, state, the first word of its command line, and the whole line.
struct Process {
    pid: u32,
    name: String,
    session: u32,
    state: char,
    program: String,
    args: String,
}

/// Fields shared by process discovery, identity checks, and session shutdown.
struct Stat {
    name: String,
    state: char,
    session: u32,
}

fn stat(pid: u32) -> Option<Stat> {
    let text = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // comm may contain spaces and parentheses.
    let end = text.rfind(')')?;
    let name = text.get(text.find('(')? + 1..end)?.to_owned();
    let mut rest = text.get(end + 1..)?.split_whitespace();
    let state = rest.next()?.chars().next()?;
    let session = rest.nth(2)?.parse().ok()?;
    Some(Stat { name, state, session })
}

fn processes() -> Vec<Process> {
    let Ok(entries) = fs::read_dir("/proc") else { return Vec::new() };
    entries
        .flatten()
        .filter_map(|entry| {
            let pid: u32 = entry.file_name().to_str()?.parse().ok()?;
            let Stat { name, state, session } = stat(pid)?;
            let raw = fs::read(entry.path().join("cmdline")).ok()?;
            let words: Vec<String> = raw.split(|&b| b == 0).filter(|w| !w.is_empty()).map(|w| String::from_utf8_lossy(w).to_string()).collect();
            let program = words.first()?.clone();
            Some(Process { pid, name, session, state, program, args: words.join(" ") })
        })
        .collect()
}

/// robocap-guard's notion of "busy": transfers, fstrim, or another heavy job, by program name (the first two words of the command
/// line, for a script under an interpreter), so a shell in /root/robocap-live or this panel does not count.
fn busy<'a>(processes: impl IntoIterator<Item = &'a Process>) -> Vec<String> {
    const TRANSFERS: [&str; 10] = ["tar", "gzip", "gunzip", "zcat", "pigz", "unpigz", "scp", "sftp-server", "rsync", "dd"];
    const HEAVY: [&str; 9] = ["nets_bench", "robocap-live", "rknn", "gst-launch", "stress", "fitbench", "cold_bench", "npu-bench", "slam_bench"];
    processes
        .into_iter()
        .filter_map(|p| {
            let names: Vec<&str> = p.args.split(' ').take(2).map(|word| word.rsplit('/').next().unwrap_or_default()).collect();
            let name = names.first().copied().unwrap_or_default();
            let kind = if TRANSFERS.contains(&name) {
                "transfer"
            } else if name == "fstrim" {
                "fstrim"
            } else if names.iter().any(|n| HEAVY.iter().any(|h| n.starts_with(h))) {
                "heavy"
            } else {
                return None;
            };
            Some(format!("{kind} {}: {}", p.pid, p.args.chars().take(120).collect::<String>()))
        })
        .collect()
}

/// The last `max_bytes` of the current run log.
fn log_text(panel: &Panel, max_bytes: u64) -> String {
    let Some(path) = read_trim(panel.root.join("run/live.log")) else { return String::new() };
    let Ok(mut file) = fs::File::open(path) else { return String::new() };
    let length = file.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = file.seek(SeekFrom::Start(length.saturating_sub(max_bytes)));
    let mut bytes = Vec::new();
    let _ = file.read_to_end(&mut bytes);
    String::from_utf8_lossy(&bytes).to_string()
}

fn log_tail(panel: &Panel, lines: usize) -> String {
    let text = log_text(panel, 64 * 1024);
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// robocap-live's newest 1 Hz status line ("[  17.5 s] src 30.4/s ..."; past 999.9 s the bracket has no space).
fn status_line(log: &str) -> Option<&str> {
    log.lines().rev().find(|line| line.contains("] src "))
}

/// The newest log line that starts with `prefix` (after leading spaces).
fn last_line<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    text.lines().rev().find(|line| line.trim_start().starts_with(prefix))
}

/// Structured live health from the newest scheduler line (older binaries omit it).
fn capture_health(log: &str) -> Option<Value> {
    let (_, json) = status_line(log)?.split_once(log_markers::CAPTURE_HEALTH)?;
    serde_json::from_str(json).ok()
}

fn status(panel: &Panel) -> Value {
    let zones = thermal_zones(Path::new("/sys/class/thermal"));
    let thermal: Vec<Value> = zones.iter().map(|(name, c)| json!({"name": name, "c": c})).collect();
    let cpu: Vec<Vec<u64>> = fs::read_to_string("/proc/stat")
        .unwrap_or_default()
        .lines()
        .filter(|line| line.starts_with("cpu") && line.as_bytes().get(3).is_some_and(u8::is_ascii_digit))
        .map(|line| line.split_whitespace().skip(1).take(8).filter_map(|v| v.parse().ok()).collect())
        .collect();
    let policies: Vec<Value> = ["policy0", "policy4", "policy6"]
        .iter()
        .filter_map(|p| {
            let base = format!("/sys/devices/system/cpu/cpufreq/{p}");
            Some(json!({"name": p, "cpus": read_trim(format!("{base}/related_cpus"))?, "mhz": read_number(format!("{base}/scaling_cur_freq"))? / 1e3}))
        })
        .collect();
    let devfreq = |name: &str| -> Value {
        let base = format!("/sys/class/devfreq/{name}");
        match read_trim(format!("{base}/load")).as_deref().and_then(parse_devfreq_load) {
            Some((load, mhz)) => json!({"load": load, "mhz": mhz}),
            None => {
                json!({"load": null, "mhz": read_number(format!("{base}/cur_freq")).map(|hz| hz / 1e6)})
            }
        }
    };
    let supply = |name: &str, field: &str| read_number(format!("/sys/class/power_supply/{name}/{field}"));
    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mem_kb = |key: &str| meminfo.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok());
    let (disk_total, disk_free) = panel.disk.get(|| disk_bytes("/"));
    let iw = panel.wifi_link.get(|| stdout_of("iw", &["dev", "wlan0", "link"]));
    let iw_field = |key: &str| iw.lines().find_map(|l| l.trim().strip_prefix(key).map(|v| v.trim().to_string()));
    let procs = processes();
    let recorder = procs.iter().find(|p| p.name == RECORDER);
    let launcher = procs.iter().find(|p| p.name == LAUNCHER);
    let record = panel.run.snapshot();
    let pid = record.session(&panel.root);
    let running = pid.is_some_and(alive);
    let previous_session = read_trim(panel.root.join("run/live.pid")).and_then(|s| s.parse::<u32>().ok());
    let session_alive = running || previous_session.is_some_and(|session| procs.iter().any(|p| p.session == session));
    if vendor_orphaned(launcher.map(|p| p.state), session_alive, record.owner)
        && let Ok(_lease) = handoff::lock(&panel.root)
        && let Some(launcher) = launcher
    {
        match handoff::signal(launcher.pid as i32, libc::SIGCONT) {
            Ok(()) => eprintln!("robocap-panel: resumed orphaned vendor launcher {}", launcher.pid),
            Err(error) => eprintln!("robocap-panel: {error}"),
        }
    }
    let hottest = zones.iter().map(|(_, c)| *c).reduce(f64::max);
    let state = DeviceState::read(pid.filter(|_| running), &procs, disk_free, hottest);
    let log = log_text(panel, 32 * 1024);
    let live_bin = panel.run_config.live_bin(&panel.root);
    let live_running = running && pid.is_some_and(|session| !live_processes(&procs, &live_bin, session).is_empty());
    let ended = log.contains(log_markers::STOPPING) || log.contains(log_markers::CAPTURE_STOPPED) || log.contains(RUN_ENDED);
    let run_phase =
        if matches!(record.owner, Owner::Starting { .. }) { Phase::Starting } else { phase(running, live_running, record.stopping() || ended) };
    let checks = checks(&state);
    let uptime = read_trim("/proc/uptime").and_then(|u| u.split_whitespace().next()?.parse::<f64>().ok());
    json!({
        "time": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0),
        "uptime_s": uptime,
        "host": read_trim("/proc/sys/kernel/hostname"),
        "device": fs::read_to_string(panel.root.join("rig.json")).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()).and_then(|r| r.get("device").cloned()),
        "thermal": thermal,
        "cpu": cpu,
        "cpufreq": policies,
        "npu": {"load": parse_npu_load(&read_trim("/sys/kernel/debug/rknpu/load").unwrap_or_default()), "mhz": read_number("/sys/kernel/debug/rknpu/freq").map(|hz| hz / 1e6), "mv": read_number("/sys/kernel/debug/rknpu/volt").map(|uv| uv / 1e3)},
        "gpu": devfreq("fb000000.gpu"),
        "ddr": devfreq("dmc"),
        "vpu": [devfreq("fdbd0000.rkvenc-core"), devfreq("fdbe0000.rkvenc-core")],
        "power": {
            "battery_v": state.battery_v,
            "battery_a": supply("bq25790-battery", "current_now").map(|ua| ua / 1e6),
            "input_v": supply("bq25790-charger", "voltage_now").map(|uv| uv / 1e6),
            "input_a": supply("bq25790-charger", "current_now").map(|ua| ua / 1e6),
            "status": read_trim("/sys/class/power_supply/bq25790-charger/status"),
            "input_limit_ma": state.input_limit_ma,
            "iindpm": state.iindpm,
        },
        "mem_kb": {"total": mem_kb("MemTotal:"), "available": mem_kb("MemAvailable:")},
        "disk": {"total": disk_total, "free": disk_free},
        "net": {
            "tx_bytes": read_number("/sys/class/net/wlan0/statistics/tx_bytes"),
            "rx_bytes": read_number("/sys/class/net/wlan0/statistics/rx_bytes"),
            "signal": iw_field("signal:"), "tx_bitrate": iw_field("tx bitrate:"),
        },
        "vendor": {
            "recorder_pid": recorder.map(|p| p.pid),
            "launcher_state": launcher.map(|p| if p.state == 'T' { "paused (our run)" } else { "running" }),
        },
        "limits": {
            "min_free_bytes": MIN_FREE_BYTES,
            "min_input_limit_ma": MIN_INPUT_LIMIT_MA,
            "min_vbat_v": MIN_VBAT_V,
            "max_start_temp_c": MAX_START_TEMP_C,
            "warn_temp_c": WARN_TEMP_C,
            "stop_temp_c": STOP_TEMP_C,
        },
        "checks": {"refusals": checks.refusals, "warnings": checks.warnings},
        "run": {
            "running": running,
            "phase": run_phase.as_str(),
            "pid": pid,
            "cmd": read_trim(panel.root.join("run/live.cmd")),
            "log": read_trim(panel.root.join("run/live.log")),
            "status": status_line(&log),
            "capture": capture_health(&log),
            "power": last_line(&log, "power:"),
            "threads": last_line(&log, "threads:"),
            "live": last_line(&log, "robocap-live: camera fps").or_else(|| last_line(&log, log_markers::CAPTURE_STOPPED)),
            "handoff": last_line(&log, "[handoff"),
            "error": last_line(&log, "Error:"),
            "last_exit": record.last_exit,
            "save_rrd": record.last_save_rrd,
            "request": record.last_request,
        },
    })
}

fn vendor_orphaned(state: Option<char>, session_alive: bool, owner: Owner) -> bool {
    state == Some('T') && !session_alive && owner == Owner::Nobody
}

/// `df -k <path>`: (total, free) bytes.
fn disk_bytes(path: &str) -> (Option<u64>, Option<u64>) {
    let output = stdout_of("df", &["-k", path]);
    let fields: Vec<u64> = output.lines().nth(1).map(|l| l.split_whitespace().skip(1).take(3).filter_map(|v| v.parse().ok()).collect()).unwrap_or_default();
    (fields.first().map(|k| k * 1024), fields.get(2).map(|k| k * 1024))
}

/// Read every thermal zone; a failed zone must not hide later ones.
fn thermal_zones(root: &Path) -> Vec<(String, f64)> {
    let mut zones: Vec<_> = fs::read_dir(root).into_iter().flatten().flatten()
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("thermal_zone"))
        .filter_map(|entry| {
            let temperature = read_number(entry.path().join("temp"))? / 1000.0;
            if !temperature.is_finite() { return None; }
            let name = read_trim(entry.path().join("type")).unwrap_or_else(|| entry.file_name().to_string_lossy().into_owned());
            Some((name, temperature))
        }).collect();
    zones.sort_by(|a, b| a.0.cmp(&b.0));
    zones
}

/// The hottest readable thermal zone, °C; None refuses a start.
fn hottest_c() -> Option<f64> {
    thermal_zones(Path::new("/sys/class/thermal")).into_iter().map(|(_, c)| c).reduce(f64::max)
}

/// What start's checks look at.
#[derive(Clone, Debug)]
struct DeviceState {
    run_going: bool,
    /// [`busy`]'s list.
    busy: Vec<String>,
    input_limit_ma: Option<u32>,
    iindpm: Option<bool>,
    battery_v: Option<f64>,
    hottest_c: Option<f64>,
    disk_free: Option<u64>,
}

impl DeviceState {
    /// The charger and battery read now; the rest from the caller, which already has it (`run`: the session of the run that is
    /// going). The run's own processes (its session: the supervisor, robocap-live and its encoders) do not make the cap busy.
    fn read(run: Option<u32>, processes: &[Process], disk_free: Option<u64>, hottest_c: Option<f64>) -> Self {
        let (input_limit_ma, iindpm) = read_charger();
        Self {
            run_going: run.is_some(),
            busy: busy(processes.iter().filter(|p| run.is_none_or(|session| p.session != session))),
            input_limit_ma,
            iindpm,
            battery_v: read_number("/sys/class/power_supply/bq25790-battery/voltage_now").map(|uv| uv / 1e6),
            hottest_c,
            disk_free,
        }
    }
}

/// Start's rules: a busy cap, a low battery, a hot SoC or a full disk refuse; low charger input only warns (the battery then
/// carries part of the load, so the run should be short).
fn checks(state: &DeviceState) -> Checks {
    let mut checks = Checks::default();
    if state.run_going {
        checks.refusals.push("a run is already going (stop it first)".to_string());
    }
    checks.refusals.extend(state.busy.iter().map(|b| format!("busy: {b}")));
    match state.input_limit_ma {
        Some(ma) if ma < MIN_INPUT_LIMIT_MA => checks.warnings.push(format!(
            "charger input limit {ma} mA is below {MIN_INPUT_LIMIT_MA} mA: the battery carries part of the load, keep the run short \
             (after a USB replug, a reboot restores 2.3 A)"
        )),
        None => checks.warnings.push("cannot read the charger's input limit".to_string()),
        _ => {}
    }
    if state.iindpm == Some(true) {
        checks.warnings.push("the charger is in input current regulation: the battery carries part of the load".to_string());
    }
    if let Some(volts) = state.battery_v
        && volts < MIN_VBAT_V
    {
        checks.refusals.push(format!("battery {volts:.2} V is below {MIN_VBAT_V} V"));
    }
    let Some(hottest) = state.hottest_c else {
        checks.refusals.push("cannot read any thermal zone".into());
        return checks;
    };
    if hottest >= MAX_START_TEMP_C {
        checks.refusals.push(format!("SoC {:.1} °C: a run starts below {MAX_START_TEMP_C} °C", hottest));
    }
    if hottest >= WARN_TEMP_C {
        checks.warnings.push(format!(
            "SoC {:.1} °C: the kernel throttles from {WARN_TEMP_C} °C (slower SLAM and hands); a run stops at {STOP_TEMP_C} °C",
            hottest
        ));
    }
    if state.disk_free.is_some_and(|free| free < MIN_FREE_BYTES) {
        checks.refusals.push(format!("less than {} GiB free on /", MIN_FREE_BYTES >> 30));
    }
    checks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wifi_changes_come_only_from_the_hotspot_or_the_cap() {
        for (peer, allowed) in [
            ("192.168.11.73", true),
            ("127.0.0.1", true),
            ("::1", true),
            ("192.168.1.72", false),
            ("192.168.110.5", false),
            ("fe80::1", false),
        ] {
            assert_eq!(may_change_wifi(peer.parse().unwrap()), allowed, "{peer}");
        }
    }

    #[test]
    fn thermal_scan_skips_failures_and_keeps_later_hot_zones() -> std::io::Result<()> {
        let root = std::env::temp_dir().join(format!("panel-thermal-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        assert!(thermal_zones(&root).is_empty());
        for (zone, reading) in [(0, None), (1, Some("NaN")), (2, Some("95000")), (20, Some("96000"))] {
            let directory = root.join(format!("thermal_zone{zone}"));
            fs::create_dir_all(&directory)?;
            if let Some(reading) = reading { fs::write(directory.join("temp"), reading)?; }
        }
        assert_eq!(thermal_zones(&root), [("thermal_zone2".into(), 95.0), ("thermal_zone20".into(), 96.0)]);
        fs::remove_dir_all(root)
    }

    #[test]
    fn only_an_orphaned_paused_vendor_may_resume() {
        assert!(vendor_orphaned(Some('T'), false, Owner::Nobody));
        assert!(!vendor_orphaned(Some('T'), true, Owner::Nobody));
        assert!(!vendor_orphaned(Some('S'), false, Owner::Nobody));
        assert!(!vendor_orphaned(Some('T'), false, Owner::Starting { cancel: false }));
    }

    #[test]
    fn device_files_parse_as_the_cap_writes_them() {
        assert_eq!(parse_devfreq_load("37@300000000Hz"), Some((37, 300.0)));
        assert_eq!(parse_devfreq_load("garbage"), None);
        assert_eq!(parse_npu_load("NPU load:  Core0:  9%, Core1: 22%, Core2: 21%,"), vec![9, 22, 21]);
        // Cap B, 2026-10-01 16:5x: robocap-guard read 2610 mA, IINDPM 0 from these registers.
        assert_eq!(parse_charger("19: 01\n1a: 05\n1b: 0f\n1c: e7\n"), (Some(2610), Some(false)));
        assert_eq!(parse_charger("19: 00\n1a: 32\n1b: 8f\n"), (Some(500), Some(true)));
    }

    #[test]
    fn low_charger_input_only_warns_and_a_low_battery_refuses() {
        let quiet = DeviceState {
            run_going: false,
            busy: Vec::new(),
            input_limit_ma: Some(2610),
            iindpm: Some(false),
            battery_v: Some(8.2),
            hottest_c: Some(43.0),
            disk_free: Some(5 << 30),
        };
        assert_eq!(checks(&quiet), Checks::default());
        // Cap B after a USB replug: 500 mA and the battery helping.
        let low_input = checks(&DeviceState { input_limit_ma: Some(500), iindpm: Some(true), ..quiet.clone() });
        assert_eq!((low_input.refusals.len(), low_input.warnings.len()), (0, 2), "{low_input:?}");
        assert!(low_input.warnings[0].contains("500 mA"), "{low_input:?}");
        let unreadable = checks(&DeviceState { input_limit_ma: None, iindpm: None, ..quiet.clone() });
        assert_eq!((unreadable.refusals.len(), unreadable.warnings.len()), (0, 1), "{unreadable:?}");
        for refused in [
            DeviceState { battery_v: Some(7.8), ..quiet.clone() },
            DeviceState { hottest_c: Some(75.0), ..quiet.clone() },
            DeviceState { disk_free: Some(1 << 29), ..quiet.clone() },
            DeviceState { busy: vec!["transfer 812: tar -xf -".into()], ..quiet.clone() },
            DeviceState { run_going: true, ..quiet.clone() },
        ] {
            let result = checks(&refused);
            assert_eq!((result.refusals.len(), result.warnings.len()), (1, 0), "{refused:?} -> {result:?}");
        }
    }

    #[test]
    fn only_this_page_may_post() {
        assert!(same_origin(None, Some("192.0.2.10:8090")), "curl");
        assert!(same_origin(Some("http://192.0.2.10:8090"), Some("192.0.2.10:8090")));
        assert!(!same_origin(Some("https://evil.example"), Some("192.0.2.10:8090")));
    }

    #[test]
    fn a_cached_fact_is_read_again_only_once_it_is_old() {
        let reads = std::cell::Cell::new(0);
        let read = || {
            reads.set(reads.get() + 1);
            reads.get()
        };
        let fresh = Cached::new(Duration::from_secs(60));
        assert_eq!((fresh.get(read), fresh.get(read)), (1, 1));
        let stale = Cached::new(Duration::ZERO);
        assert_eq!((stale.get(read), stale.get(read)), (2, 3));
    }

    #[test]
    fn capture_health_survives_status_parsing_and_marks_recovery() {
        let log = "[   1.0 s] src 0/s | capture_health {\"capture_sync\":\"out_of_sync\",\"capture_resyncs\":1,\"capture_out_of_sync_s\":2.5,\"complete_frameset_hz\":0.0}\n[   2.0 s] src 0/s | capture_health {\"capture_sync\":\"resyncing\",\"capture_resyncs\":2,\"capture_out_of_sync_s\":3.5,\"complete_frameset_hz\":0.0}\n";
        let health = capture_health(log).unwrap();
        assert_eq!(health["capture_sync"], "resyncing");
        assert_eq!(health["capture_resyncs"], 2);
        assert_eq!(health["capture_out_of_sync_s"], 3.5);
        assert!(capture_health("old binary: no health fields").is_none());
    }

    #[test]
    fn the_status_line_is_the_newest_one() {
        let log = "[   1.0 s] src 30/s a\n           power: x\n[   2.0 s] src 30/s b\nrobocap-live: camera fps [30] live: 5.0 s\n";
        assert_eq!(status_line(log).map(|l| l.contains(" b")), Some(true));
        assert_eq!(last_line(log, "power:").map(str::trim), Some("power: x"));
        // A 30-minute run: from 1000 s on the bracket has no space, and the supervisor's lines come after the last status line.
        let long = "[ 999.5 s] src 30/s a\n[1800.5 s] src 29/s b\n[handoff 23:38:33] run: exit status: 0\n";
        assert_eq!(status_line(long).map(|l| l.starts_with("[1800.5 s]")), Some(true));
    }

    #[test]
    fn cli_rejects_bad_thermal_cap_and_numeric_flag_values() {
        let s = |xs: &[&str]| xs.iter().map(|v| (*v).to_string()).collect::<Vec<_>>();
        assert!(parse_cli_args(&s(&["--max-npu-hz", "5e8"])).is_err());
        assert!(parse_cli_args(&s(&["--max-npu-hz", "0"])).is_err());
        assert!(parse_cli_args(&s(&["--max-a76-khz", "fast"])).is_err());
        assert!(parse_cli_args(&s(&["--save-min-free-gib", "NaN"])).is_err());
        assert!(parse_cli_args(&s(&["--grpc-server-port", "0"])).is_err());
        assert!(parse_cli_args(&s(&["--port"])).is_err());
        let ok = parse_cli_args(&s(&["--max-npu-hz", "500000000", "--grpc-server-port", "9877"])).unwrap();
        assert_eq!(ok.run_config.max_npu_hz, Some(500_000_000));
        assert_eq!(ok.run_config.grpc_server_port, Some(9877));
        assert_eq!(ok.run_config.save_min_free_gib, 4.0);
    }
}
