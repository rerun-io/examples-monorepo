import Darwin
import Foundation
import SwiftUI
import UIKit

@MainActor
final class AppModel: ObservableObject {
    @Published var capStatus = CapStatusSnapshot()
    @Published var controlBusy = false
    @Published var controlMessage = ""
    @Published var viewerURL: URL?
    @Published var viewerReload = 0
    @Published var viewerReconnect = 0
    @Published var rerunMetrics = RerunViewerMetrics()

    private let startedAt = Date()
    private var localServer: LocalViewerServer?
    private var pollTask: Task<Void, Never>?
    private var backgroundedAt: Date?

    private let capPanelURL, grpcURL, decoder, memoryLimit, layout, startForm: String
    // Below iOS 27 WebKit WebGPU fails view `queue.submit` validation, leaving views black.
    private let backend: String?
    private let autoStartCap: Bool

    init() {
        let args = ProcessInfo.processInfo.arguments
        let arg = { (flag: String) -> String? in
            args.firstIndex(of: flag).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }
        }
        capPanelURL = arg("--cap-url") ?? "http://192.168.1.218:8091"
        grpcURL = arg("--grpc-url") ?? URL(string: capPanelURL)?.host.map { "rerun+http://\($0):9877/proxy" } ?? ""
        decoder = arg("--decoder") ?? "prefer_hardware"
        // Past memoryLimit the viewer purges every frame; at 192 MB the iPad fell from 60 to 30 fps.
        memoryLimit = arg("--mem") ?? "512MB"
        backend = arg("--backend") ?? (ProcessInfo.processInfo.operatingSystemVersion.majorVersion < 27 ? "webgl" : nil)
        layout = arg("--layout") ?? (UIDevice.current.userInterfaceIdiom == .phone ? "phone" : "full")
        let videoBps = Int((arg("--video-mbps").flatMap(Double.init) ?? 2.5) * 1_000_000)
        let hands = args.contains("--no-hands") ? "off" : "on"
        let slamHz = arg("--slam-hz").flatMap(Int.init) ?? 15
        let durationS = arg("--duration-s").flatMap(Int.init) ?? 0
        startForm = "video_bps=\(videoBps)&hands=\(hands)&slam_hz=\(slamHz)&duration_s=\(durationS)"
        autoStartCap = args.contains("--auto-start-cap")
    }

    func boot() async {
        if let srv = LocalViewerServer(), let port = try? await srv.start() {
            localServer = srv
            var comps = URLComponents(string: "http://127.0.0.1:\(port)/viewer.html")
            comps?.queryItems = [("grpc", grpcURL), ("decoder", decoder), ("mem", memoryLimit), ("layout", layout)]
                .map(URLQueryItem.init) + (backend.map { [URLQueryItem(name: "backend", value: $0)] } ?? [])
            // `+` in `rerun+http` must stay literal for URLSearchParams.
            if let q = comps?.percentEncodedQuery { comps?.percentEncodedQuery = q.replacingOccurrences(of: "+", with: "%2B") }
            viewerURL = comps?.url
            print("VIEWER url=\(viewerURL?.absoluteString ?? "-")")
        }
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            var wasRunning = false
            while !Task.isCancelled, let self {
                let snap = await CapPanelClient.fetchStatus(baseURL: self.capPanelURL)
                if snap != self.capStatus { self.capStatus = snap }
                if snap.running && !wasRunning { self.viewerReconnect += 1 }
                wasRunning = snap.running
                try? await Task.sleep(for: .milliseconds(1500))
            }
        }
        if autoStartCap { await startCapRun() }
    }

    func onViewerMetrics(_ m: RerunViewerMetrics) {
        rerunMetrics = m
        print("RRPROBE \(m.json)")
        print(String(
            format: "METRICS t=%.1f ui_fps=%.1f mem_mb=%.1f rr_fps=%.1f rr_fps_p5=%.1f rr_dec_s=%.0f rr_dec_lat_ms=%.1f rr_copy_ms=%.2f rr_copy_busy=%.1f rr_mbit=%.2f rr_wasm_mb=%.1f rr_behind=%.2f rr_webgpu=%d cap_phase=%@ cap_temp=%.1f",
            Date().timeIntervalSince(startedAt), m.fps, Self.currentMemoryMB(),
            m.fps, m.fpsP5, m.decodesPerS, m.decodeLatencyMsP50, m.copyMsP50, m.copyBusyPct,
            m.ingestMbitS, m.wasmMemMB, m.behindS, m.webgpu ? 1 : 0, capStatus.phase, capStatus.maxTempC
        ))
        fflush(stdout)
    }

    func handleScenePhase(_ phase: ScenePhase) {
        if phase == .background {
            backgroundedAt = Date()
            print("APP_LIFECYCLE phase=background"); fflush(stdout)
        } else if phase == .active, let since = backgroundedAt {
            backgroundedAt = nil
            let away = Date().timeIntervalSince(since)
            print(String(format: "APP_LIFECYCLE phase=active_resume away_s=%.1f", away)); fflush(stdout)
            viewerReconnect += 1
            if away > 5 && !rerunMetrics.ready { viewerReload += 1 }
        }
    }

    func startCapRun() async {
        await runControl("start", path: "/api/start", form: startForm, busy: "Starting...", ok: "Started")
    }

    func stopCapRun() async {
        await runControl("stop", path: "/api/stop", form: "", busy: "Stopping...", ok: "Stopping...")
    }

    private func runControl(_ action: String, path: String, form: String, busy: String, ok: String) async {
        controlBusy = true; controlMessage = busy
        let res = await CapPanelClient.post(baseURL: capPanelURL, path: path, form: form, okMessage: ok)
        controlMessage = res.message; controlBusy = false
        print("CAP_CONTROL action=\(action) ok=\(res.ok) msg=\(res.message)"); fflush(stdout)
        if action == "start" && res.ok { viewerReconnect += 1 }
    }

    private static func currentMemoryMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576.0 : 0
    }
}
