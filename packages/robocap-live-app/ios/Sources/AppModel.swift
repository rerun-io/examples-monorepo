import Combine
import Darwin
import Foundation
import SwiftUI
import UIKit

/// Binds the full-screen Rerun viewer (on the cap's Tee gRPC server), Cap B's run control API, a CADisplayLink FPS
/// monitor, and a 2 s structured console log (`METRICS ...` + `RRPROBE <json>`).
@MainActor
final class AppModel: ObservableObject {
    // Launch arguments: --cap-url http://192.168.1.218:8091, --grpc-url rerun+http://192.168.1.218:9877/proxy,
    // --decoder prefer_hardware|auto|prefer_software, --mem 512MB, --layout phone|full, --auto-start-cap,
    // --duration-s N.
    @Published var capPanelURL: String = "http://192.168.1.218:8091"
    @Published var grpcURL: String = ""
    @Published var optHands: Bool = true
    @Published var optSlamHz: Int = 15
    @Published var optVideoMbps: Double = 2.5

    @Published var capStatus: CapStatusSnapshot = CapStatusSnapshot()
    @Published var controlBusy: Bool = false
    @Published var controlMessage: String = ""
    @Published var viewerURL: URL? = nil
    @Published var viewerReload: Int = 0
    @Published var viewerReconnect: Int = 0
    @Published var rerunMetrics: RerunViewerMetrics = RerunViewerMetrics()
    @Published var appMemoryMB: Double = 0

    let fpsMonitor = DisplayFPSMonitor()

    private let capClient = CapPanelClient()
    private var localServer: LocalViewerServer?
    private var pollTask: Task<Void, Never>?
    private var metricsTask: Task<Void, Never>?
    private var cancellables: Set<AnyCancellable> = []
    private let startedAt = Date()
    private var autoStartCap = false
    private var durationS = 0
    private var decoder = "prefer_hardware"
    /// The web viewer's memory limit: past it the viewer purges the oldest data on every frame, and at 192 MB (the WASM
    /// heap's own ~100 MB plus ~1 min of the six 1080p streams) the iPad's display fell from 60 to 30 fps.
    private var memoryLimit = "512MB"
    /// iOS 26 WebKit (iPhone 12 mini, iOS 26.5.2) fails `queue.submit` validation for Rerun's view rendering: WebGPU draws
    /// the UI but every view stays black. iPadOS 27.2 draws WebGPU correctly. So below iOS 27 the viewer runs on WebGL.
    private var backend: String? = ProcessInfo.processInfo.operatingSystemVersion.majorVersion < 27 ? "webgl" : nil
    /// "phone" activates DataForge's phone blueprint (bundled robocap-phone.rbl); "full" keeps the recording's own layout.
    private var layout: String = UIDevice.current.userInterfaceIdiom == .phone ? "phone" : "full"
    private var backgroundedAt: Date? = nil

    init() {
        parseLaunchArgs()
        fpsMonitor.objectWillChange
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)
    }

    private func parseLaunchArgs() {
        let args = ProcessInfo.processInfo.arguments
        func valueAfter(_ flag: String) -> String? {
            guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
            return args[idx + 1]
        }
        if let v = valueAfter("--cap-url") { capPanelURL = v }
        if let v = valueAfter("--grpc-url") { grpcURL = v }
        if let v = valueAfter("--decoder") { decoder = v }
        if let v = valueAfter("--mem") { memoryLimit = v }
        if let v = valueAfter("--backend") { backend = v }
        if let v = valueAfter("--layout") { layout = v }
        if let v = valueAfter("--video-mbps"), let d = Double(v) { optVideoMbps = d }
        if let v = valueAfter("--slam-hz"), let hz = Int(v) { optSlamHz = hz }
        if let v = valueAfter("--duration-s"), let s = Int(v) { durationS = s }
        if args.contains("--no-hands") { optHands = false }
        if args.contains("--auto-start-cap") { autoStartCap = true }
        if grpcURL.isEmpty, let host = URL(string: capPanelURL)?.host {
            grpcURL = "rerun+http://\(host):9877/proxy"
        }
    }

    func boot() async {
        fpsMonitor.start()
        if let srv = LocalViewerServer(bundleSubdir: "viewer") {
            do {
                let port = try await srv.start()
                localServer = srv
                var items = [
                    URLQueryItem(name: "grpc", value: grpcURL),
                    URLQueryItem(name: "decoder", value: decoder),
                    URLQueryItem(name: "mem", value: memoryLimit),
                    URLQueryItem(name: "layout", value: layout),
                ]
                if let backend { items.append(URLQueryItem(name: "backend", value: backend)) }
                var comps = URLComponents(string: "http://127.0.0.1:\(port)/viewer.html")
                comps?.queryItems = items
                // `+` in `rerun+http` must stay literal for URLSearchParams.
                let query = comps?.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
                comps?.percentEncodedQuery = query
                viewerURL = comps?.url
                print("VIEWER url=\(viewerURL?.absoluteString ?? "-")")
            } catch {
                print("LocalViewerServer failed: \(error)")
            }
        }
        startCapPolling()
        startMetricsLogging()
        if autoStartCap {
            await startCapRun()
        }
    }

    func onViewerMetrics(_ m: RerunViewerMetrics) {
        rerunMetrics = m
        print("RRPROBE \(m.json)")
        fflush(stdout)
    }

    /// This process's physical memory footprint (`task_vm_info.phys_footprint`), MiB. WebKit's WebContent and GPU
    /// processes are separate; the viewer page reports its Wasm memory itself.
    static func currentMemoryMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
        let kr: kern_return_t = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        return Double(info.phys_footprint) / (1024.0 * 1024.0)
    }

    func handleScenePhase(_ phase: ScenePhase) {
        switch phase {
        case .background:
            backgroundedAt = Date()
            print("APP_LIFECYCLE phase=background")
            fflush(stdout)
        case .active:
            guard let since = backgroundedAt else { return }
            backgroundedAt = nil
            let away = Date().timeIntervalSince(since)
            print(String(format: "APP_LIFECYCLE phase=active_resume away_s=%.1f", away))
            fflush(stdout)
            // Kick the page's gRPC reconnect probe immediately on resume; only reload the whole WebView if away > 5 s
            // and the viewer page never reported ready.
            viewerReconnect += 1
            if away > 5 && !rerunMetrics.ready {
                viewerReload += 1
            }
        default:
            break
        }
    }

    func startCapRun() async {
        controlBusy = true
        controlMessage = "Starting..."
        let opts = CapStartOptions(
            hands: optHands,
            slamHz: optSlamHz,
            videoBps: Int(optVideoMbps * 1_000_000),
            durationSeconds: durationS
        )
        let res = await capClient.startRun(baseURL: capPanelURL, options: opts)
        controlMessage = res.message
        controlBusy = false
        print("CAP_CONTROL action=start ok=\(res.ok) msg=\(res.message)")
        fflush(stdout)
        if res.ok {
            viewerReconnect += 1
        }
    }

    func stopCapRun() async {
        controlBusy = true
        controlMessage = "Stopping..."
        let res = await capClient.stopRun(baseURL: capPanelURL)
        controlMessage = res.message
        controlBusy = false
        print("CAP_CONTROL action=stop ok=\(res.ok) msg=\(res.message)")
        fflush(stdout)
    }

    private func startCapPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            var wasRunning = false
            while !Task.isCancelled {
                guard let self else { return }
                let snap = await self.capClient.fetchStatus(baseURL: self.capPanelURL)
                self.capStatus = snap
                if snap.running && !wasRunning {
                    self.viewerReconnect += 1
                }
                wasRunning = snap.running
                try? await Task.sleep(for: .milliseconds(1500))
            }
        }
    }

    private func startMetricsLogging() {
        metricsTask?.cancel()
        metricsTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                guard let self else { return }
                self.appMemoryMB = Self.currentMemoryMB()
                let m = self.rerunMetrics
                print(
                    String(
                        format: "METRICS t=%.1f ui_fps=%.1f mem_mb=%.1f rr_fps=%.1f rr_fps_p5=%.1f rr_dec_s=%.0f rr_dec_lat_ms=%.1f rr_copy_ms=%.2f rr_copy_busy=%.1f rr_mbit=%.2f rr_wasm_mb=%.1f rr_behind=%.2f rr_webgpu=%d cap_phase=%@ cap_temp=%.1f",
                        Date().timeIntervalSince(self.startedAt),
                        self.fpsMonitor.fps,
                        self.appMemoryMB,
                        m.fps, m.fpsP5, m.decodesPerS, m.decodeLatencyMsP50, m.copyMsP50, m.copyBusyPct, m.ingestMbitS,
                        m.wasmMemMB, m.behindS, m.webgpu ? 1 : 0,
                        self.capStatus.phase,
                        self.capStatus.maxTempC
                    )
                )
                fflush(stdout)
            }
        }
    }
}
