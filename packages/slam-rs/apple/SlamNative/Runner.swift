import Foundation

private struct ReplayRequest: Encodable {
    let config: String
    let backend: String
    let outCsv: String
    let threads: Int?
    let catalog: SlamCatalogConfig?
    let clipDir: String?
    let paceFps: Double?
    let maxFrames: Int?

    enum CodingKeys: String, CodingKey {
        case config, backend, threads, catalog
        case outCsv = "out_csv"
        case clipDir = "clip_dir"
        case paceFps = "pace_fps"
        case maxFrames = "max_frames"
    }
}

/// Runs one replay through the Rust C ABI on a background thread and publishes progress for the UI.
@MainActor
final class Runner: ObservableObject {
    @Published var lines: [String] = []
    @Published var frames: UInt64 = 0
    @Published var tracked: UInt64 = 0
    @Published var lastTrackMs: Double = 0
    @Published var footprint: (Double, Double) = (0, 0)
    @Published var thermal = Device.thermal()
    @Published var running = false
    private var timer: Timer?

    func log(_ line: String) {
        print(line)
        fflush(stdout)
        lines.append(line)
    }

    func start(_ launch: Launch) {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let stamp = Int(Date().timeIntervalSince1970)
        let label = launch.segment ?? launch.clip
        let runDir = docs.appendingPathComponent("runs/\(label)-\(launch.backend)-\(stamp)")
        try? FileManager.default.createDirectory(at: runDir, withIntermediateDirectories: true)
        let bundled = Bundle.main.url(forResource: (launch.config as NSString).deletingPathExtension, withExtension: "json")
        let docsConfig = docs.appendingPathComponent(launch.config)
        let config = FileManager.default.fileExists(atPath: docsConfig.path) ? docsConfig : bundled
        let catalog: SlamCatalogConfig?
        let clipDir: String?
        if let url = launch.catalogUrl, let ds = launch.dataset, let seg = launch.segment {
            catalog = SlamCatalogConfig(
                url: url,
                dataset: ds,
                segment: seg,
                downscale: launch.downscale,
                cameras: launch.cameras,
                imuNoise: launch.imuNoise,
                imuTimeShiftNs: launch.imuTimeShiftNs
            )
            clipDir = nil
        } else {
            catalog = nil
            clipDir = docs.appendingPathComponent("clips/\(launch.clip)").path
        }
        let request = ReplayRequest(
            config: config?.path ?? docsConfig.path,
            backend: launch.backend,
            outCsv: runDir.appendingPathComponent("poses.csv").path,
            threads: launch.threads,
            catalog: catalog,
            clipDir: clipDir,
            paceFps: launch.paceFps,
            maxFrames: launch.maxFrames
        )
        guard let json = SlamConfig.encodeJSON(request) else { return }
        let thermalStart = Device.thermal()
        log("SLAMIOS start target=\(label) backend=\(launch.backend) threads=\(launch.threads.map(String.init) ?? "auto") pace=\(launch.paceFps.map { String($0) } ?? "max") metal_device=\"\(Device.gpuName())\" thermal=\(thermalStart)")
        running = true
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.poll() }
        }
        let autoquit = launch.autoquit
        Thread.detachNewThread { [weak self] in
            let out = slam_ios_replay(json)
            let text = out.map { String(cString: $0) } ?? "{\"error\":\"null\"}"
            slam_ios_free(out)
            Task { @MainActor in
                guard let self else { return }
                self.poll()
                self.timer?.invalidate()
                self.running = false
                try? text.write(to: runDir.appendingPathComponent("result.json"), atomically: true, encoding: .utf8)
                let fp = Device.footprintMB()
                let summary: String
                if let obj = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any],
                   let ok = obj["ok"] as? [String: Any] {
                    summary = self.describe(ok)
                } else {
                    summary = "SLAMIOS error \(text)"
                }
                self.log(summary)
                self.log(String(format: "SLAMIOS device peak_phys_mb=%.1f end_phys_mb=%.1f thermal_start=%@ thermal_end=%@ run_dir=%@",
                                fp.1, fp.0, thermalStart, Device.thermal(), runDir.lastPathComponent))
                if autoquit {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2) { exit(summary.hasPrefix("SLAMIOS error") ? 1 : 0) }
                }
            }
        }
    }

    func describe(_ s: [String: Any]) -> String {
        func num(_ v: Any?) -> String { (v as? NSNumber).map { String(format: "%.2f", $0.doubleValue) } ?? "nan" }
        let track = s["track_ms"] as? [String: Any] ?? [:]
        let front = s["frontend_ms"] as? [String: Any] ?? [:]
        return "SLAMIOS summary lane=\(s["lane"] ?? "?") adapter=\"\(s["adapter"] ?? "?")\" tracked=\(s["tracked"] ?? "?")/\(s["framesets"] ?? "?") "
            + "wall_s=\(num(s["wall_s"])) finish_map_s=\(num(s["finish_map_s"])) e2e_fps=\(num(s["e2e_fps"])) fps=\(num(s["fps"])) "
            + "first_track_s=\(num(s["first_track_s"])) track_ms p50=\(num(track["p50"])) p95=\(num(track["p95"])) "
            + "frontend_ms mean=\(num(front["mean"])) p95=\(num(front["p95"])) "
            + "fetch_s=\(num(s["catalog_fetch_s"])) io_wait_s=\(num(s["io_read_s"])) resets=\((s["resets"] as? [Any])?.count ?? 0)"
    }

    private func poll() {
        var p = [UInt64](repeating: 0, count: 3)
        slam_ios_progress(&p)
        frames = p[0]
        tracked = p[1]
        lastTrackMs = Double(p[2]) / 1000
        footprint = Device.footprintMB()
        thermal = Device.thermal()
    }
}
