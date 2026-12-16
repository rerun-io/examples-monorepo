import SwiftUI
import UIKit

private func takeJSON(_ text: UnsafeMutablePointer<CChar>?) -> [String: Any] {
    guard let text else { return [:] }
    defer { slam_ios_free(text) }
    let data = Data(String(cString: text).utf8)
    return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
}

private func log(_ line: String) {
    FileHandle.standardError.write(Data((line + "\n").utf8))
}

private func flagValue(_ args: [String], _ flag: String) -> String? {
    guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
    return args[i + 1]
}

private func normalizeRerunUrl(_ raw: String, suffix: String = "") -> String {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return "" }
    if trimmed.contains("://") { return trimmed }
    return "rerun+http://\(trimmed)\(suffix)"
}

/// Top-bar controller for both modes:
/// 1. Live: iPad rear wide camera + CoreMotion 100 Hz IMU, slam-rs only or side by side with ARKit.
/// 2. Catalog: direct rerun+http streaming of any exoego:v2 segment (EuRoC stereo, ARKitScenes mono, or custom).
@MainActor
final class RunModel: ObservableObject {
    enum Source: String, CaseIterable {
        case live = "Live"
        case catalog = "Catalog"
    }

    enum CatalogPreset: String, CaseIterable {
        case euroc = "EuRoC MH_01"
        case arkitscenes = "ARKit 41126458"
        case custom = "Custom"
    }

    @Published var source: Source = .live
    @Published var withARKit = false
    @Published var preset: CatalogPreset = .euroc
    @Published var catalogHost = ProcessInfo.processInfo.environment["SLAM_CATALOG_HOST"] ?? ""
    @Published var dataset = "dataforge-euroc-small"
    @Published var segment = "euroc__MH_01_easy"
    @Published var cameras = ""
    @Published var downscale = 1
    @Published var imuNoise = ""
    @Published var imuTimeShiftNs: Int64? = nil
    @Published var configName = ""
    @Published var backend = "gpu"
    @Published var threads = Int(slam_ios_default_threads())
    @Published var paceFps: Double? = 60.0
    @Published var maxFrames: Int? = nil
    @Published var externalViewerHost = ""
    @Published var showSettings = false

    @Published var running = false
    @Published var line = "Live: rear wide + 100 Hz IMU. Catalog: direct rerun+http stream."
    @Published var orientation: String?

    var layoutForRun: ((Bool, Bool) -> Void)?
    var layoutForMode: ((Bool) -> Void)?
    var runEnded: (() -> Void)?
    private var quarterTurns: UInt8 = 0
    private var autoStart = false
    private var autoDurationS: Double? = nil

    private let motion = MotionSource()
    private var camera: CameraSource?
    private var arkit: ARSource?
    private var timer: Timer?

    func applyPreset(_ next: CatalogPreset) {
        preset = next
        switch next {
        case .euroc:
            dataset = "dataforge-euroc-small"
            segment = "euroc__MH_01_easy"
            cameras = ""
            downscale = 1
            imuNoise = ""
            imuTimeShiftNs = nil
            configName = "euroc_config.json"
            paceFps = 20.0
        case .arkitscenes:
            dataset = "dataforge-arkitscenes-small"
            segment = "arkitscenes__41126458"
            cameras = "cam_00"
            downscale = 3
            imuNoise = "0.0036,0.0072,2.55e-06,1.05e-05"
            imuTimeShiftNs = 0
            configName = "mono_phone_config.json"
            paceFps = 60.0
        case .custom:
            break
        }
    }

    func start() {
        guard !running else { return }
        switch source {
        case .catalog:
            startCatalog()
        case .live:
            if let missing = withARKit ? ARSource.unavailable() : CameraSource.unavailable() ?? MotionSource.unavailable() {
                line = "error: \(missing)"
                return
            }
            if let error = motion.start() {
                line = "error: \(error)"
                return
            }
            running = true
            line = "reading orientation from gravity..."
            _ = motion.takeMeanAccel()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in self?.beginLiveRun() }
        }
    }

    private func startCatalog() {
        let url = normalizeRerunUrl(catalogHost)
        guard !url.isEmpty else {
            line = "error: set catalog host in Settings or -catalog"
            return
        }
        layoutForMode?(false)
        var cat: [String: Any] = [
            "url": url,
            "dataset": dataset,
            "segment": segment,
            "downscale": max(1, downscale),
        ]
        let camList = cameras.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        if !camList.isEmpty { cat["cameras"] = camList }
        let noiseVals = imuNoise.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
        if noiseVals.count == 4 { cat["imu_noise"] = noiseVals }
        if let shift = imuTimeShiftNs { cat["imu_time_shift_ns"] = shift }

        var req: [String: Any] = [
            "catalog": cat,
            "backend": backend,
            "threads": max(1, threads),
        ]
        if !configName.isEmpty { req["config"] = configName }
        if let p = paceFps { req["pace_fps"] = p }
        if let m = maxFrames { req["max_frames"] = m }
        let ext = normalizeRerunUrl(externalViewerHost, suffix: "/proxy")
        if !ext.isEmpty { req["external_viewer_url"] = ext }

        guard let data = try? JSONSerialization.data(withJSONObject: req),
              let json = String(data: data, encoding: .utf8) else {
            line = "error: could not encode catalog request"
            return
        }
        let result = takeJSON(slam_ios_viewer_catalog(json))
        if let error = result["error"] as? String {
            line = "error: \(error)"
            return
        }
        running = true
        line = "fetching \(dataset)/\(segment)..."
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.poll() }
        }
    }

    private func beginLiveRun() {
        guard running else { return }
        let accel = motion.takeMeanAccel() ?? [-1, 0, 0]
        quarterTurns = slam_ios_quarter_turns(accel[0], accel[1], accel[2])
        let startNs = Int64((ProcessInfo.processInfo.systemUptime * 1e9).rounded())
        var req: [String: Any] = [
            "arkit": withARKit,
            "start_ns": startNs,
            "quarter_turns": Int(quarterTurns),
            "backend": backend,
            "threads": max(1, threads),
        ]
        let ext = normalizeRerunUrl(externalViewerHost, suffix: "/proxy")
        if !ext.isEmpty { req["external_viewer_url"] = ext }
        guard let data = try? JSONSerialization.data(withJSONObject: req),
              let json = String(data: data, encoding: .utf8) else {
            motion.stop()
            running = false
            line = "error: could not encode live request"
            return
        }
        let result = takeJSON(slam_live_start(json))
        if let error = result["error"] as? String {
            motion.stop()
            running = false
            line = "error: \(error)"
            return
        }
        layoutForRun?(quarterTurns % 2 == 1, withARKit)
        if !withARKit && SavedIntrinsics.value == nil {
            line = "reading camera intrinsics from ARKit..."
            let probe = IntrinsicsProbe()
            probe.run { [weak self] k in
                _ = probe
                guard let self else { return }
                if k == nil {
                    self.motion.stop()
                    _ = takeJSON(slam_live_stop())
                    self.running = false
                    self.line = "error: no camera intrinsics (ARKit probe failed)"
                    return
                }
                self.startSensors()
            }
            return
        }
        startSensors()
    }

    private func startSensors() {
        LiveVideo.encoder = VideoEncoder(width: 1920, height: 1440, quarterTurns: quarterTurns)
        if LiveVideo.encoder == nil {
            log("SLAMIOS error no hardware H.264 encoder: run has no video layer")
        }
        let failure: String?
        if withARKit {
            let source = ARSource()
            failure = source.start()
            arkit = source
        } else {
            let source = CameraSource()
            failure = source.start()
            camera = source
        }
        if let failure {
            stopSensors()
            _ = takeJSON(slam_live_stop())
            running = false
            line = "error: \(failure)"
            return
        }
        line = withARKit ? "live: slam-rs + ARKit starting" : "live: slam-rs starting"
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.poll() }
        }
    }

    func stop() {
        guard running else { return }
        timer?.invalidate()
        timer = nil
        running = false
        switch source {
        case .catalog:
            slam_ios_stop()
            line = "catalog stopped"
        case .live:
            stopSensors()
            let summary = takeJSON(slam_live_stop())
            let status = summary["status"] as? [String: Any] ?? [:]
            line = "stopped · " + describeLive(status).replacingOccurrences(of: "stopped · ", with: "")
            orientation = nil
            runEnded?()
            log("SLAMIOS live final \(describeLive(status))")
        }
    }

    private func stopSensors() {
        LiveVideo.encoder?.finish()
        LiveVideo.encoder = nil
        motion.stop()
        camera?.stop()
        arkit?.stop()
        camera = nil
        arkit = nil
    }

    private func poll() {
        switch source {
        case .catalog:
            let s = takeJSON(slam_ios_catalog_status())
            let state = (s["state"] as? String) ?? "fetching"
            let seg = (s["segment"] as? String) ?? segment
            let frames = (s["frames"] as? NSNumber)?.intValue ?? 0
            let total = (s["framesets"] as? NSNumber)?.intValue ?? 0
            let tracked = (s["tracked"] as? NSNumber)?.intValue ?? 0
            let fps = (s["fps"] as? NSNumber)?.doubleValue ?? 0
            let lastMs = (s["last_track_ms"] as? NSNumber)?.doubleValue ?? 0
            let p50 = (s["track_ms_p50"] as? NSNumber)?.doubleValue ?? 0
            let e2e = (s["e2e_fps"] as? NSNumber)?.doubleValue ?? 0
            switch state {
            case "fetching":
                line = "fetching \(seg) over rerun+http..."
            case "finishing_map":
                line = String(format: "%@ · %d/%d tracked · finishing map/GBA...", seg, tracked, total)
            case "done":
                running = false
                timer?.invalidate()
                timer = nil
                line = String(format: "done · %@ · %d/%d tracked · %.1f fps (e2e %.1f) · p50 %.2f ms", seg, tracked, total, fps, e2e, p50)
            case "error":
                running = false
                timer?.invalidate()
                timer = nil
                line = "error: \((s["error"] as? String) ?? "unknown")"
            default:
                line = String(format: "%@ · %d/%d (%d tracked) · %.1f fps · %.2f ms", seg, frames, total, tracked, fps, lastMs)
            }
        case .live:
            let s = takeJSON(slam_live_status())
            orientation = s["orientation"] as? String
            line = describeLive(s)
        }
    }

    func describeLive(_ s: [String: Any]) -> String {
        func n(_ key: String) -> Double { (s[key] as? NSNumber)?.doubleValue ?? 0 }
        var text = String(
            format: "%@ · %.1f fps · track %.2f ms · lat %.1f ms · %d/%d tracked",
            (s["state"] as? String) ?? "-",
            n("fps"),
            n("track_ms_p50"),
            n("latency_ms_p50"),
            Int(n("tracked")),
            Int(n("processed"))
        )
        if let d = s["drift"] as? [String: Any], let rmse = (d["se3_rmse_m"] as? NSNumber)?.doubleValue {
            let now = (d["se3_last_m"] as? NSNumber)?.doubleValue ?? 0
            let scale = (d["sim3_scale"] as? NSNumber)?.doubleValue ?? 0
            text += String(format: " · vs ARKit: RMSE %.3f m, now %.3f m, s=%.3f", rmse, now, scale)
        }
        return text
    }

    /// Parse launch arguments before the initial blueprint is chosen so the viewer opens
    /// the right mode-specific layout on the first frame.
    /// Bare `host:port` values are accepted for `-catalog` and `-external_viewer` so `rerun_ios_main`
    /// does not treat them as viewer URLs.
    func configure(_ args: [String]) {
        if let p = flagValue(args, "-preset") {
            switch p.lowercased() {
            case "euroc": applyPreset(.euroc)
            case "arkitscenes", "arkit": applyPreset(.arkitscenes)
            default: preset = .custom
            }
        }
        if let h = flagValue(args, "-catalog") { catalogHost = h }
        if let d = flagValue(args, "-dataset") { dataset = d }
        if let s = flagValue(args, "-segment") { segment = s }
        if let c = flagValue(args, "-cameras") { cameras = c }
        if let ds = flagValue(args, "-downscale").flatMap(Int.init) { downscale = ds }
        if let n = flagValue(args, "-imu_noise") { imuNoise = n }
        if let sh = flagValue(args, "-imu_time_shift_ns").flatMap(Int64.init) { imuTimeShiftNs = sh }
        if let cfg = flagValue(args, "-config") { configName = cfg }
        if let b = flagValue(args, "-backend") { backend = b }
        if let t = flagValue(args, "-threads").flatMap(Int.init) { threads = t }
        if let p = flagValue(args, "-pace") {
            paceFps = (p == "max") ? nil : Double(p)
        }
        if let mf = flagValue(args, "-max_frames").flatMap(Int.init) { maxFrames = mf }
        if let ext = flagValue(args, "-external_viewer") { externalViewerHost = ext }
        if let ar = flagValue(args, "-arkit") { withARKit = ar == "1" }
        if let auto = flagValue(args, "-auto") {
            source = (auto == "catalog" || auto == "replay") ? .catalog : .live
            autoStart = true
            autoDurationS = flagValue(args, "-duration_s").flatMap(Double.init)
        }
    }

    func scheduleAutostart() {
        guard autoStart else { return }
        let duration = autoDurationS
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            self?.start()
            if let duration {
                DispatchQueue.main.asyncAfter(deadline: .now() + duration) { self?.stop() }
            }
        }
    }
}

struct SettingsSheet: View {
    @ObservedObject var model: RunModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("Catalog (direct rerun+http)") {
                    TextField("Host:Port (e.g. <host>:51235)", text: $model.catalogHost)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    TextField("Dataset", text: $model.dataset)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    TextField("Segment", text: $model.segment)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    TextField("Cameras (optional, e.g. cam_00)", text: $model.cameras)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    Stepper("Downscale: \(model.downscale)x", value: $model.downscale, in: 1...4)
                }
                Section("Optional External Rerun Viewer") {
                    TextField("Host:Port (e.g. my-mac.ts.net:9876)", text: $model.externalViewerHost)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                }
                Section("Engine") {
                    Picker("Backend", selection: $model.backend) {
                        Text("GPU (Metal)").tag("gpu")
                        Text("CPU").tag("cpu")
                    }
                    Stepper("Threads: \(model.threads)", value: $model.threads, in: 1...6)
                }
            }
            .navigationTitle("SLAM Settings")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}

struct ControlBar: View {
    @ObservedObject var model: RunModel

    var body: some View {
        HStack(spacing: 10) {
            Picker("Mode", selection: $model.source) {
                ForEach(RunModel.Source.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            .frame(width: 145)
            .disabled(model.running)

            if model.source == .live {
                Toggle("+ ARKit", isOn: $model.withARKit)
                    .toggleStyle(.switch)
                    .fixedSize()
                    .disabled(model.running)
            } else {
                Picker("Preset", selection: Binding(
                    get: { model.preset },
                    set: { model.applyPreset($0) }
                )) {
                    ForEach(RunModel.CatalogPreset.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.menu)
                .fixedSize()
                .disabled(model.running)
            }

            Button {
                model.showSettings = true
            } label: {
                Image(systemName: model.externalViewerHost.isEmpty ? "slider.horizontal.3" : "antenna.radiowaves.left.and.right")
            }
            .buttonStyle(.bordered)
            .disabled(model.running)
            .sheet(isPresented: $model.showSettings) {
                SettingsSheet(model: model)
            }

            Button(model.running ? "Stop" : "Start") { model.running ? model.stop() : model.start() }
                .buttonStyle(.borderedProminent)
                .tint(model.running ? .red : .green)
                .frame(minWidth: 66)

            Text((model.orientation.map { "\($0) · " } ?? "") + model.line)
                .font(.caption.monospacedDigit())
                .lineLimit(2)
                .minimumScaleFactor(0.7)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 10)
        .frame(height: 46)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
        .onChange(of: model.source) { _, _ in
            if !model.running { model.layoutForMode?(model.source == .live && model.withARKit) }
        }
        .onChange(of: model.withARKit) { _, _ in
            if !model.running { model.layoutForMode?(model.source == .live && model.withARKit) }
        }
    }
}

final class PassthroughWindow: UIWindow {
    weak var interactiveView: UIView?

    override func hitTest(_ point: CGPoint, with event: UIEvent?) -> UIView? {
        guard let target = interactiveView, target.bounds.contains(target.convert(point, from: self)) else { return nil }
        return super.hitTest(point, with: event)
    }
}

final class OverlayRoot: UIViewController {
    private var tall: Bool?
    private var withARKit: Bool?
    private var pendingSize: CGSize?
    var isRunning: () -> Bool = { false }

    func applyLayout(tall newTall: Bool, withARKit newARKit: Bool) {
        guard newTall != tall || newARKit != withARKit else { return }
        tall = newTall
        withARKit = newARKit
        let mode = newARKit ? "arkit" : "slam"
        let orient = newTall ? "portrait" : "landscape"
        let name = "slam_viewer_\(mode)_\(orient).rbl"
        rerun_ios_open_url("bundle:\(name)")
        let port = slam_ios_viewer_port()
        if port != 0 {
            rerun_ios_open_url("rerun+http://127.0.0.1:\(port)/proxy")
        }
        log("SLAMIOS layout \(name)")
    }

    func applyLayout(withARKit newARKit: Bool) {
        let currentTall = tall ?? (view.bounds.height > view.bounds.width)
        applyLayout(tall: currentTall, withARKit: newARKit)
    }

    func applyLayout(for size: CGSize) {
        applyLayout(tall: size.height > size.width, withARKit: withARKit ?? false)
    }

    func runEnded() {
        if let size = pendingSize {
            pendingSize = nil
            applyLayout(for: size)
        }
    }

    override func viewWillTransition(to size: CGSize, with coordinator: UIViewControllerTransitionCoordinator) {
        super.viewWillTransition(to: size, with: coordinator)
        coordinator.animate(alongsideTransition: nil) { [weak self] _ in
            guard let self else { return }
            if self.isRunning() {
                self.pendingSize = size
            } else {
                self.applyLayout(for: size)
            }
        }
    }
}

@objc(SlamOverlay)
@MainActor
final class SlamOverlay: NSObject {
    @objc static let shared = SlamOverlay()
    private static let barInset: Float = 54
    private let model = RunModel()
    private var window: PassthroughWindow?

    @objc func attach(to scene: UIWindowScene) {
        guard window == nil else { return }
        let args = Array(CommandLine.arguments.dropFirst())
        model.configure(args)
        let window = PassthroughWindow(windowScene: scene)
        window.windowLevel = .normal + 1
        window.backgroundColor = .clear
        let root = OverlayRoot()
        root.view.backgroundColor = .clear
        let hosting = UIHostingController(rootView: ControlBar(model: model))
        hosting.view.backgroundColor = .clear
        hosting.view.translatesAutoresizingMaskIntoConstraints = false
        root.addChild(hosting)
        root.view.addSubview(hosting.view)
        hosting.didMove(toParent: root)
        NSLayoutConstraint.activate([
            hosting.view.leadingAnchor.constraint(equalTo: root.view.safeAreaLayoutGuide.leadingAnchor, constant: 8),
            hosting.view.trailingAnchor.constraint(equalTo: root.view.safeAreaLayoutGuide.trailingAnchor, constant: -8),
            hosting.view.topAnchor.constraint(equalTo: root.view.safeAreaLayoutGuide.topAnchor, constant: 4),
            hosting.view.heightAnchor.constraint(equalToConstant: 46),
        ])
        window.rootViewController = root
        window.interactiveView = hosting.view
        window.isHidden = false
        self.window = window
        rerun_ios_set_extra_insets(Self.barInset, 0)
        root.isRunning = { [weak model] in model?.running ?? false }
        model.layoutForRun = { [weak root] tall, arkit in root?.applyLayout(tall: tall, withARKit: arkit) }
        model.layoutForMode = { [weak root] arkit in root?.applyLayout(withARKit: arkit) }
        model.runEnded = { [weak root] in root?.runEnded() }
        root.applyLayout(tall: scene.coordinateSpace.bounds.size.height > scene.coordinateSpace.bounds.size.width,
                         withARKit: model.source == .live && model.withARKit)
        model.scheduleAutostart()
    }
}
