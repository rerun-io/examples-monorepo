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

/// What the control bar drives: a replay of a clip, or a live run on this iPad's sensors, slam-rs alone or beside ARKit.
@MainActor
final class RunModel: ObservableObject {
    enum Source: String, CaseIterable { case replay = "Replay", live = "Live" }

    @Published var source: Source = .live
    @Published var withARKit = false
    @Published var running = false
    @Published var line = "Live: slam-rs on the camera and IMU. Replay: the catalog clip."

    private let motion = MotionSource()
    private var camera: CameraSource?
    private var arkit: ARSource?
    private var timer: Timer?
    private var replayFrames: UInt64 = 0

    func start() {
        guard !running else { return }
        switch source {
        case .replay:
            replayFrames = 0
            running = slam_ios_viewer_replay()
            line = running ? "replay starting" : "replay failed to start"
            timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
                Task { @MainActor in self?.poll() }
            }
        case .live:
            // Check the sensors before a run (and its recording) exists.
            if let missing = withARKit ? ARSource.unavailable() : CameraSource.unavailable() ?? MotionSource.unavailable() {
                line = "error: \(missing)"
                return
            }
            let startNs = Int64((ProcessInfo.processInfo.systemUptime * 1e9).rounded())
            let result = takeJSON(slam_live_start("{\"arkit\": \(withARKit), \"start_ns\": \(startNs)}"))
            if let error = result["error"] as? String {
                line = "error: \(error)"
                return
            }
            if let error = motion.start() {
                line = "error: \(error)"
                _ = takeJSON(slam_live_stop())
                return
            }
            if !withARKit && SavedIntrinsics.value == nil {
                // AVFoundation may not attach intrinsics: read ARKit's once before the run.
                line = "reading the camera intrinsics from ARKit..."
                let probe = IntrinsicsProbe()
                probe.run { [weak self] k in
                    _ = probe
                    guard let self else { return }
                    if k == nil {
                        self.motion.stop()
                        _ = takeJSON(slam_live_stop())
                        self.line = "error: no camera intrinsics (ARKit probe failed)"
                        return
                    }
                    self.startSensors()
                }
                return
            }
            startSensors()
        }
    }

    private func startSensors() {
        // Both sources deliver the wide camera at 1920x1440 (CameraSource's format, ARKit's video format).
        LiveVideo.encoder = VideoEncoder(width: 1920, height: 1440)
        if LiveVideo.encoder == nil { log("SLAMIOS error no hardware H.264 encoder: the run has no video layer") }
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
            line = "error: \(failure)"
            return
        }
        running = true
        line = "live: \(withARKit ? "slam-rs + ARKit" : "slam-rs only"), waiting for frames"
        log("SLAMIOS live sensors started arkit=\(withARKit)")
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.poll() }
        }
    }

    func stop() {
        guard running else { return }
        timer?.invalidate()
        running = false
        switch source {
        case .replay:
            slam_ios_stop()
            line = "replay stopped"
        case .live:
            stopSensors()
            let summary = takeJSON(slam_live_stop())
            let status = summary["status"] as? [String: Any] ?? [:]
            line = "stopped. " + describe(status)
            log("SLAMIOS live final \(describe(status))")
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
        case .replay:
            var p = [UInt64](repeating: 0, count: 3)
            slam_ios_progress(&p)
            line = String(format: "replay: %llu frames, %llu tracked, last track %.2f ms", p[0], p[1], Double(p[2]) / 1000)
            if p[0] > 0 && p[0] == replayFrames { running = false; timer?.invalidate(); line += " (done)" }
            replayFrames = p[0]
        case .live:
            line = describe(takeJSON(slam_live_status()))
        }
    }

    func describe(_ s: [String: Any]) -> String {
        func n(_ key: String) -> Double { (s[key] as? NSNumber)?.doubleValue ?? 0 }
        var text = String(format: "%@ · %.1f fps · track %.2f ms · %d/%d tracked",
                          (s["state"] as? String) ?? "-", n("fps"), n("track_ms_p50"), Int(n("tracked")), Int(n("processed")))
        if let d = s["drift"] as? [String: Any], let rmse = (d["se3_rmse_m"] as? NSNumber)?.doubleValue {
            let now = (d["se3_last_m"] as? NSNumber)?.doubleValue ?? 0
            let scale = (d["sim3_scale"] as? NSNumber)?.doubleValue ?? 0
            text += String(format: " · vs ARKit: RMSE %.3f m, now %.3f m, scale %.3f", rmse, now, scale)
        }
        return text
    }

    /// `-auto live|replay -arkit 0|1 -duration_s N`: start without a touch, for unattended device tests.
    func autostart(_ args: [String]) {
        func value(_ flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        guard let auto = value("-auto") else { return }
        source = auto == "replay" ? .replay : .live
        withARKit = value("-arkit") == "1"
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            self?.start()
            if let duration = value("-duration_s").flatMap(Double.init) {
                DispatchQueue.main.asyncAfter(deadline: .now() + duration) { self?.stop() }
            }
        }
    }
}

struct ControlBar: View {
    @ObservedObject var model: RunModel

    var body: some View {
        HStack(spacing: 12) {
            Picker("Source", selection: $model.source) {
                ForEach(RunModel.Source.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            .frame(width: 170)
            .disabled(model.running)
            Toggle("Side by side with ARKit", isOn: $model.withARKit)
                .toggleStyle(.switch)
                .fixedSize()
                .disabled(model.running || model.source != .live)
            Button(model.running ? "Stop" : "Start") { model.running ? model.stop() : model.start() }
                .buttonStyle(.borderedProminent)
                .tint(model.running ? .red : .green)
                .frame(minWidth: 70)
            Text(model.line)
                .font(.caption.monospacedDigit())
                .lineLimit(2)
                .minimumScaleFactor(0.7)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 12)
        .frame(height: 46)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
    }
}

/// A window above the viewer's own that takes only the touches inside the bar; everything else reaches the viewer.
final class PassthroughWindow: UIWindow {
    weak var interactiveView: UIView?

    override func hitTest(_ point: CGPoint, with event: UIEvent?) -> UIView? {
        guard let target = interactiveView, target.bounds.contains(target.convert(point, from: self)) else { return nil }
        return super.hitTest(point, with: event)
    }
}

/// The bar's root controller; it also switches the viewer's layout (a bundled .rbl, apple/host/live_blueprint.py)
/// between portrait and landscape as the screen turns.
final class OverlayRoot: UIViewController {
    private var portrait: Bool?

    func applyLayout(for size: CGSize) {
        let tall = size.height > size.width
        guard tall != portrait else { return }
        portrait = tall
        let name = tall ? "slam_viewer_portrait.rbl" : "slam_viewer_landscape.rbl"
        rerun_ios_open_url("bundle:\(name)")
        log("SLAMIOS layout \(name)")
    }

    override func viewWillTransition(to size: CGSize, with coordinator: UIViewControllerTransitionCoordinator) {
        super.viewWillTransition(to: size, with: coordinator)
        coordinator.animate(alongsideTransition: nil) { [weak self] _ in self?.applyLayout(for: size) }
    }
}

@objc(SlamOverlay)
@MainActor
final class SlamOverlay: NSObject {
    @objc static let shared = SlamOverlay()
    /// The strip the viewer leaves free above its own top bar.
    private static let barInset: Float = 54
    private let model = RunModel()
    private var window: PassthroughWindow?

    @objc func attach(to scene: UIWindowScene) {
        guard window == nil else { return }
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
        root.applyLayout(for: scene.coordinateSpace.bounds.size)
        model.autostart(Array(CommandLine.arguments.dropFirst()))
    }
}
