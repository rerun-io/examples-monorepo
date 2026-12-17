import SwiftUI
import UIKit
import WebKit

@MainActor
final class AppShell: NSObject, ObservableObject, WKScriptMessageHandlerWithReply, WKNavigationDelegate {
    @Published var viewerURL: URL?
    /// viewerURL without auto_start: what a recovery reload opens, so it never starts the cap again.
    private var recoveryURL: URL?
    weak var webView: WKWebView?
    private var capBase = ""
    private var startForm = ""
    private var localServer: LocalViewerServer?
    private var backgroundedAt: Date?
    /// `--layout <variant>` pins one layout (a proof or a test); otherwise the window shape picks it.
    private var forcedLayout: LayoutVariant?
    private(set) var layout: LayoutVariant?
    private var windowSize: CGSize?

    func boot() async {
        let args = ProcessInfo.processInfo.arguments
        let arg = { (flag: String) -> String? in
            args.firstIndex(of: flag).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }
        }
        capBase = (arg("--cap-url") ?? "http://192.168.1.218:8090")
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let bps = Int((arg("--video-mbps").flatMap(Double.init) ?? 2.5) * 1_000_000)
        let hands = args.contains("--no-hands") ? "off" : "on"
        startForm = "video_cameras=0,1,2,3,4,5&video_bps=\(bps)&hands=\(hands)&slam_hz=\(arg("--slam-hz") ?? "15")&duration_s=\(arg("--duration-s") ?? "0")"
        guard let srv = LocalViewerServer(), let port = try? await srv.start() else { return }
        localServer = srv

        let grpc = arg("--grpc-url") ?? URL(string: capBase)?.host.map { "rerun+http://\($0):9877/proxy" } ?? ""
        // Below iOS 27 WebKit WebGPU fails view `queue.submit` validation, leaving views black.
        let backend = arg("--backend") ?? (ProcessInfo.processInfo.operatingSystemVersion.majorVersion < 27 ? "webgl" : nil)
        forcedLayout = arg("--layout").flatMap(LayoutVariant.init(rawValue:))
        let scene = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first
        windowChanged(windowSize ?? scene?.screen.bounds.size ?? .zero)
        // `--orientation portrait|landscape [--orientation-delay-s N]` turns the interface as a device rotation would
        // (a proof on a device nobody can turn); the new window size reaches windowChanged like any rotation.
        if let orientation = arg("--orientation"), let scene {
            let mask: UIInterfaceOrientationMask = orientation == "landscape" ? .landscape : .portrait
            let delay = arg("--orientation-delay-s").flatMap(Double.init) ?? 0
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                scene.requestGeometryUpdate(.iOS(interfaceOrientations: mask)) { error in print("APP_ORIENTATION error=\(error)") }
            }
        }
        // Past memoryLimit the viewer purges every frame; at 192 MB the iPad fell from 60 to 30 fps.
        var pairs = [
            ("grpc", grpc), ("decoder", arg("--decoder") ?? "prefer_hardware"),
            ("mem", arg("--mem") ?? "512MB"),
        ]
        if let backend { pairs.append(("backend", backend)) }
        let makeURL = { (pairs: [(String, String)]) -> URL? in
            var comps = URLComponents(string: "http://127.0.0.1:\(port)/viewer.html")
            comps?.queryItems = pairs.map(URLQueryItem.init)
            // `+` in `rerun+http` must stay literal for URLSearchParams.
            if let q = comps?.percentEncodedQuery {
                comps?.percentEncodedQuery = q.replacingOccurrences(of: "+", with: "%2B")
            }
            return comps?.url
        }
        if let layout { pairs.append(("layout", layout.rawValue)) }
        recoveryURL = makeURL(pairs)
        viewerURL = makeURL(pairs + (args.contains("--auto-start-cap") ? [("auto_start", "1")] : []))
        print("VIEWER url=\(viewerURL?.absoluteString ?? "-")")
        fflush(stdout)
    }

    /// Pick the layout for a window of `size` (launch, rotation, Split View) and hand it to the page.
    func windowChanged(_ size: CGSize) {
        guard size.width > 0, size.height > 0 else { return }
        windowSize = size
        let next = forcedLayout ?? LayoutVariant.select(for: size)
        guard next != layout else { return }
        layout = next
        print("APP_LAYOUT \(next.rawValue) size=\(Int(size.width))x\(Int(size.height))")
        fflush(stdout)
        if let url = recoveryURL, var comps = URLComponents(url: url, resolvingAgainstBaseURL: false) {
            comps.percentEncodedQueryItems = (comps.percentEncodedQueryItems ?? []).filter { $0.name != "layout" } + [URLQueryItem(name: "layout", value: next.rawValue)]
            recoveryURL = comps.url
        }
        webView?.evaluateJavaScript("window.__robocapSetLayout?.('\(next.rawValue)'); true", completionHandler: nil)
    }

    func handleScenePhase(_ phase: ScenePhase) {
        if phase == .background {
            backgroundedAt = Date()
            print("APP_LIFECYCLE phase=background")
            fflush(stdout)
        } else if phase == .active, let since = backgroundedAt {
            backgroundedAt = nil
            let away = Date().timeIntervalSince(since)
            print(String(format: "APP_LIFECYCLE phase=active_resume away_s=%.1f", away))
            fflush(stdout)
            // The page may be gone (WebKit discards WebContent in the background): reload it if the kick fails.
            webView?.evaluateJavaScript("window.__robocapResume(\(away)); true") { [weak self] _, error in
                if error != nil { self?.reloadViewer("resume-failed") }
            }
        }
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        reloadViewer("webcontent-terminated")
    }

    private func reloadViewer(_ reason: String) {
        guard let url = recoveryURL, let webView else { return }
        print("APP_LIFECYCLE reload reason=\(reason)")
        fflush(stdout)
        webView.load(URLRequest(url: url))
    }

    func userContentController(_ c: WKUserContentController, didReceive message: WKScriptMessage) async -> (Any?, String?) {
        if let line = message.body as? String {
            print(line)
            fflush(stdout)
            return (nil, nil)
        }
        guard let map = message.body as? [String: String],
            let path = map["path"],
            let url = URL(string: capBase + path)
        else { return (nil, "bad cap URL") }
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 10)
        if map["method"] == "POST" {
            req.httpMethod = "POST"
            req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
            req.httpBody = Data((path == "/api/start" ? startForm : "").utf8)
        }
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            return (["status": code, "body": String(data: data, encoding: .utf8) ?? ""], nil)
        } catch {
            return (nil, error.localizedDescription)
        }
    }
}

struct ViewerWebView: UIViewRepresentable {
    let shell: AppShell
    let url: URL?

    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.userContentController.addScriptMessageHandler(shell, contentWorld: .page, name: "app")
        let wv = WKWebView(frame: .zero, configuration: cfg)
        wv.isOpaque = true
        wv.backgroundColor = .black
        wv.scrollView.isScrollEnabled = false
        wv.scrollView.bounces = false
        wv.isInspectable = true
        wv.navigationDelegate = shell
        shell.webView = wv
        if let url { wv.load(URLRequest(url: url)) }
        return wv
    }

    func updateUIView(_ wv: WKWebView, context: Context) {
        if let url, wv.url == nil { wv.load(URLRequest(url: url)) }
    }

    static func dismantleUIView(_ wv: WKWebView, coordinator: ()) {
        wv.configuration.userContentController.removeScriptMessageHandler(forName: "app", contentWorld: .page)
    }
}

@main
struct RoboCapLiveApp: App {
    @StateObject private var shell = AppShell()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            GeometryReader { geo in
                ViewerWebView(shell: shell, url: shell.viewerURL)
                    .onChange(of: geo.size, initial: true) { _, size in shell.windowChanged(size) }
            }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color.black)
                .ignoresSafeArea(edges: .bottom)
                .preferredColorScheme(.dark)
                .statusBarHidden(true)
                .task {
                    UIApplication.shared.isIdleTimerDisabled = true
                    await shell.boot()
                }
                .onChange(of: scenePhase) { _, p in shell.handleScenePhase(p) }
        }
    }
}
