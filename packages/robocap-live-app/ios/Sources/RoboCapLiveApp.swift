import SwiftUI
import UIKit
import WebKit

@MainActor
final class AppShell: NSObject, ObservableObject, WKScriptMessageHandlerWithReply {
    @Published var viewerURL: URL?
    weak var webView: WKWebView?
    private var capBase = ""
    private var startForm = ""
    private var localServer: LocalViewerServer?
    private var backgroundedAt: Date?

    func boot() async {
        let args = ProcessInfo.processInfo.arguments
        let arg = { (flag: String) -> String? in
            args.firstIndex(of: flag).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }
        }
        capBase = (arg("--cap-url") ?? "http://192.168.1.218:8091")
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let bps = Int((arg("--video-mbps").flatMap(Double.init) ?? 2.5) * 1_000_000)
        let hands = args.contains("--no-hands") ? "off" : "on"
        startForm = "video_bps=\(bps)&hands=\(hands)&slam_hz=\(arg("--slam-hz") ?? "15")&duration_s=\(arg("--duration-s") ?? "0")"
        guard let srv = LocalViewerServer(), let port = try? await srv.start() else { return }
        localServer = srv

        let grpc = arg("--grpc-url") ?? URL(string: capBase)?.host.map { "rerun+http://\($0):9877/proxy" } ?? ""
        // Below iOS 27 WebKit WebGPU fails view `queue.submit` validation, leaving views black.
        let backend = arg("--backend") ?? (ProcessInfo.processInfo.operatingSystemVersion.majorVersion < 27 ? "webgl" : nil)
        let layout = arg("--layout") ?? (UIDevice.current.userInterfaceIdiom == .phone ? "phone" : "full")
        // Past memoryLimit the viewer purges every frame; at 192 MB the iPad fell from 60 to 30 fps.
        var pairs = [
            ("grpc", grpc), ("decoder", arg("--decoder") ?? "prefer_hardware"),
            ("mem", arg("--mem") ?? "512MB"), ("layout", layout),
        ]
        if let backend { pairs.append(("backend", backend)) }
        if args.contains("--auto-start-cap") { pairs.append(("auto_start", "1")) }

        var comps = URLComponents(string: "http://127.0.0.1:\(port)/viewer.html")
        comps?.queryItems = pairs.map(URLQueryItem.init)
        // `+` in `rerun+http` must stay literal for URLSearchParams.
        if let q = comps?.percentEncodedQuery {
            comps?.percentEncodedQuery = q.replacingOccurrences(of: "+", with: "%2B")
        }
        viewerURL = comps?.url
        print("VIEWER url=\(viewerURL?.absoluteString ?? "-")")
        fflush(stdout)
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
            webView?.evaluateJavaScript("window.__robocapResume?.(\(away));", completionHandler: nil)
        }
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
            ViewerWebView(shell: shell, url: shell.viewerURL)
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
