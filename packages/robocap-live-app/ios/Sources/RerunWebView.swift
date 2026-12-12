import SwiftUI
import WebKit

/// What the viewer page's rrprobe reported in its last 2 s window (see `viewer/rrprobe.js`).
struct RerunViewerMetrics: Sendable {
    var ready: Bool = false
    var webgpu: Bool = false
    var fps: Double = 0
    var fpsP5: Double = 0
    var decodesPerS: Double = 0
    var decodeLatencyMsP50: Double = 0
    var copyMsP50: Double = 0
    var copyBusyPct: Double = 0
    var ingestMbitS: Double = 0
    var wasmMemMB: Double = 0
    var behindS: Double = 0
    /// The raw JSON line, logged as `RRPROBE <json>`.
    var json: String = ""
}

/// Hosts the bundled canonical Rerun web viewer in WKWebView over `http://127.0.0.1`, so WebGPU (Metal) and WebCodecs
/// (VideoToolbox) run in WebKit's WebContent and GPU processes.
struct RerunWebView: UIViewRepresentable {
    let url: URL?
    let reloadToken: Int
    let reconnectToken: Int
    let onMetrics: (RerunViewerMetrics) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onMetrics: onMetrics)
    }

    func makeUIView(context: Context) -> WKWebView {
        let contentController = WKUserContentController()
        contentController.add(context.coordinator, name: "metrics")
        let cfg = WKWebViewConfiguration()
        cfg.userContentController = contentController
        let webView = WKWebView(frame: .zero, configuration: cfg)
        webView.isOpaque = true
        webView.backgroundColor = .black
        webView.scrollView.isScrollEnabled = false
        webView.scrollView.bounces = false
        webView.isInspectable = true
        load(webView, context: context)
        return webView
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        if context.coordinator.loadedURL != url || context.coordinator.loadedToken != reloadToken {
            context.coordinator.lastReconnectToken = reconnectToken
            load(webView, context: context)
        } else if context.coordinator.lastReconnectToken != reconnectToken {
            context.coordinator.lastReconnectToken = reconnectToken
            webView.evaluateJavaScript("window.__robocapKickReconnect?.('swift');", completionHandler: nil)
        }
    }

    private func load(_ webView: WKWebView, context: Context) {
        context.coordinator.loadedURL = url
        context.coordinator.loadedToken = reloadToken
        if let url {
            webView.load(URLRequest(url: url))
        }
    }

    static func dismantleUIView(_ webView: WKWebView, coordinator: Coordinator) {
        webView.configuration.userContentController.removeScriptMessageHandler(forName: "metrics")
    }

    final class Coordinator: NSObject, WKScriptMessageHandler {
        var loadedURL: URL?
        var loadedToken: Int = 0
        var lastReconnectToken: Int = 0
        let onMetrics: (RerunViewerMetrics) -> Void

        init(onMetrics: @escaping (RerunViewerMetrics) -> Void) {
            self.onMetrics = onMetrics
        }

        func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
            guard message.name == "metrics", let dict = message.body as? [String: Any] else { return }
            let json = (try? JSONSerialization.data(withJSONObject: dict)).flatMap { String(data: $0, encoding: .utf8) } ?? ""
            guard (dict["event"] as? String) == "metrics" else {
                print("RRPAGE \(json)")
                fflush(stdout)
                return
            }
            let num = { (key: String) in (dict[key] as? NSNumber)?.doubleValue ?? 0 }
            let m = RerunViewerMetrics(
                ready: true,
                webgpu: (dict["webgpu"] as? Bool) ?? false,
                fps: num("fps"),
                fpsP5: num("fps_p5"),
                decodesPerS: num("decodes_per_s"),
                decodeLatencyMsP50: num("decode_latency_ms_p50"),
                copyMsP50: num("copy_ext_ms_p50"),
                copyBusyPct: num("copy_ext_busy_pct"),
                ingestMbitS: num("ingest_mbit_s"),
                wasmMemMB: num("wasm_mem_mb"),
                behindS: num("behind_s"),
                json: json
            )
            Task { @MainActor in
                self.onMetrics(m)
            }
        }
    }
}
