import SwiftUI
import WebKit

struct RerunViewerMetrics: Sendable {
    var ready = false, webgpu = false
    var fps = 0.0, fpsP5 = 0.0, decodesPerS = 0.0, decodeLatencyMsP50 = 0.0
    var copyMsP50 = 0.0, copyBusyPct = 0.0, ingestMbitS = 0.0, wasmMemMB = 0.0, behindS = 0.0
    var json = ""
}

/// Hosts the bundled canonical Rerun web viewer over `http://127.0.0.1` so WebGPU and WebCodecs run in WebKit.
struct RerunWebView: UIViewRepresentable {
    let url: URL?
    let reloadToken: Int
    let reconnectToken: Int
    let onMetrics: (RerunViewerMetrics) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(onMetrics: onMetrics) }

    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.userContentController.add(context.coordinator, name: "metrics")
        let webView = WKWebView(frame: .zero, configuration: cfg)
        webView.isOpaque = true
        webView.backgroundColor = .black
        webView.scrollView.isScrollEnabled = false
        webView.scrollView.bounces = false
        webView.isInspectable = true
        context.coordinator.load(url, token: reloadToken, in: webView)
        return webView
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        let c = context.coordinator
        if c.loadedURL != url || c.loadedToken != reloadToken {
            c.lastReconnectToken = reconnectToken
            c.load(url, token: reloadToken, in: webView)
        } else if c.lastReconnectToken != reconnectToken {
            c.lastReconnectToken = reconnectToken
            webView.evaluateJavaScript("window.__robocapKickReconnect?.('swift');", completionHandler: nil)
        }
    }

    static func dismantleUIView(_ webView: WKWebView, coordinator: Coordinator) {
        webView.configuration.userContentController.removeScriptMessageHandler(forName: "metrics")
    }

    final class Coordinator: NSObject, WKScriptMessageHandler {
        var loadedURL: URL?
        var loadedToken = 0, lastReconnectToken = 0
        let onMetrics: (RerunViewerMetrics) -> Void
        init(onMetrics: @escaping (RerunViewerMetrics) -> Void) { self.onMetrics = onMetrics }

        func load(_ url: URL?, token: Int, in webView: WKWebView) {
            loadedURL = url; loadedToken = token
            if let url { webView.load(URLRequest(url: url)) }
        }

        func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
            guard message.name == "metrics", let d = message.body as? [String: Any] else { return }
            let json = (try? JSONSerialization.data(withJSONObject: d)).flatMap { String(data: $0, encoding: .utf8) } ?? ""
            guard (d["event"] as? String) == "metrics" else { print("RRPAGE \(json)"); fflush(stdout); return }
            let n = { (k: String) in (d[k] as? NSNumber)?.doubleValue ?? 0 }
            let m = RerunViewerMetrics(
                ready: true, webgpu: (d["webgpu"] as? Bool) ?? false,
                fps: n("fps"), fpsP5: n("fps_p5"), decodesPerS: n("decodes_per_s"),
                decodeLatencyMsP50: n("decode_latency_ms_p50"), copyMsP50: n("copy_ext_ms_p50"),
                copyBusyPct: n("copy_ext_busy_pct"), ingestMbitS: n("ingest_mbit_s"),
                wasmMemMB: n("wasm_mem_mb"), behindS: n("behind_s"), json: json
            )
            Task { @MainActor in self.onMetrics(m) }
        }
    }
}
