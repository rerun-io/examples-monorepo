import Foundation
import Network

/// Local 127.0.0.1 HTTP server embedded in the app. It serves the bundled canonical Rerun web viewer (`viewer/`), so
/// WebKit gets a secure context (`http://127.0.0.1`) and enables WebGPU. The viewer itself streams from the cap's Rerun
/// gRPC server; nothing else goes through this server.
final class LocalViewerServer: @unchecked Sendable {
    private let queue = DispatchQueue(label: "robocap.local-viewer-server", qos: .userInitiated)
    private let rootDir: URL
    private var httpListener: NWListener?

    private(set) var httpPort: UInt16 = 0

    init?(bundleSubdir: String = "viewer") {
        guard let url = Bundle.main.resourceURL?.appendingPathComponent(bundleSubdir, isDirectory: true) else {
            return nil
        }
        self.rootDir = url
    }

    func start() async throws -> UInt16 {
        let port = try await startHTTP()
        self.httpPort = port
        print("LocalViewerServer: http=127.0.0.1:\(port) root=\(rootDir.path)")
        return port
    }

    func stop() {
        httpListener?.cancel()
    }

    private final class OnceFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        func claim() -> Bool {
            lock.lock()
            defer { lock.unlock() }
            if done { return false }
            done = true
            return true
        }
    }

    private func startHTTP() async throws -> UInt16 {
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: .any)
        let listener = try NWListener(using: params)
        self.httpListener = listener

        return try await withCheckedThrowingContinuation { cont in
            let once = OnceFlag()
            listener.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    if once.claim() {
                        cont.resume(returning: listener.port?.rawValue ?? 0)
                    }
                case .failed(let err):
                    if once.claim() {
                        cont.resume(throwing: err)
                    }
                default:
                    break
                }
            }
            listener.newConnectionHandler = { [weak self] conn in
                self?.handleHTTP(conn)
            }
            listener.start(queue: queue)
        }
    }

    private func handleHTTP(_ conn: NWConnection) {
        conn.start(queue: queue)
        conn.receive(minimumIncompleteLength: 1, maximumLength: 16384) { [weak self] data, _, _, err in
            guard let self, err == nil, let data, let req = String(data: data, encoding: .utf8) else {
                conn.cancel()
                return
            }
            let firstLine = req.split(separator: "\r\n").first ?? ""
            let parts = firstLine.split(separator: " ")
            guard parts.count >= 2 else {
                conn.cancel()
                return
            }
            var rawPath = String(parts[1])
            if let q = rawPath.firstIndex(of: "?") {
                rawPath = String(rawPath[..<q])
            }
            if rawPath == "/" || rawPath.isEmpty {
                rawPath = "/viewer.html"
            }
            let rel = rawPath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            guard !rel.contains("..") else {
                self.sendHTTP(conn, status: "403 Forbidden", mime: "text/plain", body: Data("forbidden".utf8))
                return
            }
            let fileURL = self.rootDir.appendingPathComponent(rel)
            guard let body = try? Data(contentsOf: fileURL) else {
                self.sendHTTP(conn, status: "404 Not Found", mime: "text/plain", body: Data("not found: \(rel)".utf8))
                return
            }
            let mime = self.mimeType(for: fileURL.pathExtension)
            self.sendHTTP(conn, status: "200 OK", mime: mime, body: body)
        }
    }

    private func sendHTTP(_ conn: NWConnection, status: String, mime: String, body: Data) {
        let header =
            "HTTP/1.1 \(status)\r\n" +
            "Content-Type: \(mime)\r\n" +
            "Content-Length: \(body.count)\r\n" +
            "Cache-Control: no-store\r\n" +
            "Connection: close\r\n\r\n"
        var response = Data(header.utf8)
        response.append(body)
        conn.send(content: response, completion: .contentProcessed { _ in
            conn.cancel()
        })
    }

    private func mimeType(for ext: String) -> String {
        switch ext.lowercased() {
        case "html": return "text/html; charset=utf-8"
        case "js", "mjs": return "application/javascript; charset=utf-8"
        case "wasm": return "application/wasm"
        case "json": return "application/json; charset=utf-8"
        case "css": return "text/css; charset=utf-8"
        case "png": return "image/png"
        case "svg": return "image/svg+xml"
        default: return "application/octet-stream"
        }
    }
}
