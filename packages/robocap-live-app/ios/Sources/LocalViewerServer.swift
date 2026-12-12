import Foundation
import Network

/// Embedded 127.0.0.1 HTTP server serving bundled `viewer/` so WebKit gets a secure context for WebGPU.
final class LocalViewerServer: @unchecked Sendable {
    private static let mime = [
        "html": "text/html; charset=utf-8", "js": "application/javascript; charset=utf-8",
        "mjs": "application/javascript; charset=utf-8", "wasm": "application/wasm",
        "json": "application/json; charset=utf-8", "css": "text/css; charset=utf-8",
        "png": "image/png", "svg": "image/svg+xml",
    ]
    private let queue = DispatchQueue(label: "robocap.local-viewer-server", qos: .userInitiated)
    private let rootDir: URL
    private var listener: NWListener?
    private var startCont: CheckedContinuation<UInt16, Error>?

    init?() {
        guard let url = Bundle.main.resourceURL?.appendingPathComponent("viewer", isDirectory: true) else { return nil }
        rootDir = url
    }

    func start() async throws -> UInt16 {
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: .any)
        let listener = try NWListener(using: params)
        self.listener = listener
        let port: UInt16 = try await withCheckedThrowingContinuation { cont in
            // NWListener delivers state updates serially on `queue`.
            self.startCont = cont
            listener.stateUpdateHandler = { [weak self] state in
                guard let self, let c = self.startCont else { return }
                if case .ready = state { self.startCont = nil; c.resume(returning: listener.port?.rawValue ?? 0) }
                else if case .failed(let err) = state { self.startCont = nil; c.resume(throwing: err) }
            }
            listener.newConnectionHandler = { [weak self] in self?.handle($0) }
            listener.start(queue: queue)
        }
        print("LocalViewerServer: http=127.0.0.1:\(port) root=\(rootDir.path)")
        return port
    }

    private func handle(_ conn: NWConnection) {
        conn.start(queue: queue)
        conn.receive(minimumIncompleteLength: 1, maximumLength: 16384) { [weak self] data, _, _, err in
            guard let self, err == nil, let data,
                let parts = String(data: data, encoding: .utf8)?.split(separator: "\r\n").first?.split(separator: " "),
                parts.count >= 2
            else { conn.cancel(); return }
            let path = String(parts[1]).split(separator: "?", maxSplits: 1).first.map(String.init) ?? ""
            let rel = (path.isEmpty || path == "/" ? "viewer.html" : path).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            guard !rel.contains("..") else { return self.reply(conn, "403 Forbidden", "text/plain", Data("forbidden".utf8)) }
            let file = self.rootDir.appendingPathComponent(rel)
            guard let body = try? Data(contentsOf: file) else {
                return self.reply(conn, "404 Not Found", "text/plain", Data("not found: \(rel)".utf8))
            }
            self.reply(conn, "200 OK", Self.mime[file.pathExtension.lowercased()] ?? "application/octet-stream", body)
        }
    }

    private func reply(_ conn: NWConnection, _ status: String, _ mime: String, _ body: Data) {
        let hdr = "HTTP/1.1 \(status)\r\nContent-Type: \(mime)\r\nContent-Length: \(body.count)\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
        conn.send(content: Data(hdr.utf8) + body, completion: .contentProcessed { _ in conn.cancel() })
    }
}
