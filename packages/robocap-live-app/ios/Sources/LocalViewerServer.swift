import Foundation
import Network

/// Loopback 127.0.0.1 HTTP server serving bundled `viewer/` so WebKit gets a secure context for WebGPU and WebCodecs.
final class LocalViewerServer: @unchecked Sendable {
    private static let mime = [
        "html": "text/html; charset=utf-8", "js": "application/javascript; charset=utf-8",
        "mjs": "application/javascript; charset=utf-8", "wasm": "application/wasm",
    ]
    private let queue = DispatchQueue(label: "robocap.local-viewer-server", qos: .userInitiated)
    private let rootDir: URL
    private var listener: NWListener?
    private var startCont: CheckedContinuation<UInt16, Error>?

    init?() {
        guard let url = Bundle.main.resourceURL?.appendingPathComponent("viewer", isDirectory: true) else { return nil }
        rootDir = url.standardizedFileURL
    }

    deinit {
        listener?.cancel()
    }

    func start() async throws -> UInt16 {
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: .any)
        let listener = try NWListener(using: params)
        self.listener = listener
        let port: UInt16 = try await withCheckedThrowingContinuation { cont in
            self.startCont = cont
            listener.stateUpdateHandler = { [weak self] state in
                guard let self, let c = self.startCont else { return }
                if case .ready = state { self.startCont = nil; c.resume(returning: listener.port?.rawValue ?? 0) }
                else if case .failed(let err) = state { self.startCont = nil; c.resume(throwing: err) }
            }
            listener.newConnectionHandler = { [weak self] in self?.serve($0) }
            listener.start(queue: queue)
        }
        print("LocalViewerServer: http=127.0.0.1:\(port) root=\(rootDir.path)")
        return port
    }

    private func serve(_ conn: NWConnection) {
        conn.start(queue: queue)
        conn.receive(minimumIncompleteLength: 1, maximumLength: 16384) { [weak self] data, _, _, err in
            guard let self, err == nil, let data,
                let parts = String(data: data, encoding: .utf8)?.split(separator: "\r\n").first?.split(separator: " "),
                parts.count >= 2
            else { conn.cancel(); return }
            let raw = (String(parts[1]).split(separator: "?", maxSplits: 1).first.map(String.init) ?? "")
                .removingPercentEncoding ?? ""
            let rel = (raw.isEmpty || raw == "/" ? "viewer.html" : raw).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            let file = self.rootDir.appendingPathComponent(rel).standardizedFileURL
            let rootPrefix = self.rootDir.path.hasSuffix("/") ? self.rootDir.path : self.rootDir.path + "/"
            let (status, mime, body): (String, String, Data) =
                !file.path.hasPrefix(rootPrefix) ? ("403 Forbidden", "text/plain", Data("forbidden".utf8)) :
                (try? Data(contentsOf: file)).map { ("200 OK", Self.mime[file.pathExtension.lowercased()] ?? "application/octet-stream", $0) }
                ?? ("404 Not Found", "text/plain", Data("not found".utf8))
            let hdr = "HTTP/1.1 \(status)\r\nContent-Type: \(mime)\r\nContent-Length: \(body.count)\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
            conn.send(content: Data(hdr.utf8) + body, completion: .contentProcessed { _ in conn.cancel() })
        }
    }
}
