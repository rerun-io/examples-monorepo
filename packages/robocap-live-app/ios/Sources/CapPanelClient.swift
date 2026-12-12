import Foundation

struct CapStatusSnapshot: Sendable, Equatable {
    var reachable = false, running = false
    var phase = "idle"
    var maxTempC = 0.0
}

/// HTTP client for `robocap-live-ctl` (:8091).
enum CapPanelClient {
    private struct StatusBody: Decodable {
        struct Run: Decodable { let running: Bool?; let phase: String? }
        struct Zone: Decodable { let c: Double? }
        let run: Run?
        let thermal: [Zone]?
    }
    private struct ActionBody: Decodable { let ok: Bool?; let error: String? }

    private static func request(_ base: String, _ path: String) -> URLRequest? {
        guard let url = URL(string: "\(base.trimmingCharacters(in: CharacterSet(charactersIn: "/")))\(path)") else { return nil }
        return URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 10)
    }

    static func fetchStatus(baseURL: String) async -> CapStatusSnapshot {
        guard let req = request(baseURL, "/api/status"),
            let (data, resp) = try? await URLSession.shared.data(for: req),
            (resp as? HTTPURLResponse)?.statusCode == 200,
            let body = try? JSONDecoder().decode(StatusBody.self, from: data)
        else { return CapStatusSnapshot() }
        let running = body.run?.running ?? false
        return CapStatusSnapshot(
            reachable: true, running: running,
            phase: body.run?.phase ?? (running ? "streaming" : "idle"),
            maxTempC: body.thermal?.compactMap(\.c).max() ?? 0
        )
    }

    static func post(baseURL: String, path: String, form: String, okMessage: String) async -> (ok: Bool, message: String) {
        guard var req = request(baseURL, path) else { return (false, "bad cap URL") }
        req.httpMethod = "POST"
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data(form.utf8)
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            guard let body = try? JSONDecoder().decode(ActionBody.self, from: data) else { return (code == 200, "HTTP \(code)") }
            let ok = body.ok ?? (code == 200)
            return (ok, ok ? okMessage : (body.error ?? "HTTP \(code)"))
        } catch { return (false, error.localizedDescription) }
    }
}
