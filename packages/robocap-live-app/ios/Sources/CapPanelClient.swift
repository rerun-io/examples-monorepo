import Foundation

/// The cap's run state and hottest thermal zone, from the run control's `/api/status`.
struct CapStatusSnapshot: Sendable {
    var reachable: Bool = false
    var running: Bool = false
    var phase: String = "idle"
    var maxTempC: Double = 0
}

struct CapStartOptions: Sendable {
    var hands: Bool = true
    var slamHz: Int = 15
    var videoBps: Int = 2_500_000
    var durationSeconds: Int = 0
}

/// HTTP client for the cap's run control (`robocap-live-ctl`, `:8091`).
actor CapPanelClient {
    private let session: URLSession

    init() {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 10
        cfg.timeoutIntervalForResource = 20
        self.session = URLSession(configuration: cfg)
    }

    func fetchStatus(baseURL: String) async -> CapStatusSnapshot {
        guard let url = URL(string: "\(baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")))/api/status"),
            let (data, resp) = try? await session.data(from: url),
            (resp as? HTTPURLResponse)?.statusCode == 200,
            let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return CapStatusSnapshot()
        }
        var s = CapStatusSnapshot()
        s.reachable = true
        if let run = obj["run"] as? [String: Any] {
            s.running = (run["running"] as? Bool) ?? false
            s.phase = (run["phase"] as? String) ?? (s.running ? "streaming" : "idle")
        }
        // The stock panel's thermal zones, passed through by the ctl.
        if let thermal = obj["thermal"] as? [[String: Any]] {
            s.maxTempC = thermal.compactMap { $0["c"] as? Double }.max() ?? 0
        }
        return s
    }

    func startRun(baseURL: String, options: CapStartOptions) async -> (ok: Bool, message: String) {
        guard let url = URL(string: "\(baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")))/api/start") else {
            return (false, "bad cap URL")
        }
        let items: [(String, String)] = [
            ("video_bps", String(options.videoBps)),
            ("hands", options.hands ? "on" : "off"),
            ("slam_hz", String(options.slamHz)),
            ("duration_s", String(options.durationSeconds)),
        ]
        let form = items.map { k, v in
            let ek = k.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? k
            let ev = v.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? v
            return "\(ek)=\(ev)"
        }.joined(separator: "&")

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data(form.utf8)

        do {
            let (data, resp) = try await session.data(for: req)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                let ok = (obj["ok"] as? Bool) ?? (code == 200)
                if ok {
                    let warnings = ((obj["result"] as? [String: Any])?["warnings"] as? [String]) ?? []
                    let suffix = warnings.isEmpty ? "" : " (\(warnings.joined(separator: "; ")))"
                    return (true, "Started\(suffix)")
                } else {
                    return (false, (obj["error"] as? String) ?? "HTTP \(code)")
                }
            }
            return (code == 200, "HTTP \(code)")
        } catch {
            return (false, error.localizedDescription)
        }
    }

    func stopRun(baseURL: String) async -> (ok: Bool, message: String) {
        guard let url = URL(string: "\(baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")))/api/stop") else {
            return (false, "bad cap URL")
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data()
        do {
            let (data, resp) = try await session.data(for: req)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                let ok = (obj["ok"] as? Bool) ?? (code == 200)
                let err = (obj["error"] as? String) ?? "Stopped"
                return (ok, ok ? "Stopping..." : err)
            }
            return (code == 200, "HTTP \(code)")
        } catch {
            return (false, error.localizedDescription)
        }
    }
}
