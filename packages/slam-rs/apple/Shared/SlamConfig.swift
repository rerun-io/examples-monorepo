import Foundation

/// Shared configuration and CLI helpers used by both SlamNative and SlamViewer.
enum SlamConfig {
    static func normalizeRerunUrl(_ raw: String, suffix: String = "") -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return "" }
        if trimmed.contains("://") { return trimmed }
        return "rerun+http://\(trimmed)\(suffix)"
    }

    static func parseCSVStrings(_ raw: String) -> [String]? {
        let list = raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        return list.isEmpty ? nil : list
    }

    static func parseImuNoise(_ raw: String) -> [Double]? {
        let vals = raw.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
        return vals.count == 4 ? vals : nil
    }

    static func encodeJSON(_ obj: [String: Any]) -> String? {
        guard let data = try? JSONSerialization.data(withJSONObject: obj) else { return nil }
        return String(data: data, encoding: .utf8)
    }
}

/// Typed `rerun+http` catalog request payload shared by SlamNative and SlamViewer JSON FFI calls.
struct SlamCatalogConfig {
    var url: String
    var dataset: String
    var segment: String
    var downscale: Int = 1
    var cameras: [String]? = nil
    var imuNoise: [Double]? = nil
    var imuTimeShiftNs: Int64? = nil

    func toJSON() -> [String: Any] {
        var cat: [String: Any] = [
            "url": url,
            "dataset": dataset,
            "segment": segment,
            "downscale": max(1, downscale),
        ]
        if let cams = cameras, !cams.isEmpty { cat["cameras"] = cams }
        if let noise = imuNoise, noise.count == 4 { cat["imu_noise"] = noise }
        if let shift = imuTimeShiftNs { cat["imu_time_shift_ns"] = shift }
        return cat
    }
}
