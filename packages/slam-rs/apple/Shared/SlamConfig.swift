import Foundation

/// Shared configuration and CLI helpers used by both SlamNative and SlamViewer.
enum SlamConfig {
    static func deviceModel() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafePointer(to: &info.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
        }
    }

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

    static func encodeJSON<T: Encodable>(_ value: T) -> String? {
        guard let data = try? JSONEncoder().encode(value) else { return nil }
        return String(data: data, encoding: .utf8)
    }
}

/// Typed `rerun+http` catalog request payload shared by SlamNative and SlamViewer JSON FFI calls.
struct SlamCatalogConfig: Encodable {
    let url: String
    let dataset: String
    let segment: String
    let downscale: Int
    let cameras: [String]?
    let imuNoise: [Double]?
    let imuTimeShiftNs: Int64?

    init(
        url: String,
        dataset: String,
        segment: String,
        downscale: Int = 1,
        cameras: [String]? = nil,
        imuNoise: [Double]? = nil,
        imuTimeShiftNs: Int64? = nil
    ) {
        self.url = url
        self.dataset = dataset
        self.segment = segment
        self.downscale = max(1, downscale)
        self.cameras = cameras?.isEmpty == false ? cameras : nil
        self.imuNoise = imuNoise?.count == 4 ? imuNoise : nil
        self.imuTimeShiftNs = imuTimeShiftNs
    }

    enum CodingKeys: String, CodingKey {
        case url, dataset, segment, downscale, cameras
        case imuNoise = "imu_noise"
        case imuTimeShiftNs = "imu_time_shift_ns"
    }
}
