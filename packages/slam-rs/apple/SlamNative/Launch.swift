import Foundation

/// Launch arguments (`devicectl device process launch ... com.emve.SlamNative -- <args>`).
struct Launch {
    var clip = "arkitscenes"
    var catalogUrl: String? = nil
    var dataset: String? = nil
    var segment: String? = nil
    var cameras: [String]? = nil
    var downscale = 1
    var imuNoise: [Double]? = nil
    var imuTimeShiftNs: Int64? = nil
    var backend = "gpu"
    var threads: Int? = nil
    var paceFps: Double? = nil
    var maxFrames: Int? = nil
    var config = "mono_phone_config.json"
    var autoquit = false

    /// Values follow their flag: `-clip x | -catalog host:port -dataset d -segment s [-cameras c0,c1] [-downscale n] [-imu_noise a,b,c,d] [-imu_time_shift_ns n] -backend gpu|cpu -pace 60|max -max_frames n -threads n -config f -autoquit 1`.
    static func parse(_ args: [String]) throws -> Launch {
        var launch = Launch()
        var i = 0
        func value() throws -> String {
            guard i + 1 < args.count else { throw LaunchError.missing(args[i]) }
            i += 1
            return args[i]
        }
        while i < args.count {
            switch args[i] {
            case "-clip": launch.clip = try value()
            case "-catalog":
                let v = try value()
                launch.catalogUrl = v.contains("://") ? v : "rerun+http://\(v)"
            case "-dataset": launch.dataset = try value()
            case "-segment": launch.segment = try value()
            case "-cameras":
                let list = try value().split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
                launch.cameras = list.isEmpty ? nil : list
            case "-downscale":
                let v = try value()
                guard let n = Int(v), n > 0 else { throw LaunchError.bad("-downscale", v) }
                launch.downscale = n
            case "-imu_noise":
                let v = try value()
                let vals = v.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
                guard vals.count == 4 else { throw LaunchError.bad("-imu_noise", v) }
                launch.imuNoise = vals
            case "-imu_time_shift_ns":
                let v = try value()
                guard let n = Int64(v) else { throw LaunchError.bad("-imu_time_shift_ns", v) }
                launch.imuTimeShiftNs = n
            case "-backend":
                let v = try value()
                guard ["cpu", "gpu", "auto"].contains(v) else { throw LaunchError.bad("-backend", v) }
                launch.backend = v
            case "-threads":
                let v = try value()
                guard let n = Int(v), n > 0 else { throw LaunchError.bad("-threads", v) }
                launch.threads = n
            case "-pace":
                let v = try value()
                if v == "max" { launch.paceFps = nil } else {
                    guard let f = Double(v), f > 0 else { throw LaunchError.bad("-pace", v) }
                    launch.paceFps = f
                }
            case "-max_frames":
                let v = try value()
                guard let n = Int(v), n > 0 else { throw LaunchError.bad("-max_frames", v) }
                launch.maxFrames = n
            case "-config": launch.config = try value()
            case "-autoquit": launch.autoquit = try value() == "1"
            default: break
            }
            i += 1
        }
        return launch
    }
}

enum LaunchError: Error, CustomStringConvertible {
    case missing(String)
    case bad(String, String)
    var description: String {
        switch self {
        case .missing(let flag): return "\(flag) needs a value"
        case .bad(let flag, let v): return "bad \(flag) value \(v)"
        }
    }
}
