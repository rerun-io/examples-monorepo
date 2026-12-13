import Foundation

/// Launch arguments (`devicectl device process launch ... com.emve.SlamNative -- <args>`).
struct Launch {
    var clip = "arkitscenes"
    var backend = "cpu"
    var threads = 1
    /// nil = unpaced.
    var paceFps: Double? = nil
    var maxFrames: Int? = nil
    var config = "mono_phone_config.json"
    /// The transport proxy (`http://host:port`); `-clip` then names the catalog segment, not a Documents folder.
    var stream: String? = nil
    var autoquit = false

    /// Values follow their flag: `-clip x -stream http://h:p -backend gpu -pace 60|max -max_frames n -threads n -config f -autoquit 1`.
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
            case "-stream":
                let v = try value()
                guard v.hasPrefix("http://") else { throw LaunchError.bad("-stream", v) }
                launch.stream = v
            case "-autoquit": launch.autoquit = try value() == "1"
            default: break  // iOS adds its own arguments (-NSDocumentRevisionsDebugMode ...).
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
