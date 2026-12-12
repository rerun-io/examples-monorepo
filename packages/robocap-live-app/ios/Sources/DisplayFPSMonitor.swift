import Foundation
import QuartzCore

/// Measures real UIKit/SwiftUI display refresh FPS via CADisplayLink.
@MainActor
final class DisplayFPSMonitor: ObservableObject {
    @Published private(set) var fps: Double = 0
    @Published private(set) var minFPS: Double = 0
    @Published private(set) var maxRefreshRate: Int = 60

    private var link: CADisplayLink?
    private var frameCount: Int = 0
    private var windowStart: CFTimeInterval = 0
    private var samples: [Double] = []

    func start() {
        guard link == nil else { return }
        let dl = CADisplayLink(target: self, selector: #selector(onTick(_:)))
        dl.add(to: .main, forMode: .common)
        link = dl
        windowStart = 0
        frameCount = 0
    }

    func stop() {
        link?.invalidate()
        link = nil
    }

    func resetMin() {
        samples.removeAll()
        minFPS = 0
    }

    @objc private func onTick(_ dl: CADisplayLink) {
        if dl.targetTimestamp > dl.timestamp {
            let hz = Int(round(1.0 / (dl.targetTimestamp - dl.timestamp)))
            if hz > 0 && hz != maxRefreshRate {
                maxRefreshRate = hz
            }
        }
        let now = dl.timestamp
        if windowStart == 0 {
            windowStart = now
            frameCount = 0
            return
        }
        frameCount += 1
        let elapsed = now - windowStart
        if elapsed >= 0.5 {
            let measured = Double(frameCount) / elapsed
            fps = measured
            samples.append(measured)
            if samples.count > 120 {
                samples.removeFirst()
            }
            if samples.count >= 4 {
                minFPS = samples.min() ?? measured
            }
            windowStart = now
            frameCount = 0
        }
    }
}
