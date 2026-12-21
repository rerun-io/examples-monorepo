// Shared by the iOS apps through xcodegen `sources`. The raw values are dataforge's `blueprints.ScreenShape` values: a
// variant file is `<app>-<rawValue>.rbl` (dataforge tests/test_blueprints.py checks that both spell them the same).

enum ScreenShape: String, CaseIterable, Sendable {
    case desktop = "desktop"
    case tabletLandscape = "tablet-landscape"
    case tabletPortrait = "tablet-portrait"
    case phonePortrait = "phone-portrait"
    case phoneLandscape = "phone-landscape"

    /// An iPad window below this many points on its short side (Slide Over, a narrow Split View) has a phone's room.
    static let phoneShortSidePoints: Double = 500

    enum Device: Sendable { case phone, tablet, other }

    static func select(device: Device, width: Double, height: Double) -> ScreenShape {
        guard device != .other else { return .desktop }
        let portrait = height > width
        if device == .phone || min(width, height) < phoneShortSidePoints {
            return portrait ? .phonePortrait : .phoneLandscape
        }
        return portrait ? .tabletPortrait : .tabletLandscape
    }
}

#if canImport(UIKit)
import UIKit

extension ScreenShape {
    @MainActor
    static func select(for size: CGSize) -> ScreenShape {
        let device: Device = switch UIDevice.current.userInterfaceIdiom {
        case .phone: .phone
        case .pad: .tablet
        default: .other
        }
        return select(device: device, width: Double(size.width), height: Double(size.height))
    }
}
#endif
