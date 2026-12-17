// The screen shape a viewer layout is made for, chosen from the device and the window size.
// Shared by every iOS app (RoboCap Live, SlamViewer) through xcodegen `sources`; the names match dataforge's
// `RobocapLayout` values, so a variant names its file: `robocap-<rawValue>.rbl`.
// Tested by scripts/ios/test-layout-variant.sh (swiftc on the Mac).

enum LayoutVariant: String, CaseIterable, Sendable {
    case desktop = "desktop"
    case tabletLandscape = "tablet-landscape"
    case tabletPortrait = "tablet-portrait"
    case phonePortrait = "phone-portrait"
    case phoneLandscape = "phone-landscape"

    /// Below this many points on its short side a window gets a phone layout, also on an iPad (Split View, Slide Over).
    static let phoneShortSidePoints: Double = 500

    /// The kind of device the app runs on (`UIDevice.current.userInterfaceIdiom` mapped by the caller).
    enum Device: Sendable { case phone, tablet, other }

    /// The layout for a window of `width` x `height` points on `device`. Portrait = taller than wide.
    static func select(device: Device, width: Double, height: Double) -> LayoutVariant {
        let portrait = height > width
        let small = min(width, height) < phoneShortSidePoints
        switch device {
        case .phone:
            return portrait ? .phonePortrait : .phoneLandscape
        case .tablet:
            if small { return portrait ? .phonePortrait : .phoneLandscape }
            return portrait ? .tabletPortrait : .tabletLandscape
        case .other:
            return .desktop
        }
    }

    var isPortrait: Bool { self == .tabletPortrait || self == .phonePortrait }
}

#if canImport(UIKit)
import UIKit

extension LayoutVariant {
    /// The layout for a window of `size` on this device.
    @MainActor
    static func select(for size: CGSize) -> LayoutVariant {
        let device: Device = switch UIDevice.current.userInterfaceIdiom {
        case .phone: .phone
        case .pad: .tablet
        default: .other
        }
        return select(device: device, width: Double(size.width), height: Double(size.height))
    }
}
#endif
