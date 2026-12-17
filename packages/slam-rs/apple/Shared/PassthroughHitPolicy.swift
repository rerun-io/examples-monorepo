/// Pure hit-testing policy for transparent overlay windows sitting above the Rerun viewer window.
///
/// Only touches that land directly on the transparent window or root container background while no modal
/// controller is presented should pass through to the viewer underneath. Touches on the top control bar,
/// on UIKit-hosted popup menus (such as a SwiftUI `.pickerStyle(.menu)` dropdown extending below the bar),
/// or inside a presented sheet must be handled by the overlay window.
enum PassthroughHitPolicy {
    static func shouldPassThrough(
        hasPresentedController: Bool,
        hitIsWindowOrRoot: Bool
    ) -> Bool {
        !hasPresentedController && hitIsWindowOrRoot
    }
}
