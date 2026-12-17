// Table test for LayoutVariant.select; run with scripts/ios/test-layout-variant.sh (not part of any app target).

@main
struct LayoutVariantTests {
    static func main() {
        let cases: [(LayoutVariant.Device, Double, Double, LayoutVariant)] = [
            (.tablet, 1133, 744, .tabletLandscape),  // iPad mini landscape
            (.tablet, 744, 1133, .tabletPortrait),  // iPad mini portrait
            (.tablet, 1366, 1024, .tabletLandscape),  // iPad Pro 12.9 landscape
            (.tablet, 566, 744, .tabletPortrait),  // iPad mini, half of a landscape Split View
            (.tablet, 320, 744, .phonePortrait),  // Slide Over
            (.tablet, 744, 400, .phoneLandscape),  // a short window
            (.phone, 393, 852, .phonePortrait),  // iPhone portrait
            (.phone, 852, 393, .phoneLandscape),  // iPhone landscape
            (.phone, 1024, 1366, .phonePortrait),  // a phone is a phone at any size
            (.other, 1512, 982, .desktop),  // Mac / laptop
            (.other, 800, 1200, .desktop),
        ]
        var failures = 0
        for (device, width, height, expected) in cases {
            let got = LayoutVariant.select(device: device, width: width, height: height)
            if got != expected {
                failures += 1
                print("FAIL \(device) \(width)x\(height): \(got.rawValue), expected \(expected.rawValue)")
            }
        }
        precondition(LayoutVariant.allCases.map(\.rawValue) == ["desktop", "tablet-landscape", "tablet-portrait", "phone-portrait", "phone-landscape"])
        if failures > 0 { fatalError("\(failures) of \(cases.count) cases failed") }
        print("LayoutVariant: \(cases.count) cases passed")
    }
}
