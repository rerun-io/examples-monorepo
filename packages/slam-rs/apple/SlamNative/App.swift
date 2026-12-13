import SwiftUI

@main
struct SlamNativeApp: App {
    @StateObject private var runner = Runner()

    var body: some Scene {
        WindowGroup {
            ContentView(runner: runner)
                .onAppear {
                    do {
                        runner.start(try Launch.parse(Array(CommandLine.arguments.dropFirst())))
                    } catch {
                        FileHandle.standardError.write(Data("SlamNative: \(error)\n".utf8))
                        exit(2)
                    }
                }
        }
    }
}

struct ContentView: View {
    @ObservedObject var runner: Runner

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("slam-rs on this iPad").font(.title.bold())
            Text("frames \(runner.frames)   tracked \(runner.tracked)   last track \(String(format: "%.2f", runner.lastTrackMs)) ms")
                .font(.title3.monospacedDigit())
            Text("memory \(String(format: "%.0f", runner.footprint.0)) MB (peak \(String(format: "%.0f", runner.footprint.1)))   thermal \(runner.thermal)")
                .font(.title3.monospacedDigit())
            Text(runner.running ? "running" : "idle").foregroundStyle(runner.running ? .green : .secondary)
            ScrollView {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(Array(runner.lines.enumerated()), id: \.offset) { _, line in
                        Text(line).font(.system(.body, design: .monospaced)).textSelection(.enabled)
                    }
                }
            }
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}
