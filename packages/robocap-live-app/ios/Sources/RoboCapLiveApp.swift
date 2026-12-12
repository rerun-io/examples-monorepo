import SwiftUI
import UIKit

@main
struct RoboCapLiveApp: App {
    @StateObject private var model = AppModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            VStack(spacing: 0) {
                controlBar
                RerunWebView(url: model.viewerURL, reloadToken: model.viewerReload, reconnectToken: model.viewerReconnect, onMetrics: model.onViewerMetrics)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .background(Color.black)
            .ignoresSafeArea(edges: .bottom)
            .preferredColorScheme(.dark)
            .statusBarHidden(true)
            .task { UIApplication.shared.isIdleTimerDisabled = true; await model.boot() }
            .onChange(of: scenePhase) { _, newPhase in model.handleScenePhase(newPhase) }
        }
    }

    private var controlBar: some View {
        let cap = model.capStatus
        let m = model.rerunMetrics
        return HStack(spacing: 8) {
            actionButton("play.fill", .green, disabled: cap.running || model.controlBusy) { await model.startCapRun() }
            actionButton("stop.fill", .red, disabled: !cap.running || model.controlBusy) { await model.stopCapRun() }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    pill("CAP", cap.reachable ? "\(cap.phase) \(String(format: "%.0f°C", cap.maxTempC))" : "offline",
                         cap.maxTempC >= 82 ? .red : (cap.running ? .green : .secondary))
                    pill("RR", String(format: "%.0ffps", m.fps), m.fps >= 29 ? .green : .yellow)
                    pill("IN", String(format: "%.1fM", m.ingestMbitS), .cyan)
                    pill("WASM", String(format: "%.0fMB", m.wasmMemMB), .secondary)
                    if !model.controlMessage.isEmpty {
                        Text(model.controlMessage).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                    }
                }
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(Color(white: 0.08))
    }

    private func actionButton(_ icon: String, _ tint: Color, disabled: Bool, _ action: @escaping () async -> Void) -> some View {
        Button { Task { await action() } } label: { Image(systemName: icon) }
            .buttonStyle(.borderedProminent).tint(tint).controlSize(.small).disabled(disabled)
    }

    private func pill(_ label: String, _ value: String, _ color: Color) -> some View {
        HStack(spacing: 3) {
            Text(label).font(.system(size: 9, weight: .bold, design: .monospaced)).foregroundStyle(.secondary)
            Text(value).font(.system(size: 10, weight: .semibold, design: .monospaced)).foregroundStyle(color)
        }
        .padding(.horizontal, 5).padding(.vertical, 3)
        .background(Color(white: 0.14))
        .clipShape(RoundedRectangle(cornerRadius: 4))
    }
}
