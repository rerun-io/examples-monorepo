import SwiftUI
import UIKit

@main
struct RoboCapLiveApp: App {
    @StateObject private var model = AppModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            MainView(model: model)
                .preferredColorScheme(.dark)
                .statusBarHidden(true)
                .task {
                    UIApplication.shared.isIdleTimerDisabled = true
                    await model.boot()
                }
                .onChange(of: scenePhase) { _, newPhase in
                    model.handleScenePhase(newPhase)
                }
        }
    }
}

/// The Rerun viewer is the whole screen: the six cameras, the 3D rig and the sensor plots are its blueprint (DataForge's
/// RoboCap layout, sent by the cap). A thin bar on top holds Start/Stop and status.
private struct MainView: View {
    @ObservedObject var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            ControlBar(model: model)
            RerunWebView(url: model.viewerURL, reloadToken: model.viewerReload, reconnectToken: model.viewerReconnect) { metrics in
                model.onViewerMetrics(metrics)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(Color.black)
        .ignoresSafeArea(edges: .bottom)
    }
}

private struct ControlBar: View {
    @ObservedObject var model: AppModel

    var body: some View {
        HStack(spacing: 8) {
            Button {
                Task { await model.startCapRun() }
            } label: {
                Image(systemName: "play.fill")
            }
            .buttonStyle(.borderedProminent)
            .tint(.green)
            .controlSize(.small)
            .disabled(model.capStatus.running || model.controlBusy)

            Button {
                Task { await model.stopCapRun() }
            } label: {
                Image(systemName: "stop.fill")
            }
            .buttonStyle(.borderedProminent)
            .tint(.red)
            .controlSize(.small)
            .disabled(!model.capStatus.running || model.controlBusy)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    Pill(label: "CAP", value: model.capStatus.reachable
                        ? "\(model.capStatus.phase) \(String(format: "%.0f°C", model.capStatus.maxTempC))" : "offline",
                        color: model.capStatus.maxTempC >= 82 ? .red : (model.capStatus.running ? .green : .secondary))
                    Pill(label: "RR", value: String(format: "%.0ffps", model.rerunMetrics.fps),
                        color: model.rerunMetrics.fps >= 29 ? .green : .yellow)
                    Pill(label: "IN", value: String(format: "%.1fM", model.rerunMetrics.ingestMbitS), color: .cyan)
                    Pill(label: "WASM", value: String(format: "%.0fMB", model.rerunMetrics.wasmMemMB), color: .secondary)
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
}

private struct Pill: View {
    let label: String
    let value: String
    let color: Color

    var body: some View {
        HStack(spacing: 3) {
            Text(label).font(.system(size: 9, weight: .bold, design: .monospaced)).foregroundStyle(.secondary)
            Text(value).font(.system(size: 10, weight: .semibold, design: .monospaced)).foregroundStyle(color)
        }
        .padding(.horizontal, 5)
        .padding(.vertical, 3)
        .background(Color(white: 0.14))
        .clipShape(RoundedRectangle(cornerRadius: 4))
    }
}
