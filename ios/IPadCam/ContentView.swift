import AVFoundation
import Combine
import SwiftUI
import UIKit

struct ContentView: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.scenePhase) private var scenePhase

    @State private var homeOnRight = true
    @State private var dimmed = false
    @State private var savedBrightness: CGFloat = 0.5

    private let ticker = Timer.publish(every: 1.0, on: .main, in: .common).autoconnect()
    private let orientationChanged = NotificationCenter.default.publisher(for: UIDevice.orientationDidChangeNotification)

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            if model.status == .denied {
                deniedView
            } else {
                PreviewView(session: model.camera.session, homeOnRight: homeOnRight)
                    .ignoresSafeArea()
            }

            VStack {
                Spacer()
                controlBar
            }
            .padding()

            if dimmed {
                // I11: near-black overlay plus minimum brightness to save battery.
                Color.black
                    .ignoresSafeArea()
                    .overlay(
                        Text("Streaming — tap to wake screen")
                            .font(.footnote)
                            .foregroundColor(Color.white.opacity(0.25))
                    )
                    .onTapGesture { setDimmed(false) }
            }
        }
        .statusBarHidden(true)
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            refreshOrientation()
            model.onBecameActive()
        }
        .onChange(of: scenePhase) { phase in
            switch phase {
            case .active:
                UIApplication.shared.isIdleTimerDisabled = true
                refreshOrientation()
                model.onBecameActive()
            case .background:
                if dimmed { setDimmed(false) }
                model.onEnteredBackground()
            default:
                break
            }
        }
        .onReceive(ticker) { _ in
            model.tick()
            refreshOrientation()
        }
        .onReceive(orientationChanged) { _ in
            // Interface rotation finishes slightly after the device notification.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) {
                refreshOrientation()
            }
        }
    }

    // MARK: - Subviews

    private var controlBar: some View {
        HStack(spacing: 16) {
            Circle()
                .fill(statusColor)
                .frame(width: 12, height: 12)
            VStack(alignment: .leading, spacing: 2) {
                Text(model.statusText)
                    .font(.headline)
                    .foregroundColor(.white)
                Text(detailText)
                    .font(.caption)
                    .foregroundColor(Color.white.opacity(0.7))
                    .lineLimit(1)
            }
            Spacer()
            Button(action: { model.toggleFlip() }) {
                Label("Rotate 180°", systemImage: "rotate.right")
            }
            .buttonStyle(.bordered)
            Button(action: { model.switchCamera() }) {
                Label(model.position == .front ? "Front" : "Back", systemImage: "arrow.triangle.2.circlepath.camera")
            }
            .buttonStyle(.bordered)
            Button(action: { setDimmed(true) }) {
                Label("Dim screen", systemImage: "moon.fill")
            }
            .buttonStyle(.bordered)
        }
        .tint(.white)
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color.black.opacity(0.55))
        .cornerRadius(14)
    }

    private var deniedView: some View {
        VStack(spacing: 16) {
            Image(systemName: "video.slash.fill")
                .font(.system(size: 48))
                .foregroundColor(.white)
            Text("iPadCam needs the camera")
                .font(.title2)
                .foregroundColor(.white)
            Text("Open Settings › iPadCam and turn on Camera, then come back.")
                .foregroundColor(Color.white.opacity(0.8))
            Button("Open Settings") {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(url)
                }
            }
            .buttonStyle(.borderedProminent)
        }
        .padding()
    }

    private var statusColor: Color {
        switch model.status {
        case .connected: return .green
        case .waiting, .starting: return .orange
        case .denied: return .red
        }
    }

    private var detailText: String {
        if let err = model.lastError, model.status != .connected {
            return err
        }
        if model.status == .connected {
            return "Sending \(model.fps) fps"
        }
        return "Plug in the USB cable and run run.bat on the laptop · port 5000"
    }

    // MARK: - Helpers

    private func refreshOrientation() {
        let scene = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .first
        let orientation = scene?.interfaceOrientation ?? .landscapeRight
        // UIInterfaceOrientation.landscapeRight = home button / USB port on the right.
        let onRight = orientation != .landscapeLeft
        if onRight != homeOnRight {
            homeOnRight = onRight
        }
        model.updateOrientation(homeOnRight: onRight)
    }

    private func setDimmed(_ on: Bool) {
        if on {
            savedBrightness = UIScreen.main.brightness
            UIScreen.main.brightness = 0
        } else {
            UIScreen.main.brightness = savedBrightness
        }
        dimmed = on
    }
}
