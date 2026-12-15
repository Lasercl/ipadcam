import AVFoundation
import Foundation
import SwiftUI
import UIKit

/// Glue between the camera, the TCP server and the UI.
/// Published properties are only changed on the main queue.
final class AppModel: ObservableObject {
    enum Status {
        case starting, waiting, connected, denied
    }

    @Published var status: Status = .starting
    @Published var fps: Int = 0
    @Published var position: AVCaptureDevice.Position = .back
    @Published var flipped = false
    @Published var lastError: String?

    let camera = CameraManager()
    let server = StreamServer(port: 5000)

    private var started = false
    private var wasInBackground = false
    private var homeOnRight = true
    private var orientationApplied = false

    init() {
        let server = self.server
        camera.shouldEncode = { [weak server] in
            server?.isReadyForFrame() ?? false
        }
        camera.onJPEG = { [weak server] jpeg in
            server?.send(jpeg: jpeg)
        }
        camera.onPositionChanged = { [weak self] pos in
            DispatchQueue.main.async { self?.position = pos }
        }
        camera.onError = { [weak self] message in
            DispatchQueue.main.async { self?.lastError = message }
        }
        server.onClientChange = { [weak self] connected in
            DispatchQueue.main.async {
                guard let self = self, self.status != .denied else { return }
                self.status = connected ? .connected : .waiting
                if !connected { self.fps = 0 }
            }
        }
        server.onError = { [weak self] message in
            DispatchQueue.main.async { self?.lastError = message }
        }
        server.onControl = { [weak self] message in
            self?.handleControl(message)
        }
    }

    var statusText: String {
        switch status {
        case .starting: return "Starting…"
        case .waiting: return "Waiting for laptop…"
        case .connected: return "Connected"
        case .denied: return "Camera denied — allow it in Settings › iPadCam › Camera"
        }
    }

    // MARK: - Lifecycle (main thread)

    func onBecameActive() {
        CameraManager.requestPermission { [weak self] granted in
            guard let self = self else { return }
            if !granted {
                self.status = .denied
                return
            }
            if self.status == .starting || self.status == .denied {
                self.status = .waiting
            }
            self.camera.start()
            if !self.started {
                self.server.start()
                self.started = true
            } else if self.wasInBackground {
                // Sockets may be dead after a trip to the background.
                self.server.restart()
            }
            self.wasInBackground = false
        }
    }

    func onEnteredBackground() {
        wasInBackground = true
        camera.stop()
    }

    /// Called every second by the UI to refresh the fps counter.
    func tick() {
        fps = server.takeSentCount()
    }

    // MARK: - UI actions (main thread)

    func switchCamera() {
        camera.switchCamera()
    }

    func toggleFlip() {
        flipped.toggle()
        camera.setOrientation(homeOnRight: homeOnRight, flipped: flipped)
    }

    func updateOrientation(homeOnRight: Bool) {
        if orientationApplied && self.homeOnRight == homeOnRight { return }
        orientationApplied = true
        self.homeOnRight = homeOnRight
        camera.setOrientation(homeOnRight: homeOnRight, flipped: flipped)
    }

    // MARK: - Control channel (I10), called on the server queue

    private func handleControl(_ message: [String: Any]) {
        guard (message["cmd"] as? String) == "config" else { return }
        camera.currentConfig { [weak self] current in
            guard let self = self else { return }
            var config = current
            if let cam = message["camera"] as? String {
                if cam == "front" { config.position = .front }
                if cam == "back" { config.position = .back }
            }
            if let w = (message["width"] as? NSNumber)?.intValue, w >= 16, w <= 3840 {
                config.width = w
            }
            if let h = (message["height"] as? NSNumber)?.intValue, h >= 16, h <= 2160 {
                config.height = h
            }
            if let f = (message["fps"] as? NSNumber)?.intValue, f >= 1, f <= 60 {
                config.fps = f
            }
            if let q = (message["quality"] as? NSNumber)?.doubleValue, q >= 0.05, q <= 1.0 {
                config.quality = q
            }
            if config != current {
                self.camera.apply(config)
            }
        }
    }
}
