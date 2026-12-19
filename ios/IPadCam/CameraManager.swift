import AVFoundation
import CoreImage
import CoreMedia
import Foundation
import ImageIO
import UIKit

/// Settings that the laptop (or the UI) can change at runtime.
struct CameraConfig: Equatable {
    var position: AVCaptureDevice.Position = .back
    var width: Int = 1280
    var height: Int = 720
    var fps: Int = 30
    var quality: Double = 0.7
}

/// Owns the AVCaptureSession. Camera work runs on `sessionQueue`, frame
/// callbacks run on `videoQueue`. Callbacks are NOT on the main thread.
final class CameraManager: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()

    /// Called on the video queue with each encoded JPEG.
    var onJPEG: ((Data) -> Void)?
    /// Called on the video queue before encoding. Return false to skip the
    /// frame (latest-frame-only backpressure: don't encode if we can't send).
    var shouldEncode: (() -> Bool)?
    /// Called on the session queue when the active camera changes.
    var onPositionChanged: ((AVCaptureDevice.Position) -> Void)?
    /// Called with human-readable problems.
    var onError: ((String) -> Void)?

    private let sessionQueue = DispatchQueue(label: "ipadcam.camera.session")
    private let videoQueue = DispatchQueue(label: "ipadcam.camera.video", qos: .userInteractive)
    private let output = AVCaptureVideoDataOutput()
    // I4: one CIContext for the life of the app.
    private let ciContext = CIContext(options: [CIContextOption.cacheIntermediates: false])
    private let colorSpace: CGColorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

    // Only touched on sessionQueue.
    private var config = CameraConfig()
    private var input: AVCaptureDeviceInput?
    private var configured = false
    private var homeOnRight = true
    private var flipped = false

    // Read on videoQueue, written on sessionQueue.
    private let qualityLock = NSLock()
    private var jpegQuality: Double = 0.7

    // MARK: - Permission

    /// Calls back on the main queue with whether camera access is granted.
    static func requestPermission(_ completion: @escaping (Bool) -> Void) {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            DispatchQueue.main.async { completion(true) }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async { completion(granted) }
            }
        default:
            DispatchQueue.main.async { completion(false) }
        }
    }

    // MARK: - Lifecycle

    func start() {
        sessionQueue.async {
            if !self.configured {
                self.configureSession()
            }
            if self.configured && !self.session.isRunning {
                self.session.startRunning()
            }
        }
    }

    func stop() {
        sessionQueue.async {
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    // MARK: - Runtime changes

    func apply(_ newConfig: CameraConfig) {
        sessionQueue.async {
            let old = self.config
            self.config = newConfig
            self.setQuality(newConfig.quality)
            guard self.configured else { return }
            if old.position != newConfig.position || old.width != newConfig.width
                || old.height != newConfig.height || old.fps != newConfig.fps {
                self.session.beginConfiguration()
                self.selectInput()
                self.selectFormat()
                self.session.commitConfiguration()
                self.applyFrameRate()
                self.applyRotation()
            }
        }
    }

    /// Reads the current config on the session queue.
    func currentConfig(_ completion: @escaping (CameraConfig) -> Void) {
        sessionQueue.async { completion(self.config) }
    }

    func switchCamera() {
        sessionQueue.async {
            var c = self.config
            c.position = (c.position == .back) ? .front : .back
            self.apply(c)
        }
    }

    /// Tell the camera how the iPad is held, so the output is upright.
    func setOrientation(homeOnRight: Bool, flipped: Bool) {
        sessionQueue.async {
            self.homeOnRight = homeOnRight
            self.flipped = flipped
            self.applyRotation()
        }
    }

    // MARK: - Session setup (sessionQueue only)

    private func configureSession() {
        session.beginConfiguration()
        selectInput()
        guard input != nil else {
            session.commitConfiguration()
            onError?("No camera available on this device.")
            return
        }
        selectFormat()

        // I3: BGRA, drop late frames, dedicated serial queue.
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoQueue)
        if session.canAddOutput(output) {
            session.addOutput(output)
        } else {
            session.commitConfiguration()
            onError?("Could not add the video output.")
            return
        }
        session.commitConfiguration()
        applyFrameRate()
        applyRotation()
        configured = true
    }

    private func selectInput() {
        let wanted = config.position
        let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: wanted)
            ?? AVCaptureDevice.default(for: .video)
        guard let device = device else { return }
        if let current = input, current.device.uniqueID == device.uniqueID { return }

        do {
            let newInput = try AVCaptureDeviceInput(device: device)
            if let current = input {
                session.removeInput(current)
            }
            if session.canAddInput(newInput) {
                session.addInput(newInput)
                input = newInput
            } else if let current = input, session.canAddInput(current) {
                session.addInput(current)
            }
        } catch {
            onError?("Could not open camera: \(error.localizedDescription)")
        }
        if let active = input?.device.position {
            onPositionChanged?(active)
        }
    }

    /// Above 30 fps the session presets are usually capped at 30, so pick a
    /// camera format that supports the requested rate directly. Otherwise
    /// use the preset closest to the requested size.
    private func selectFormat() {
        let fps = Double(max(1, min(60, config.fps)))
        if fps > 30, let device = input?.device, let format = bestFormat(for: device, fps: fps) {
            if session.canSetSessionPreset(.inputPriority) {
                session.sessionPreset = .inputPriority
            }
            do {
                try device.lockForConfiguration()
                device.activeFormat = format
                device.unlockForConfiguration()
                return
            } catch {
                onError?("Could not select a \(Int(fps)) fps camera mode: \(error.localizedDescription)")
            }
        }
        selectPreset()
    }

    /// The 16:9 format closest to the requested size that reaches `fps`.
    private func bestFormat(for device: AVCaptureDevice, fps: Double) -> AVCaptureDevice.Format? {
        let target = config.width * config.height
        var best: AVCaptureDevice.Format?
        var bestScore = Int.max
        for format in device.formats {
            let reachesFps = format.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= fps - 0.5 }
            if !reachesFps { continue }
            let subType = CMFormatDescriptionGetMediaSubType(format.formatDescription)
            if subType != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                && subType != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
                continue
            }
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            let w = Int(dims.width)
            let h = Int(dims.height)
            var score = abs(w * h - target)
            if w * 9 != h * 16 { score += 100_000_000 }   // strongly prefer 16:9
            if w * h < target { score += target / 2 }    // prefer not to upscale
            if score < bestScore {
                bestScore = score
                best = format
            }
        }
        return best
    }

    /// I2: pick the session preset closest to the requested size.
    private func selectPreset() {
        let candidates: [(AVCaptureSession.Preset, Int)] = [
            (.hd4K3840x2160, 3840 * 2160),
            (.hd1920x1080, 1920 * 1080),
            (.hd1280x720, 1280 * 720),
            (.vga640x480, 640 * 480),
            (.cif352x288, 352 * 288),
        ]
        let target = config.width * config.height
        let sorted = candidates.sorted { abs($0.1 - target) < abs($1.1 - target) }
        for (preset, _) in sorted where session.canSetSessionPreset(preset) {
            session.sessionPreset = preset
            return
        }
        if session.canSetSessionPreset(.high) {
            session.sessionPreset = .high
        }
    }

    private func applyFrameRate() {
        guard let device = input?.device else { return }
        let fps = Double(max(1, min(60, config.fps)))
        let ranges = device.activeFormat.videoSupportedFrameRateRanges
        var best = fps
        if !ranges.contains(where: { $0.minFrameRate <= fps && fps <= $0.maxFrameRate }) {
            // Closest supported rate.
            let maxRate = ranges.map { $0.maxFrameRate }.max() ?? 30
            best = min(fps, maxRate)
        }
        do {
            try device.lockForConfiguration()
            let duration = CMTime(value: 1, timescale: CMTimeScale(best.rounded()))
            device.activeVideoMinFrameDuration = duration
            device.activeVideoMaxFrameDuration = duration
            device.unlockForConfiguration()
        } catch {
            onError?("Could not set frame rate: \(error.localizedDescription)")
        }
    }

    private func applyRotation() {
        guard let connection = output.connection(with: .video) else { return }
        CameraManager.rotate(connection, homeOnRight: homeOnRight != flipped)
    }

    /// I6: rotate a connection so landscape output is upright.
    /// Home button / USB port on the right is AVCaptureVideoOrientation
    /// .landscapeRight, which is a rotation angle of 0 degrees.
    static func rotate(_ connection: AVCaptureConnection, homeOnRight: Bool) {
        if #available(iOS 17.0, *) {
            let angle: CGFloat = homeOnRight ? 0 : 180
            if connection.isVideoRotationAngleSupported(angle) {
                connection.videoRotationAngle = angle
            }
        } else {
            if connection.isVideoOrientationSupported {
                connection.videoOrientation = homeOnRight ? .landscapeRight : .landscapeLeft
            }
        }
    }

    // MARK: - Frames (videoQueue)

    private func setQuality(_ q: Double) {
        qualityLock.lock()
        jpegQuality = max(0.1, min(1.0, q))
        qualityLock.unlock()
    }

    private func currentQuality() -> Double {
        qualityLock.lock()
        let q = jpegQuality
        qualityLock.unlock()
        return q
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        if let shouldEncode = shouldEncode, !shouldEncode() { return }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let image = CIImage(cvPixelBuffer: pixelBuffer)
        let key = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        let options: [CIImageRepresentationOption: Any] = [key: currentQuality()]
        guard let jpeg = ciContext.jpegRepresentation(of: image, colorSpace: colorSpace, options: options) else { return }
        onJPEG?(jpeg)
    }
}
