import AVFoundation
import SwiftUI
import UIKit

/// UIView whose backing layer is an AVCaptureVideoPreviewLayer.
final class PreviewUIView: UIView {
    override class var layerClass: AnyClass {
        return AVCaptureVideoPreviewLayer.self
    }

    var previewLayer: AVCaptureVideoPreviewLayer {
        // layerClass guarantees this cast.
        return layer as! AVCaptureVideoPreviewLayer
    }

    var homeOnRight = true {
        didSet { applyRotation() }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        applyRotation()
    }

    func applyRotation() {
        if let connection = previewLayer.connection {
            CameraManager.rotate(connection, homeOnRight: homeOnRight)
        }
    }
}

/// SwiftUI wrapper around the camera preview.
struct PreviewView: UIViewRepresentable {
    let session: AVCaptureSession
    let homeOnRight: Bool

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.backgroundColor = .black
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspect
        view.homeOnRight = homeOnRight
        return view
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {
        uiView.homeOnRight = homeOnRight
    }
}
