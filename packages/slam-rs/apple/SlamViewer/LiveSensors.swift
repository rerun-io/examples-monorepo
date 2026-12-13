import ARKit
import AVFoundation
import CoreMotion
import Foundation

private func ns(_ seconds: TimeInterval) -> Int64 { Int64((seconds * 1e9).rounded()) }

/// CoreMotion's raw gyro and accelerometer at 100 Hz, on the same clock as camera and ARKit frames (system uptime).
final class MotionSource {
    private let manager = CMMotionManager()
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        q.name = "slam-imu"
        return q
    }()

    static func unavailable() -> String? {
        let probe = CMMotionManager()
        return probe.isGyroAvailable && probe.isAccelerometerAvailable ? nil : "no gyro/accelerometer on this device"
    }

    func start() -> String? {
        guard manager.isGyroAvailable, manager.isAccelerometerAvailable else { return "no gyro/accelerometer on this device" }
        manager.gyroUpdateInterval = 0.01
        manager.accelerometerUpdateInterval = 0.01
        manager.startGyroUpdates(to: queue) { data, _ in
            guard let d = data else { return }
            slam_live_push_gyro(ns(d.timestamp), d.rotationRate.x, d.rotationRate.y, d.rotationRate.z)
        }
        manager.startAccelerometerUpdates(to: queue) { data, _ in
            guard let d = data else { return }
            slam_live_push_accel(ns(d.timestamp), d.acceleration.x, d.acceleration.y, d.acceleration.z)
        }
        return nil
    }

    func stop() {
        manager.stopGyroUpdates()
        manager.stopAccelerometerUpdates()
    }
}

/// Push one bi-planar YUV pixel buffer's luma plane; the frame stays in its sensor orientation (the calibration's
/// camera-IMU mount assumes that).
private func pushLuma(_ buffer: CVPixelBuffer, t: TimeInterval, k: [Double], arkit: [Float]?) {
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return }
    let width = CVPixelBufferGetWidthOfPlane(buffer, 0)
    let height = CVPixelBufferGetHeightOfPlane(buffer, 0)
    let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
    let plane = base.assumingMemoryBound(to: UInt8.self)
    k.withUnsafeBufferPointer { kp in
        if let pose = arkit {
            pose.withUnsafeBufferPointer { pp in
                _ = slam_live_push_frame(ns(t), plane, width, height, stride, kp.baseAddress, pp.baseAddress)
            }
        } else {
            _ = slam_live_push_frame(ns(t), plane, width, height, stride, kp.baseAddress, nil)
        }
    }
}

/// slam-rs only: the back wide camera through AVFoundation, 1920x1440 at up to 60 fps, no ARKit session.
final class CameraSource: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "slam-camera")
    private var fallbackK: [Double] = []

    static func unavailable() -> String? {
        AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) == nil ? "no back wide camera on this device" : nil
    }

    func start() -> String? {
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            return "no back wide camera (simulator?)"
        }
        session.beginConfiguration()
        session.sessionPreset = .inputPriority
        guard let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
            return "camera input refused (permission?)"
        }
        session.addInput(input)
        let formats = device.formats.filter {
            let d = CMVideoFormatDescriptionGetDimensions($0.formatDescription)
            return d.width == 1920 && d.height == 1440
                && CMFormatDescriptionGetMediaSubType($0.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        }
        let best = formats.max { a, b in
            (a.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0) < (b.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0)
        }
        do {
            try device.lockForConfiguration()
            if let format = best {
                device.activeFormat = format
                let fps = min(60, format.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 30)
                device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: CMTimeScale(fps))
                device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: CMTimeScale(fps))
            }
            // Focus moves the intrinsics; the estimator keeps the first frame's.
            if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
            device.unlockForConfiguration()
        } catch {
            return "camera configuration: \(error)"
        }
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { return "camera output refused" }
        session.addOutput(output)
        if let connection = output.connection(with: .video), connection.isCameraIntrinsicMatrixDeliverySupported {
            connection.isCameraIntrinsicMatrixDeliveryEnabled = true
        }
        let dims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        let f = Double(dims.width) / 2 / tan(Double(device.activeFormat.videoFieldOfView) * .pi / 360)
        fallbackK = [f, f, Double(dims.width) / 2 - 0.5, Double(dims.height) / 2 - 0.5]
        session.commitConfiguration()
        queue.async { self.session.startRunning() }
        return nil
    }

    func stop() {
        queue.async { self.session.stopRunning() }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        var k = fallbackK
        if let data = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
           data.count >= MemoryLayout<matrix_float3x3>.size {
            let m = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
            k = [Double(m.columns.0.x), Double(m.columns.1.y), Double(m.columns.2.x), Double(m.columns.2.y)]
        }
        pushLuma(buffer, t: CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds, k: k, arkit: nil)
    }
}

/// Side by side: ARKit world tracking supplies the frames, and its pose of each frame goes beside slam-rs's.
final class ARSource: NSObject, ARSessionDelegate {
    private let session = ARSession()
    private let queue = DispatchQueue(label: "slam-arkit")
    private(set) var arkitState = "starting"

    static func unavailable() -> String? {
        ARWorldTrackingConfiguration.isSupported ? MotionSource.unavailable() : "ARKit world tracking is not supported here"
    }

    func start() -> String? {
        guard ARWorldTrackingConfiguration.isSupported else { return "ARKit world tracking is not supported here" }
        let config = ARWorldTrackingConfiguration()
        if let format = ARWorldTrackingConfiguration.supportedVideoFormats
            .filter({ $0.imageResolution == CGSize(width: 1920, height: 1440) })
            .max(by: { $0.framesPerSecond < $1.framesPerSecond }) {
            config.videoFormat = format
        }
        config.isAutoFocusEnabled = false
        session.delegate = self
        session.delegateQueue = queue
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        return nil
    }

    func stop() {
        session.pause()
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let c = frame.camera
        let k = [Double(c.intrinsics.columns.0.x), Double(c.intrinsics.columns.1.y), Double(c.intrinsics.columns.2.x), Double(c.intrinsics.columns.2.y)]
        var pose: [Float]? = nil
        if case .normal = c.trackingState {
            let m = c.transform
            pose = [m.columns.0, m.columns.1, m.columns.2, m.columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] }
            arkitState = "normal"
        } else {
            arkitState = "limited"
        }
        pushLuma(frame.capturedImage, t: frame.timestamp, k: k, arkit: pose)
    }
}
