import ARKit
import AVFoundation
import CoreMotion
import Foundation

private func ns(_ seconds: TimeInterval) -> Int64 { Int64((seconds * 1e9).rounded()) }

/// CoreMotion's raw gyro and accelerometer at 100 Hz, on the same clock as camera and ARKit frames (system uptime).
final class MotionSource {
    private let manager = CMMotionManager()
    private let lock = NSLock()
    private var accelSum = [0.0, 0.0, 0.0]
    private var accelCount = 0

    /// The mean accelerometer (CoreMotion's g and sign) since the last call, for the run's orientation at Start.
    func takeMeanAccel() -> [Double]? {
        lock.lock(); defer { lock.unlock() }
        guard accelCount > 0 else { return nil }
        let mean = accelSum.map { $0 / Double(accelCount) }
        accelSum = [0, 0, 0]
        accelCount = 0
        return mean
    }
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
        manager.startAccelerometerUpdates(to: queue) { [weak self] data, _ in
            guard let self, let d = data else { return }
            self.lock.lock()
            self.accelSum[0] += d.acceleration.x; self.accelSum[1] += d.acceleration.y; self.accelSum[2] += d.acceleration.z
            self.accelCount += 1
            self.lock.unlock()
            slam_live_push_accel(ns(d.timestamp), d.acceleration.x, d.acceleration.y, d.acceleration.z)
        }
        return nil
    }

    func stop() {
        manager.stopGyroUpdates()
        manager.stopAccelerometerUpdates()
    }
}

/// Push one bi-planar YUV pixel buffer's luma and interleaved CbCr planes; the frame stays in its sensor orientation
/// (the calibration's camera-IMU mount assumes that), while CbCr lets `slam_rs::viz_colors` sample true RGB colours.
private func pushLuma(_ buffer: CVPixelBuffer, t: TimeInterval, k: [Double], arkit: [Float]?) {
    LiveVideo.encoder?.encode(buffer, t: t)
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return }
    let width = CVPixelBufferGetWidthOfPlane(buffer, 0)
    let height = CVPixelBufferGetHeightOfPlane(buffer, 0)
    let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
    let plane = base.assumingMemoryBound(to: UInt8.self)
    let uvPlane: UnsafePointer<UInt8>?
    let uvStride: Int
    if CVPixelBufferGetPlaneCount(buffer) >= 2, let uvBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) {
        uvPlane = UnsafePointer(uvBase.assumingMemoryBound(to: UInt8.self))
        uvStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
    } else {
        uvPlane = nil
        uvStride = 0
    }
    k.withUnsafeBufferPointer { kp in
        if let pose = arkit {
            pose.withUnsafeBufferPointer { pp in
                _ = slam_live_push_frame_nv12(ns(t), plane, width, height, stride, uvPlane, uvStride, kp.baseAddress, pp.baseAddress)
            }
        } else {
            _ = slam_live_push_frame_nv12(ns(t), plane, width, height, stride, uvPlane, uvStride, kp.baseAddress, nil)
        }
    }
}

/// ARKit's intrinsics of the 1920x1440 wide stream, saved from any ARKit frame: the slam-rs-only mode uses them when
/// AVFoundation does not attach an intrinsic matrix (a field-of-view guess was 4.4 % off in focal length).
enum SavedIntrinsics {
    private static let key = "arkit_intrinsics_1920x1440"
    static var value: [Double]? {
        get { UserDefaults.standard.array(forKey: key) as? [Double] }
        set { UserDefaults.standard.set(newValue, forKey: key) }
    }
}

/// Runs ARKit until its first frame to read the camera's intrinsics, then stops.
final class IntrinsicsProbe: NSObject, ARSessionDelegate {
    private let session = ARSession()
    private var done: (([Double]?) -> Void)?

    func run(_ completion: @escaping ([Double]?) -> Void) {
        guard ARWorldTrackingConfiguration.isSupported else { return completion(nil) }
        done = completion
        session.delegate = self
        session.delegateQueue = DispatchQueue(label: "slam-probe")
        session.run(ARSource.configuration())
        DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in self?.finish(nil) }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let c = frame.camera
        guard c.imageResolution == CGSize(width: 1920, height: 1440) else { return finish(nil) }
        finish([Double(c.intrinsics.columns.0.x), Double(c.intrinsics.columns.1.y), Double(c.intrinsics.columns.2.x), Double(c.intrinsics.columns.2.y)])
    }

    private func finish(_ k: [Double]?) {
        guard let done else { return }
        self.done = nil
        session.pause()
        if let k { SavedIntrinsics.value = k }
        DispatchQueue.main.async { done(k) }
    }
}

/// slam-rs only: the back wide camera through AVFoundation, 1920x1440 at up to 60 fps, no ARKit session.
final class CameraSource: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "slam-camera")
    private var savedK: [Double]?
    private var reported = false
    private var device: AVCaptureDevice?
    /// Uptime of the first frame; frames wait until the first autofocus settles (at most a second) and the lens is locked.
    private var focusStarted: TimeInterval?
    private var focusLocked = false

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
            // Focus once on the scene; captureOutput locks the lens there before any frame reaches slam-rs
            // (autofocus shifts K by up to 2 %, and the estimator keeps the first frame's K).
            if device.isFocusModeSupported(.autoFocus) { device.focusMode = .autoFocus }
            self.device = device
            focusStarted = nil
            // Indoor auto exposure picks up to 1/30 s and smears features in hand-held motion; cap it.
            device.activeMaxExposureDuration = CMTime(value: 1, timescale: 250)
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
        let connection = output.connection(with: .video)
        let supported = connection?.isCameraIntrinsicMatrixDeliverySupported ?? false
        if supported {
            connection?.isCameraIntrinsicMatrixDeliveryEnabled = true
        }
        let dims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        if dims.width == 1920 && dims.height == 1440 { savedK = SavedIntrinsics.value }
        FileHandle.standardError.write(Data("SLAMIOS camera \(dims.width)x\(dims.height) intrinsic_delivery=\(supported) saved_arkit_k=\(savedK.map { "\($0)" } ?? "none")\n".utf8))
        session.commitConfiguration()
        queue.async { self.session.startRunning() }
        return nil
    }

    func stop() {
        queue.async { self.session.stopRunning() }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        if !focusLocked, let device {
            let now = ProcessInfo.processInfo.systemUptime
            let started = focusStarted ?? now
            focusStarted = started
            if device.isAdjustingFocus && now - started < 1.0 { return }
            if (try? device.lockForConfiguration()) != nil {
                if device.isFocusModeSupported(.locked) { device.setFocusModeLocked(lensPosition: device.lensPosition) }
                device.unlockForConfiguration()
            }
            focusLocked = true
            FileHandle.standardError.write(Data("SLAMIOS camera focus locked lens_position=\(device.lensPosition) after \(String(format: "%.2f", now - started)) s\n".utf8))
            return
        }
        var k = savedK
        var source = "arkit-saved"
        if let data = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
           data.count >= MemoryLayout<matrix_float3x3>.size {
            let m = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
            k = [Double(m.columns.0.x), Double(m.columns.1.y), Double(m.columns.2.x), Double(m.columns.2.y)]
            source = "attachment"
        }
        if !reported {
            reported = true
            FileHandle.standardError.write(Data("SLAMIOS camera first frame k=\(k.map { "\($0)" } ?? "none") source=\(source) exposure_s=\(device?.exposureDuration.seconds ?? -1) iso=\(device?.iso ?? -1)\n".utf8))
        }
        // Without intrinsics the frame cannot be used; the probe before start makes this rare.
        guard let k else { return }
        pushLuma(buffer, t: CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds, k: k, arkit: nil)
    }
}

/// Side by side: ARKit world tracking supplies the frames, and its pose of each frame goes beside slam-rs's.
final class ARSource: NSObject, ARSessionDelegate {
    private let session = ARSession()
    private let queue = DispatchQueue(label: "slam-arkit")
    private(set) var arkitState = "starting"
    private var savedOnce = false

    static func unavailable() -> String? {
        ARWorldTrackingConfiguration.isSupported ? MotionSource.unavailable() : "ARKit world tracking is not supported here"
    }

    static func configuration() -> ARWorldTrackingConfiguration {
        let config = ARWorldTrackingConfiguration()
        if let format = ARWorldTrackingConfiguration.supportedVideoFormats
            .filter({ $0.imageResolution == CGSize(width: 1920, height: 1440) })
            .max(by: { $0.framesPerSecond < $1.framesPerSecond }) {
            config.videoFormat = format
        }
        config.isAutoFocusEnabled = false
        return config
    }

    func start() -> String? {
        guard ARWorldTrackingConfiguration.isSupported else { return "ARKit world tracking is not supported here" }
        let config = Self.configuration()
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
        if !savedOnce, c.imageResolution == CGSize(width: 1920, height: 1440) {
            savedOnce = true
            SavedIntrinsics.value = k
        }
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
