import CoreMedia
import Foundation
import VideoToolbox

/// The camera as H.264 from the hardware encoder, for the run's `video_wide` layer: Baseline (the catalog reader's
/// OpenH264 decodes it), no B-frames (Rerun's VideoStream needs decode order = presentation order), a keyframe every
/// second, parameter sets in front of each keyframe (Annex B).
final class VideoEncoder {
    private let stateLock = NSLock()
    private var session: VTCompressionSession?
    private let queue = DispatchQueue(label: "slam-encoder")
    private(set) var failures = 0
    /// Turns each frame upright before encoding (dataforge's upright rule); nil at q = 0.
    private var rotation: VTPixelRotationSession?
    private var pool: CVPixelBufferPool?

    /// `width` x `height` is the sensor frame; the encoded video is turned `quarterTurns` counter-clockwise.
    init?(width: Int32, height: Int32, quarterTurns: UInt8) {
        let q = quarterTurns % 4
        if q != 0 {
            var rotation: VTPixelRotationSession?
            guard VTPixelRotationSessionCreate(nil, &rotation) == noErr, let rotation else { return nil }
            let angle: CFString = q == 1 ? kVTRotation_CCW90 : q == 2 ? kVTRotation_180 : kVTRotation_CW90
            VTSessionSetProperty(rotation, key: kVTPixelRotationPropertyKey_Rotation, value: angle)
            self.rotation = rotation
            let (w, h) = q % 2 == 1 ? (height, width) : (width, height)
            let attributes: [CFString: Any] = [
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                kCVPixelBufferWidthKey: w, kCVPixelBufferHeightKey: h,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            ]
            CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool)
        }
        let (width, height) = q % 2 == 1 ? (height, width) : (width, height)
        var session: VTCompressionSession?
        let status = VTCompressionSessionCreate(
            allocator: nil, width: width, height: height, codecType: kCMVideoCodecType_H264,
            encoderSpecification: nil,
            imageBufferAttributes: nil, compressedDataAllocator: nil, outputCallback: nil, refcon: nil,
            compressionSessionOut: &session)
        guard status == noErr, let session else { return nil }
        let set = { (key: CFString, value: CFTypeRef) in VTSessionSetProperty(session, key: key, value: value) }
        set(kVTCompressionPropertyKey_RealTime, kCFBooleanTrue)
        set(kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_Baseline_AutoLevel)
        set(kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse)
        set(kVTCompressionPropertyKey_MaxKeyFrameInterval, 60 as CFNumber)
        set(kVTCompressionPropertyKey_ExpectedFrameRate, 60 as CFNumber)
        set(kVTCompressionPropertyKey_AverageBitRate, 12_000_000 as CFNumber)
        VTCompressionSessionPrepareToEncodeFrames(session)
        self.session = session
    }

    /// Encode one frame stamped with its capture time (system uptime, seconds); the sample goes to the run.
    func encode(_ sensor: CVPixelBuffer, t: TimeInterval) {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard let session else { return }
        var buffer = sensor
        if let rotation, let pool {
            var turned: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &turned) == kCVReturnSuccess, let turned,
                  VTPixelRotationSessionRotateImage(rotation, sensor, turned) == noErr else {
                queue.async { [weak self] in self?.failures += 1 }
                return
            }
            buffer = turned
        }
        let pts = CMTime(value: CMTimeValue((t * 1e9).rounded()), timescale: 1_000_000_000)
        let status = VTCompressionSessionEncodeFrame(session, imageBuffer: buffer, presentationTimeStamp: pts, duration: .invalid,
                                                     frameProperties: nil, infoFlagsOut: nil) { [weak self] status, _, sample in
            guard status == noErr, let sample, let packet = VideoEncoder.annexB(sample) else {
                self?.queue.async { self?.failures += 1 }
                return
            }
            let tNs = Int64((CMSampleBufferGetPresentationTimeStamp(sample).seconds * 1e9).rounded())
            packet.data.withUnsafeBytes { raw in
                slam_live_push_video(tNs, raw.bindMemory(to: UInt8.self).baseAddress, packet.data.count, packet.isKeyframe)
            }
        }
        if status != noErr { queue.async { [weak self] in self?.failures += 1 } }
    }

    func finish() {
        stateLock.lock()
        let session = self.session
        let rotation = self.rotation
        self.session = nil
        self.rotation = nil
        stateLock.unlock()
        guard let session else { return }
        VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: .invalid)
        VTCompressionSessionInvalidate(session)
        if let rotation { VTPixelRotationSessionInvalidate(rotation) }
    }

    /// AVCC (4-byte lengths) to Annex B (start codes), with SPS and PPS in front of a keyframe.
    static func annexB(_ sample: CMSampleBuffer) -> (data: Data, isKeyframe: Bool)? {
        guard let block = CMSampleBufferGetDataBuffer(sample) else { return nil }
        var out = Data()
        let startCode: [UInt8] = [0, 0, 0, 1]
        let attachments = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false) as? [[CFString: Any]]
        let keyframe = !(attachments?.first?[kCMSampleAttachmentKey_NotSync] as? Bool ?? false)
        if keyframe, let format = CMSampleBufferGetFormatDescription(sample) {
            var count = 0
            CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format, parameterSetIndex: 0, parameterSetPointerOut: nil,
                                                               parameterSetSizeOut: nil, parameterSetCountOut: &count, nalUnitHeaderLengthOut: nil)
            for index in 0..<count {
                var pointer: UnsafePointer<UInt8>?
                var size = 0
                if CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format, parameterSetIndex: index, parameterSetPointerOut: &pointer,
                                                                      parameterSetSizeOut: &size, parameterSetCountOut: nil,
                                                                      nalUnitHeaderLengthOut: nil) == noErr, let pointer {
                    out.append(contentsOf: startCode)
                    out.append(pointer, count: size)
                }
            }
        }
        var length = 0
        var pointer: UnsafeMutablePointer<CChar>?
        guard CMBlockBufferGetDataPointer(block, atOffset: 0, lengthAtOffsetOut: nil, totalLengthOut: &length, dataPointerOut: &pointer) == noErr,
              let pointer else { return nil }
        let bytes = UnsafeRawPointer(pointer).assumingMemoryBound(to: UInt8.self)
        var offset = 0
        while offset + 4 <= length {
            let nalLength = Int(bytes[offset]) << 24 | Int(bytes[offset + 1]) << 16 | Int(bytes[offset + 2]) << 8 | Int(bytes[offset + 3])
            offset += 4
            guard offset + nalLength <= length else { return nil }
            out.append(contentsOf: startCode)
            out.append(bytes + offset, count: nalLength)
            offset += nalLength
        }
        return (out, keyframe)
    }
}

/// Lock-guarded handle to the active run's encoder so capture queues cannot race `@MainActor` stop/start.
enum LiveVideo {
    private static let lock = NSLock()
    private nonisolated(unsafe) static var storage: VideoEncoder?

    static var encoder: VideoEncoder? {
        get { lock.withLock { storage } }
        set { lock.withLock { storage = newValue } }
    }

    static func encode(_ buffer: CVPixelBuffer, t: TimeInterval) {
        lock.withLock { storage }?.encode(buffer, t: t)
    }
}
