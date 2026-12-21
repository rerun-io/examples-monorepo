import CoreMedia
import Foundation
import VideoToolbox

/// The camera as H.264 from the hardware encoder, for the run's `video_wide` layer: Baseline (the catalog reader's
/// OpenH264 decodes it), no B-frames (Rerun's VideoStream needs decode order = presentation order), a keyframe every
/// second, parameter sets in front of each keyframe (Annex B).
final class VideoEncoder {
    private static let startCode: [UInt8] = [0, 0, 0, 1]
    private var session: VTCompressionSession?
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

    /// Encode one frame stamped with its capture time (system uptime, seconds); called under `LiveVideo`'s single lock.
    fileprivate func encodeLocked(_ sensor: CVPixelBuffer, t: TimeInterval) {
        guard let session else { return }
        var buffer = sensor
        if let rotation, let pool {
            var turned: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &turned) == kCVReturnSuccess, let turned,
                  VTPixelRotationSessionRotateImage(rotation, sensor, turned) == noErr else {
                slam_live_record_video_failure()
                return
            }
            buffer = turned
        }
        let pts = CMTime(value: CMTimeValue((t * 1e9).rounded()), timescale: 1_000_000_000)
        let status = VTCompressionSessionEncodeFrame(
            session, imageBuffer: buffer, presentationTimeStamp: pts, duration: .invalid,
            frameProperties: nil, infoFlagsOut: nil
        ) { status, _, sample in
            guard status == noErr, let sample, let packet = VideoEncoder.annexB(sample) else {
                slam_live_record_video_failure()
                return
            }
            let tNs = Int64((CMSampleBufferGetPresentationTimeStamp(sample).seconds * 1e9).rounded())
            packet.data.withUnsafeBytes { raw in
                slam_live_push_video(tNs, raw.bindMemory(to: UInt8.self).baseAddress, packet.data.count, packet.isKeyframe)
            }
        }
        if status != noErr {
            slam_live_record_video_failure()
        }
    }

    fileprivate func detachSessionsLocked() -> (VTCompressionSession?, VTPixelRotationSession?) {
        let pair = (session, rotation)
        session = nil
        rotation = nil
        return pair
    }

    /// AVCC (4-byte lengths) to Annex B (start codes), with SPS and PPS in front of a keyframe.
    static func annexB(_ sample: CMSampleBuffer) -> (data: Data, isKeyframe: Bool)? {
        guard let block = CMSampleBufferGetDataBuffer(sample) else { return nil }
        var length = 0
        var pointer: UnsafeMutablePointer<CChar>?
        guard CMBlockBufferGetDataPointer(block, atOffset: 0, lengthAtOffsetOut: nil, totalLengthOut: &length, dataPointerOut: &pointer) == noErr,
              let pointer else { return nil }
        var out = Data(capacity: length + 64)
        let attachments = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false) as? [[CFString: Any]]
        let keyframe = !(attachments?.first?[kCMSampleAttachmentKey_NotSync] as? Bool ?? false)
        if keyframe, let format = CMSampleBufferGetFormatDescription(sample) {
            var count = 0
            CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format, parameterSetIndex: 0, parameterSetPointerOut: nil,
                                                               parameterSetSizeOut: nil, parameterSetCountOut: &count, nalUnitHeaderLengthOut: nil)
            for index in 0..<count {
                var paramPtr: UnsafePointer<UInt8>?
                var size = 0
                if CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format, parameterSetIndex: index, parameterSetPointerOut: &paramPtr,
                                                                      parameterSetSizeOut: &size, parameterSetCountOut: nil,
                                                                      nalUnitHeaderLengthOut: nil) == noErr, let paramPtr {
                    out.append(contentsOf: Self.startCode)
                    out.append(paramPtr, count: size)
                }
            }
        }
        let bytes = UnsafeRawPointer(pointer).assumingMemoryBound(to: UInt8.self)
        var offset = 0
        while offset + 4 <= length {
            let nalLength = Int(bytes[offset]) << 24 | Int(bytes[offset + 1]) << 16 | Int(bytes[offset + 2]) << 8 | Int(bytes[offset + 3])
            offset += 4
            guard offset + nalLength <= length else { return nil }
            out.append(contentsOf: Self.startCode)
            out.append(bytes + offset, count: nalLength)
            offset += nalLength
        }
        return (out, keyframe)
    }
}

/// Single-lock guard for the active run's encoder lifecycle so capture queues cannot race `@MainActor` start/stop.
enum LiveVideo {
    private static let lock = NSLock()
    private nonisolated(unsafe) static var storage: VideoEncoder?

    @discardableResult
    static func start(width: Int32, height: Int32, quarterTurns: UInt8) -> Bool {
        let next = VideoEncoder(width: width, height: height, quarterTurns: quarterTurns)
        let previous: (VTCompressionSession?, VTPixelRotationSession?)? = lock.withLock {
            let old = storage?.detachSessionsLocked()
            storage = next
            return old
        }
        if let previous {
            invalidate(previous)
        }
        return next != nil
    }

    static func stop() {
        let detached: (VTCompressionSession?, VTPixelRotationSession?)? = lock.withLock {
            let old = storage?.detachSessionsLocked()
            storage = nil
            return old
        }
        if let detached {
            invalidate(detached)
        }
    }

    static func encode(_ buffer: CVPixelBuffer, t: TimeInterval) {
        lock.withLock { storage?.encodeLocked(buffer, t: t) }
    }

    private static func invalidate(_ pair: (VTCompressionSession?, VTPixelRotationSession?)) {
        if let session = pair.0 {
            VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: .invalid)
            VTCompressionSessionInvalidate(session)
        }
        if let rotation = pair.1 {
            VTPixelRotationSessionInvalidate(rotation)
        }
    }
}
