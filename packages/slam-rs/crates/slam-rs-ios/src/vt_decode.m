// Hardware VideoToolbox decoder for catalog VideoStream packets (AV1, H.264, H.265) on Apple platforms.
// Delivers borrowed 8-bit luma planes synchronously to a Rust callback so decoding stays bounded-memory.
#import <CoreFoundation/CoreFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    SLAM_VT_CODEC_AV1 = 1,
    SLAM_VT_CODEC_H264 = 2,
    SLAM_VT_CODEC_H265 = 3,
};

typedef int (*SlamVtFrameCb)(
    void *ctx,
    const uint8_t *y_plane,
    size_t width,
    size_t height,
    size_t stride,
    int full_range
);

typedef struct {
    int codec;
    CMVideoFormatDescriptionRef format;
    VTDecompressionSessionRef session;
    int color_range_hint; // 0 = limited, 1 = full, -1 = unknown
    int using_hw;
} SlamVtDecoder;

typedef struct {
    SlamVtFrameCb cb;
    void *ctx;
    int color_range_hint;
    int cb_rc;
    int got_frame;
} SlamVtCallbackState;

static int is_full_range_format(OSType pixel_format, int hint) {
    if (pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
        pixel_format == kCVPixelFormatType_420YpCbCr8PlanarFullRange) {
        return 1;
    }
    if (pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
        pixel_format == kCVPixelFormatType_420YpCbCr8Planar) {
        return 0;
    }
    return hint >= 0 ? hint : 1;
}

static void slam_vt_output_cb(
    void *decompressionOutputRefCon,
    void *sourceFrameRefCon,
    OSStatus status,
    VTDecodeInfoFlags infoFlags,
    CVImageBufferRef imageBuffer,
    CMTime presentationTimeStamp,
    CMTime presentationDuration
) {
    (void)decompressionOutputRefCon;
    (void)infoFlags;
    (void)presentationTimeStamp;
    (void)presentationDuration;
    SlamVtCallbackState *state = (SlamVtCallbackState *)sourceFrameRefCon;
    if (!state) {
        return;
    }
    if (status != noErr || !imageBuffer) {
        state->cb_rc = (status != noErr) ? (int)status : -1;
        return;
    }
    CVPixelBufferRef pb = (CVPixelBufferRef)imageBuffer;
    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        state->cb_rc = -2;
        return;
    }
    size_t plane_count = CVPixelBufferGetPlaneCount(pb);
    const uint8_t *y_ptr = (plane_count > 0)
        ? (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0)
        : (const uint8_t *)CVPixelBufferGetBaseAddress(pb);
    size_t width = (plane_count > 0)
        ? CVPixelBufferGetWidthOfPlane(pb, 0)
        : CVPixelBufferGetWidth(pb);
    size_t height = (plane_count > 0)
        ? CVPixelBufferGetHeightOfPlane(pb, 0)
        : CVPixelBufferGetHeight(pb);
    size_t stride = (plane_count > 0)
        ? CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        : CVPixelBufferGetBytesPerRow(pb);
    int full_range = is_full_range_format(CVPixelBufferGetPixelFormatType(pb), state->color_range_hint);
    if (y_ptr && state->cb) {
        state->got_frame = 1;
        state->cb_rc = state->cb(state->ctx, y_ptr, width, height, stride, full_range);
    } else {
        state->cb_rc = -3;
    }
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
}

static int slam_vt_create_session(SlamVtDecoder *dec, int32_t *out_status) {
    // Request bi-planar 8-bit 4:2:0 matching the stream's declared range so VT does not silently remap luma.
    OSType pix_fmt = (dec->color_range_hint == 0)
        ? kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        : kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;
    NSDictionary *dst_attrs = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(pix_fmt),
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
    };
    NSDictionary *spec = @{
        (id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES,
    };
    VTDecompressionOutputCallbackRecord cb_rec;
    cb_rec.decompressionOutputCallback = slam_vt_output_cb;
    cb_rec.decompressionOutputRefCon = NULL;
    OSStatus st = VTDecompressionSessionCreate(
        kCFAllocatorDefault,
        dec->format,
        (__bridge CFDictionaryRef)spec,
        (__bridge CFDictionaryRef)dst_attrs,
        &cb_rec,
        &dec->session
    );
    if (st != noErr || !dec->session) {
        if (out_status) *out_status = (int32_t)st;
        return -1;
    }
    CFBooleanRef hw = NULL;
    if (VTSessionCopyProperty(
            dec->session,
            kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
            kCFAllocatorDefault,
            &hw) == noErr && hw) {
        dec->using_hw = CFBooleanGetValue(hw) ? 1 : 0;
        CFRelease(hw);
    }
    if (out_status) *out_status = 0;
    return 0;
}

SlamVtDecoder *slam_vt_create_av1(
    int32_t width,
    int32_t height,
    const uint8_t *av1c_ptr,
    size_t av1c_len,
    int color_range_hint,
    int32_t *out_status
) {
    @autoreleasepool {
        SlamVtDecoder *dec = (SlamVtDecoder *)calloc(1, sizeof(SlamVtDecoder));
        if (!dec) {
            if (out_status) *out_status = -100;
            return NULL;
        }
        dec->codec = SLAM_VT_CODEC_AV1;
        dec->color_range_hint = color_range_hint;
        NSData *av1c = [NSData dataWithBytes:av1c_ptr length:av1c_len];
        NSDictionary *atoms = @{ @"av1C": av1c };
        NSDictionary *exts = @{
            (id)kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: atoms,
            (id)kCMFormatDescriptionExtension_FullRangeVideo: @(color_range_hint != 0),
        };
        OSStatus st = CMVideoFormatDescriptionCreate(
            kCFAllocatorDefault,
            kCMVideoCodecType_AV1,
            width,
            height,
            (__bridge CFDictionaryRef)exts,
            &dec->format
        );
        if (st != noErr || !dec->format) {
            if (out_status) *out_status = (int32_t)st;
            free(dec);
            return NULL;
        }
        if (slam_vt_create_session(dec, out_status) != 0) {
            CFRelease(dec->format);
            free(dec);
            return NULL;
        }
        return dec;
    }
}

SlamVtDecoder *slam_vt_create_h264(
    const uint8_t *const *param_ptrs,
    const size_t *param_lens,
    size_t param_count,
    int color_range_hint,
    int32_t *out_status
) {
    @autoreleasepool {
        SlamVtDecoder *dec = (SlamVtDecoder *)calloc(1, sizeof(SlamVtDecoder));
        if (!dec) {
            if (out_status) *out_status = -100;
            return NULL;
        }
        dec->codec = SLAM_VT_CODEC_H264;
        dec->color_range_hint = color_range_hint;
        OSStatus st = CMVideoFormatDescriptionCreateFromH264ParameterSets(
            kCFAllocatorDefault,
            param_count,
            param_ptrs,
            param_lens,
            4,
            &dec->format
        );
        if (st != noErr || !dec->format) {
            if (out_status) *out_status = (int32_t)st;
            free(dec);
            return NULL;
        }
        if (slam_vt_create_session(dec, out_status) != 0) {
            CFRelease(dec->format);
            free(dec);
            return NULL;
        }
        return dec;
    }
}

SlamVtDecoder *slam_vt_create_h265(
    const uint8_t *const *param_ptrs,
    const size_t *param_lens,
    size_t param_count,
    int color_range_hint,
    int32_t *out_status
) {
    @autoreleasepool {
        SlamVtDecoder *dec = (SlamVtDecoder *)calloc(1, sizeof(SlamVtDecoder));
        if (!dec) {
            if (out_status) *out_status = -100;
            return NULL;
        }
        dec->codec = SLAM_VT_CODEC_H265;
        dec->color_range_hint = color_range_hint;
        OSStatus st = CMVideoFormatDescriptionCreateFromHEVCParameterSets(
            kCFAllocatorDefault,
            param_count,
            param_ptrs,
            param_lens,
            4,
            NULL,
            &dec->format
        );
        if (st != noErr || !dec->format) {
            if (out_status) *out_status = (int32_t)st;
            free(dec);
            return NULL;
        }
        if (slam_vt_create_session(dec, out_status) != 0) {
            CFRelease(dec->format);
            free(dec);
            return NULL;
        }
        return dec;
    }
}

int slam_vt_is_hw(const SlamVtDecoder *dec) {
    return dec ? dec->using_hw : 0;
}

int slam_vt_decode_packet(
    SlamVtDecoder *dec,
    const uint8_t *data,
    size_t len,
    int64_t pts_ns,
    SlamVtFrameCb cb,
    void *ctx,
    int32_t *out_status
) {
    if (!dec || !dec->session || !data || len == 0) {
        if (out_status) *out_status = -101;
        return -1;
    }
    @autoreleasepool {
        CMBlockBufferRef block = NULL;
        OSStatus st = CMBlockBufferCreateWithMemoryBlock(
            kCFAllocatorDefault,
            NULL,
            len,
            kCFAllocatorDefault,
            NULL,
            0,
            len,
            0,
            &block
        );
        if (st != noErr || !block) {
            if (out_status) *out_status = (int32_t)st;
            return -2;
        }
        st = CMBlockBufferReplaceDataBytes(data, block, 0, len);
        if (st != noErr) {
            CFRelease(block);
            if (out_status) *out_status = (int32_t)st;
            return -3;
        }
        CMSampleTimingInfo timing;
        timing.duration = kCMTimeInvalid;
        timing.presentationTimeStamp = CMTimeMake(pts_ns, 1000000000);
        timing.decodeTimeStamp = kCMTimeInvalid;
        size_t sample_size = len;
        CMSampleBufferRef sample = NULL;
        st = CMSampleBufferCreateReady(
            kCFAllocatorDefault,
            block,
            dec->format,
            1,
            1,
            &timing,
            1,
            &sample_size,
            &sample
        );
        CFRelease(block);
        if (st != noErr || !sample) {
            if (out_status) *out_status = (int32_t)st;
            return -4;
        }
        SlamVtCallbackState state;
        state.cb = cb;
        state.ctx = ctx;
        state.color_range_hint = dec->color_range_hint;
        state.cb_rc = 0;
        state.got_frame = 0;
        VTDecodeInfoFlags out_flags = 0;
        // flags = 0 requests synchronous decode so `state` stays valid until the callback completes.
        st = VTDecompressionSessionDecodeFrame(dec->session, sample, 0, &state, &out_flags);
        CFRelease(sample);
        if (st != noErr) {
            if (out_status) *out_status = (int32_t)st;
            return -5;
        }
        if (state.cb_rc != 0) {
            if (out_status) *out_status = state.cb_rc;
            return -6;
        }
        if (out_status) *out_status = 0;
        return state.got_frame ? 1 : 0;
    }
}

void slam_vt_destroy(SlamVtDecoder *dec) {
    if (!dec) return;
    if (dec->session) {
        VTDecompressionSessionWaitForAsynchronousFrames(dec->session);
        VTDecompressionSessionInvalidate(dec->session);
        CFRelease(dec->session);
    }
    if (dec->format) {
        CFRelease(dec->format);
    }
    free(dec);
}
