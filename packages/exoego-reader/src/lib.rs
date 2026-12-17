//! Zero-GPU `exoego:v2` Rerun `.rrd` and catalog reader shared across SLAM and Gaussian splatting.
//!
//! Provides the single shared local `.rrd` / remote catalog `Segment` (`RrdChunkProvider` +
//! `RrdManifest::merge`), Rerun `re_tf` latest-at transform resolution (no custom interpolation),
//! unified intrinsics + `median_rows`, typed static column readers, `kornia-staging-io` packet
//! decoding, and bit-exact depth code mappings (`depth-video-viewer`).

pub mod depth;
pub mod extrinsics;
pub mod intrinsics;
pub mod segment;
pub mod source;
pub mod statics;
pub mod video;

pub use depth::{DepthRangeMapping, DepthStreamMeta, gray16le_to_codes};
pub use extrinsics::{ResolvedTransforms, resolve_transforms_at, tf_components};
pub use intrinsics::{CameraSeries, CameraTrack, StaticIntrinsics, median_rows};
pub use nalgebra::Isometry3;
pub use segment::{
    ExoEgoDepth, ExoEgoFrame, ExoEgoReadOptions, ExoEgoSegment, read_rrd_segment,
    read_rrd_segment_async,
};
pub use source::{IndexedChunk, LocalRrd, Segment};
pub use video::{VideoCodec, decode_depth_video_luma, decode_video_rgb24};
