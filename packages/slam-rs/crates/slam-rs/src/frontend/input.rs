//! Explicit dense or retained byte inputs for one frontend frame.
use crate::{ImageView, image};
use kornia_image::{Image, ImageSize};
use std::sync::Mutex;

/// Retained slabs kept alive while current, lookahead, and lagged keyframe uploads may share them.
const MAX_RETIRED_SLABS: usize = 3;

/// Retained byte frames share one upload allocation. CPU storage is touched only
/// when a detector needs host pixels.
#[derive(Default)]
pub struct PackedImages {
    bytes: bytes::Bytes,
    // An upload or a keyframe may still own the last slab when borrowed views arrive.
    retired: Vec<bytes::Bytes>,
    /// Each camera's uploaded size and byte offset.
    frames: Vec<(ImageSize, usize)>,
    host: Vec<Mutex<Image<u16, 1>>>,
    /// The frontend sees every camera reduced by two (see [`image::fill_half_from_u8_strided_unchecked`]).
    half: bool,
}
impl std::fmt::Debug for PackedImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackedImages")
            .field("frames", &self.frames)
            .field("bytes", &self.bytes)
            .field("half", &self.half)
            .finish()
    }
}
impl PackedImages {
    /// Copy validated visible rows directly into the reusable upload buffer. With `half`, the frontend sees each
    /// view reduced by two; the bytes stay full size and the device or the host reduces them.
    #[cfg(test)]
    pub(crate) fn fill(&mut self, views: &[ImageView<'_>], half: bool) {
        self.fill_shared(views, half, None);
    }

    pub(crate) fn fill_shared(
        &mut self,
        views: &[ImageView<'_>],
        half: bool,
        owner: Option<&bytes::Bytes>,
    ) {
        self.host
            .resize_with(views.len(), || Mutex::new(image::empty()));
        let total = build_frame_layout(views, &mut self.frames);
        self.half = half;
        let aligned = total.next_multiple_of(4);
        // Only tight views covering the exact upload range can share their owner's bytes.
        if let Some(bytes) = owner
            && views_alias_bytes(views, &self.frames, bytes, total, true)
        {
            self.bytes = bytes.clone();
            return;
        }
        let mut bytes = match std::mem::take(&mut self.bytes).try_into_mut() {
            Ok(bytes) => bytes,
            Err(held) => {
                let spare = self
                    .retired
                    .iter()
                    .position(bytes::Bytes::is_unique)
                    .and_then(|index| self.retired.swap_remove(index).try_into_mut().ok());
                if !held.is_empty() {
                    if self.retired.len() == MAX_RETIRED_SLABS {
                        self.retired.remove(0);
                    }
                    self.retired.push(held);
                }
                spare.unwrap_or_default()
            }
        };
        // The caller just read these frames. Keep the copy on that thread and
        // initialize only alignment padding when a retained upload needs new storage.
        bytes.clear();
        bytes.reserve(aligned);
        for view in views {
            if view.stride == view.width {
                bytes.extend_from_slice(&view.data[..view.width * view.height]);
            } else {
                for row in 0..view.height {
                    let start = row * view.stride;
                    bytes.extend_from_slice(&view.data[start..start + view.width]);
                }
            }
        }
        bytes.resize(aligned, 0);
        self.bytes = bytes.freeze();
    }

    /// Release retained pixel storage without shrinking the reusable frame-layout scratch.
    pub(crate) fn clear_shared(&mut self) {
        self.bytes = bytes::Bytes::new();
        self.frames.clear();
        self.retired.clear();
    }
    /// The full size every camera shares when the frontend sees them reduced by two, for the device's half ingest.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn half_of(&self) -> Option<ImageSize> {
        let (first, _) = *self.frames.first()?;
        (self.half && self.frames.iter().all(|(size, _)| *size == first)).then_some(first)
    }
    #[cfg(feature = "gpu-core")]
    pub(crate) fn bytes(&self) -> &bytes::Bytes {
        &self.bytes
    }
    #[cfg(feature = "gpu-core")]
    pub(crate) fn same_pixels(&self, other: &Self) -> bool {
        self.frames == other.frames
            && self.half == other.half
            && ((self.bytes.as_ptr() == other.bytes.as_ptr()
                && self.bytes.len() == other.bytes.len())
                || self.bytes == other.bytes)
    }

    /// True when `views` carry the exact pixels already packed into `self`, without copying.
    pub(crate) fn matches_views(&self, views: &[ImageView<'_>], half: bool) -> bool {
        self.half == half
            && self.frames.len() == views.len()
            && self
                .frames
                .iter()
                .zip(views)
                .all(|(&(size, offset), view)| {
                    let len = size.width * size.height;
                    size.width == view.width
                        && size.height == view.height
                        && self.bytes.get(offset..offset + len).is_some_and(|packed| {
                            if view.stride == view.width {
                                packed.as_ptr() == view.data.as_ptr() || packed == &view.data[..len]
                            } else {
                                packed
                                    .chunks_exact(size.width)
                                    .zip(view.data.chunks_exact(view.stride))
                                    .all(|(p, s)| p == &s[..size.width])
                            }
                        })
                })
    }

    /// O(1) shallow clone sharing the underlying `bytes::Bytes` allocation.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn clone_packed(&self) -> Self {
        let mut host = Vec::with_capacity(self.frames.len());
        host.resize_with(self.frames.len(), || Mutex::new(image::empty()));
        Self {
            bytes: self.bytes.clone(),
            retired: Vec::new(),
            frames: self.frames.clone(),
            host,
            half: self.half,
        }
    }

    /// Share the packed 8-bit frame bytes for zero-copy keyframe retention when full-resolution.
    #[cfg(feature = "backend")]
    pub(crate) fn packed_u8_frames(&self) -> Option<(bytes::Bytes, Vec<(ImageSize, usize)>)> {
        (!self.half && !self.frames.is_empty()).then(|| (self.bytes.clone(), self.frames.clone()))
    }
}

/// A borrowed frameset; dense callers never take the packed-byte path.
#[derive(Clone, Copy)]
pub enum FrameImages<'a> {
    Dense(&'a [Image<u16, 1>]),
    Packed(&'a PackedImages),
}
impl<'a> FrameImages<'a> {
    pub fn len(self) -> usize {
        match self {
            Self::Dense(v) => v.len(),
            Self::Packed(v) => v.frames.len(),
        }
    }
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
    pub fn get(self, camera: usize) -> FrameImage<'a> {
        match self {
            Self::Dense(v) => FrameImage::dense(&v[camera]),
            Self::Packed(v) => {
                let (full, offset) = v.frames[camera];
                FrameImage {
                    source: FrameSource::Packed {
                        full,
                        half: v.half,
                        bytes: &v.bytes[offset..offset + full.width * full.height],
                        host: &v.host[camera],
                    },
                }
            }
        }
    }
    pub fn iter(self) -> impl ExactSizeIterator<Item = FrameImage<'a>> + Clone {
        (0..self.len()).map(move |camera| self.get(camera))
    }
}
/// One image's geometry and explicit pixel source.
#[derive(Clone, Copy)]
pub struct FrameImage<'a> {
    source: FrameSource<'a>,
}
#[derive(Clone, Copy)]
enum FrameSource<'a> {
    Dense(&'a Image<u16, 1>),
    Packed {
        /// The uploaded size; the frontend sees half of it with `half`.
        full: ImageSize,
        half: bool,
        bytes: &'a [u8],
        host: &'a Mutex<Image<u16, 1>>,
    },
}
impl<'a> FrameImage<'a> {
    pub fn dense(image: &'a Image<u16, 1>) -> Self {
        Self {
            source: FrameSource::Dense(image),
        }
    }
    pub fn size(self) -> ImageSize {
        match self.source {
            FrameSource::Dense(v) => v.size(),
            FrameSource::Packed {
                full, half: false, ..
            } => full,
            FrameSource::Packed {
                full, half: true, ..
            } => ImageSize {
                width: full.width / 2,
                height: full.height / 2,
            },
        }
    }
    pub fn width(self) -> usize {
        self.size().width
    }
    pub fn height(self) -> usize {
        self.size().height
    }
    /// Direct packed 8-bit grayscale view when full-resolution packed bytes are retained.
    pub fn as_u8_slice(self) -> Option<(&'a [u8], usize, usize)> {
        match self.source {
            FrameSource::Packed {
                full,
                half: false,
                bytes,
                ..
            } => Some((bytes, full.width, full.height)),
            _ => None,
        }
    }
    /// Materialize only for a host operation, retaining its allocation.
    pub fn with_dense<T>(
        self,
        body: impl FnOnce(&Image<u16, 1>) -> T,
    ) -> Result<T, image::IngestError> {
        match self.source {
            FrameSource::Dense(v) => Ok(body(v)),
            FrameSource::Packed {
                full,
                half,
                bytes,
                host,
            } => {
                let mut image = host
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                fill_camera(
                    &mut image,
                    &ImageView {
                        width: full.width,
                        height: full.height,
                        stride: full.width,
                        data: bytes,
                    },
                    half,
                )?;
                Ok(body(&image))
            }
        }
    }
}

/// Dense CPU images plus optional zero-copy reference to the original packed 8-bit frame slab.
#[derive(Default)]
pub struct DenseFrames {
    pub(crate) images: Vec<Image<u16, 1>>,
    #[cfg(feature = "backend")]
    packed_u8: Option<(bytes::Bytes, Vec<(ImageSize, usize)>)>,
}

impl std::fmt::Debug for DenseFrames {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(
                self.images
                    .iter()
                    .map(|image| (image.size(), image.as_slice())),
            )
            .finish()
    }
}

impl DenseFrames {
    pub(super) fn prepare(
        &mut self,
        views: &[ImageView<'_>],
        half: bool,
        owner: Option<&bytes::Bytes>,
    ) {
        self.images.resize_with(views.len(), image::empty);
        #[cfg(feature = "backend")]
        {
            self.packed_u8 = if !half && !views.is_empty() {
                owner.and_then(|bytes| {
                    let mut layout = self
                        .packed_u8
                        .take()
                        .map(|(_, layout)| layout)
                        .unwrap_or_default();
                    let total = build_frame_layout(views, &mut layout);
                    views_alias_bytes(views, &layout, bytes, total, false)
                        .then(|| (bytes.clone(), layout))
                })
            } else {
                None
            };
        }
        #[cfg(not(feature = "backend"))]
        let _ = (owner, half);
    }

    pub(crate) fn clear_packed_u8(&mut self) {
        #[cfg(feature = "backend")]
        {
            self.packed_u8 = None;
        }
    }
}

fn build_frame_layout(views: &[ImageView<'_>], layout: &mut Vec<(ImageSize, usize)>) -> usize {
    layout.clear();
    let mut total = 0usize;
    for view in views {
        layout.push((
            ImageSize {
                width: view.width,
                height: view.height,
            },
            total,
        ));
        total += view.width * view.height;
    }
    total
}

fn views_alias_bytes(
    views: &[ImageView<'_>],
    layout: &[(ImageSize, usize)],
    bytes: &bytes::Bytes,
    total: usize,
    require_aligned4: bool,
) -> bool {
    bytes.len() == total
        && (!require_aligned4 || total.is_multiple_of(4))
        && views.iter().zip(layout).all(|(view, &(_, offset))| {
            view.stride == view.width && view.data.as_ptr() == bytes[offset..].as_ptr()
        })
}

pub(super) fn fill_camera(
    image: &mut Image<u16, 1>,
    view: &ImageView<'_>,
    half: bool,
) -> Result<(), image::IngestError> {
    let fill = if half {
        image::fill_half_from_u8_strided_unchecked
    } else {
        image::fill_from_u8_strided_unchecked
    };
    fill(image, view.data, view.width, view.height, view.stride)
}

/// Pipeline-owned input retained across prepare/finish.
pub enum FrameStorage {
    Dense(DenseFrames),
    Packed(PackedImages),
}
impl std::fmt::Debug for FrameStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dense(dense) => dense.fmt(f),
            Self::Packed(images) => images.fmt(f),
        }
    }
}
impl FrameStorage {
    pub(crate) fn new(gpu: bool) -> Self {
        if gpu {
            Self::Packed(PackedImages::default())
        } else {
            Self::Dense(DenseFrames::default())
        }
    }
    /// Retain a frameset; with `half` the frontend sees every view reduced by two.
    #[cfg(test)]
    pub(crate) fn fill(
        &mut self,
        views: &[ImageView<'_>],
        half: bool,
    ) -> Result<(), image::IngestError> {
        self.fill_with_pool(views, half, None, None)
    }

    /// Dense inputs can use the pool to widen or downsample cameras in parallel,
    /// while retaining a zero-copy 8-bit owner slice for keyframe loop-closing.
    pub(crate) fn fill_with_pool(
        &mut self,
        views: &[ImageView<'_>],
        half: bool,
        pool: Option<&crate::frontend::parallel::WorkPool>,
        owner: Option<&bytes::Bytes>,
    ) -> Result<(), image::IngestError> {
        match self {
            Self::Dense(dense) => {
                dense.prepare(views, half, owner);
                let images = &mut dense.images;
                if views.len() >= 2
                    && let Some(tp) =
                        pool.and_then(crate::frontend::parallel::WorkPool::thread_pool)
                {
                    use rayon::prelude::*;
                    tp.install(|| {
                        images
                            .par_iter_mut()
                            .zip(views.par_iter())
                            .try_for_each(|(image, view)| fill_camera(image, view, half))
                    })?;
                } else {
                    for (image, view) in images.iter_mut().zip(views) {
                        fill_camera(image, view, half)?;
                    }
                }
            }
            Self::Packed(images) => images.fill_shared(views, half, owner),
        }
        Ok(())
    }

    /// Share the packed 8-bit frame bytes for zero-copy keyframe retention when full-resolution.
    #[cfg(feature = "backend")]
    pub(crate) fn packed_u8_frames(&self) -> Option<(bytes::Bytes, Vec<(ImageSize, usize)>)> {
        match self {
            Self::Packed(packed) => packed.packed_u8_frames(),
            Self::Dense(dense) => dense.packed_u8.clone(),
        }
    }

    pub(crate) fn view(&self) -> FrameImages<'_> {
        match self {
            Self::Dense(dense) => FrameImages::Dense(&dense.images),
            Self::Packed(images) => FrameImages::Packed(images),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    #[test]
    fn tight_frames_share_the_upload_and_other_views_use_their_own_pixels() {
        let bytes = bytes::Bytes::from_static(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let views = crate::replay::slice_views(&[(2, 2), (2, 2)], &bytes);
        let mut packed = PackedImages::default();
        packed.fill_shared(&views, false, Some(&bytes));
        assert_eq!(packed.bytes.as_ptr(), bytes.as_ptr());
        packed.fill_shared(&[views[1], views[0]], false, Some(&bytes));
        assert_eq!(&packed.bytes[..], &[5, 6, 7, 8, 1, 2, 3, 4]);
    }

    #[test]
    fn released_upload_slab_is_reused_while_its_successor_is_in_flight() {
        let mut packed = PackedImages::default();
        let views = crate::replay::slice_views(&[(2, 2)], &[1, 2, 3, 4]);
        packed.fill(&views, false);
        let first = packed.bytes.clone();
        let ptr = first.as_ptr();
        packed.fill(&views, false);
        let second = packed.bytes.clone();
        assert!(!first.is_unique());
        drop(first);
        packed.fill(&views, false);
        assert_eq!(packed.bytes.as_ptr(), ptr);
        assert_ne!(packed.bytes.as_ptr(), second.as_ptr());
    }

    #[test]
    fn retained_upload_bytes_do_not_change_when_the_next_frame_arrives() {
        let mut packed = PackedImages::default();
        packed.fill(
            &[ImageView {
                data: &[1, 2, 3, 4],
                width: 2,
                height: 2,
                stride: 2,
            }],
            false,
        );
        let in_flight = packed.bytes.clone();
        packed.fill(
            &[ImageView {
                data: &[5, 6, 7, 8],
                width: 2,
                height: 2,
                stride: 2,
            }],
            false,
        );
        assert_eq!(&in_flight[..], &[1, 2, 3, 4]);
        assert_eq!(&packed.bytes[..], &[5, 6, 7, 8]);
    }

    #[cfg(feature = "gpu-core")]
    #[test]
    fn upload_shares_the_packed_storage_without_a_host_copy() {
        let mut packed = PackedImages::default();
        packed.fill(
            &[ImageView {
                data: &[1, 2, 3, 4],
                width: 2,
                height: 2,
                stride: 2,
            }],
            false,
        );
        let pointer = packed.bytes.as_ptr();
        let upload = cubecl::bytes::Bytes::from_shared(
            packed.bytes.clone(),
            cubecl::bytes::AllocationProperty::Native,
        );
        assert_eq!(upload.as_ptr(), pointer);
        drop(upload);
        packed.fill(
            &[ImageView {
                data: &[9, 8, 7, 6],
                width: 2,
                height: 2,
                stride: 2,
            }],
            false,
        );
        assert_eq!(packed.bytes.as_ptr(), pointer);
    }

    #[test]
    fn odd_camera_frames_and_cpu_fallback_refill_keep_their_own_pixels() {
        let mut packed = PackedImages::default();
        let a = ImageView {
            data: &[1, 2, 3, 99],
            width: 3,
            height: 1,
            stride: 4,
        };
        let b = ImageView {
            data: &[4, 5, 6, 98],
            width: 3,
            height: 1,
            stride: 4,
        };
        packed.fill(&[a, b], false);
        assert_eq!(&packed.bytes[..], &[1, 2, 3, 4, 5, 6, 0, 0]);
        let pointer = FrameImages::Packed(&packed)
            .get(1)
            .with_dense(|image| {
                assert_eq!(image.as_slice(), &[1024, 1280, 1536]);
                image.as_slice().as_ptr()
            })
            .unwrap();
        packed.fill(&[b, a], false);
        FrameImages::Packed(&packed)
            .get(1)
            .with_dense(|image| {
                assert_eq!(image.as_slice(), &[256, 512, 768]);
                assert_eq!(image.as_slice().as_ptr(), pointer);
            })
            .unwrap();
    }

    #[test]
    fn half_input_is_level_one_of_the_cpu_pyramid_on_both_storages() {
        let (width, height) = (130usize, 98usize);
        let data: Vec<u8> = (0..width * height)
            .map(|i| ((i * 37) % 251) as u8)
            .collect();
        let view = ImageView {
            data: &data,
            width,
            height,
            stride: width,
        };
        let mut full = image::empty();
        image::fill_from_u8_strided_unchecked(&mut full, &data, width, height, width).unwrap();
        let mut plan =
            kornia_staging_imgproc::pyramid::PyramidPlanU16::new(full.size(), 2).unwrap();
        plan.run(&full).unwrap();
        let expected = &plan.levels()[1];
        for gpu in [false, true] {
            let mut storage = FrameStorage::new(gpu);
            storage.fill(&[view, view], true).unwrap();
            let images = storage.view();
            assert_eq!(images.get(1).size(), expected.size(), "gpu {gpu}");
            images
                .get(1)
                .with_dense(|image| assert!(image.as_slice() == expected.as_slice(), "gpu {gpu}"))
                .unwrap();
        }
    }

    #[test]
    fn packed_input_ignores_padding_and_keeps_host_storage_empty() {
        let views = [ImageView {
            data: &[1, 2, 99, 3, 4, 98],
            width: 2,
            height: 2,
            stride: 3,
        }];
        let mut packed = PackedImages::default();
        packed.fill(&views, false);
        assert_eq!(packed.bytes.as_ref(), &[1, 2, 3, 4]);
        assert!(packed.host[0].lock().unwrap().as_slice().is_empty());
        let pointer = packed.bytes.as_ptr();
        packed.fill(&views, false);
        assert_eq!(pointer, packed.bytes.as_ptr());
        FrameImages::Packed(&packed)
            .get(0)
            .with_dense(|image| {
                assert_eq!(image.as_slice(), &[256, 512, 768, 1024]);
            })
            .unwrap();
    }
}
