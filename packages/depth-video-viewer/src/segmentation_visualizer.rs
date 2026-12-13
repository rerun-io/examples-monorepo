use anyhow::{Context as _, ensure};
use re_sdk_types::{
    components::DrawOrder,
    encodings::{ChannelDatatype, ImageFormat},
    image::ImageKind,
};
use re_viewer::external::{
    re_log_types::EntityPath, re_sdk_types, re_view_spatial::EntityDepthOffsets, re_viewer_context,
};
use re_viewer_context::{ImageInfo, ImageStats, StoredBlobCacheKey};
use std::io::Cursor;

// Rerun caches the annotation palette by row ID alone while deriving its height from stats.
// U8 uses 255 (1 row, matching stock U8 SegmentationImage); U16 fixes 65535 (256 rows).
pub fn mask_palette(image: &ImageInfo) -> ImageStats {
    let max = match image.format.datatype() {
        ChannelDatatype::U8 => f64::from(u8::MAX),
        _ => f64::from(u16::MAX),
    };
    ImageStats {
        range: Some((0.0, max)),
        finite_range: (0.0, max),
    }
}

pub fn image_bounds(offsets: &EntityDepthOffsets) -> (i16, i16) {
    // Rerun assigns offsets to shapes too. Only image layers anchor mask placement.
    const IMAGES: &[&str] = &[
        "Image",
        "EncodedImage",
        "DepthImage",
        "EncodedDepthImage",
        "VideoStream",
        "VideoFrameReference",
        "SegmentationImage",
    ];
    let mut it = offsets
        .per_entity_and_visualizer
        .iter()
        .filter(|((id, _), _)| IMAGES.contains(&id.as_str()))
        .map(|(_, &z)| z);
    let first = it.next().unwrap_or(0);
    it.fold((first, first), |(lo, hi), z| (lo.min(z), hi.max(z)))
}

pub fn rank_masks<T>(
    mut layers: Vec<(DrawOrder, EntityPath, T)>,
    bottom: i16,
    top: i16,
) -> impl Iterator<Item = (EntityPath, T, i16)> {
    layers.sort_by(|(a, pa, _), (b, pb, _)| a.0.0.total_cmp(&b.0.0).then_with(|| pa.cmp(pb)));
    let base = DrawOrder::DEFAULT_IMAGE.0.0;
    let below = layers.partition_point(|(o, _, _)| o.0.0.total_cmp(&base).is_lt());
    layers
        .into_iter()
        .enumerate()
        .map(move |(i, (_, path, layer))| {
            let offset = if i < below {
                bottom.saturating_sub_unsigned(u16::try_from(below - i).unwrap_or(u16::MAX))
            } else {
                top.saturating_add_unsigned(u16::try_from(i - below + 1).unwrap_or(u16::MAX))
            };
            (path, layer, offset)
        })
}

pub fn decode_png(hash: StoredBlobCacheKey, bytes: &[u8]) -> anyhow::Result<ImageInfo> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    // Expanding samples would scale grayscale IDs and replace palette indices with colors.
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info()?;
    let info = reader.info();
    let (color, pixels) = (
        info.color_type,
        u64::from(info.width) * u64::from(info.height),
    );
    ensure!(info.animation_control.is_none(), "Animated mask PNG");
    ensure!(
        matches!(color, png::ColorType::Grayscale | png::ColorType::Indexed),
        "Class IDs require grayscale or indexed PNG, got {color:?}"
    );
    // The decoder's allocation limit excludes the unpacked output.
    ensure!(pixels <= 128 * 1024 * 1024, "Mask exceeds 128 MP");
    let mut buffer = vec![0; reader.output_buffer_size().context("PNG size overflow")?];
    let frame = reader.next_frame(&mut buffer)?;
    reader.finish()?;
    buffer.truncate(frame.buffer_size());
    let datatype = match frame.bit_depth {
        png::BitDepth::Sixteen => {
            buffer
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .for_each(|p| p.swap(0, 1));
            ChannelDatatype::U16
        }
        png::BitDepth::Eight => ChannelDatatype::U8,
        packed => {
            let (bits, mask) = (packed as usize, (1_u8 << packed as usize) - 1);
            let mut ids = Vec::with_capacity(pixels as usize);
            // Each row starts on a byte boundary, with the first ID in the high bits.
            for line in buffer.chunks_exact(frame.line_size) {
                for x in 0..frame.width as usize {
                    let bit = x * bits;
                    ids.push((line[bit / 8] >> (8 - bits - bit % 8)) & mask);
                }
            }
            buffer = ids;
            ChannelDatatype::U8
        }
    };
    let format = ImageFormat::segmentation([frame.width, frame.height], datatype);
    Ok(ImageInfo {
        buffer_content_hash: hash,
        buffer: buffer.into(),
        format,
        kind: ImageKind::Segmentation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segmentation_archetype::Mask;
    use png::{BitDepth, ColorType};
    use re_sdk_types::RowId;

    fn png_key() -> StoredBlobCacheKey {
        StoredBlobCacheKey::new(RowId::new(), Mask::component("blob"))
    }

    fn png(color: ColorType, depth: BitDepth, pixels: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, 3, 2);
            encoder.set_depth(depth);
            encoder.set_color(color);
            if color == ColorType::Indexed {
                encoder.set_palette(vec![255; 3 << depth as usize]);
            }
            encoder
                .write_header()
                .unwrap()
                .write_image_data(pixels)
                .unwrap();
        }
        bytes
    }

    #[test]
    fn palette_height_stays_fixed_across_class_256() {
        for id in [2_u16, 256, 2] {
            let bytes = png(
                ColorType::Grayscale,
                BitDepth::Sixteen,
                &id.to_be_bytes().repeat(6),
            );
            let image = decode_png(png_key(), &bytes).unwrap();
            let max = ImageStats::from_image(&image).range.unwrap().1;
            assert_eq!(max as u16, id);
            let rows = (mask_palette(&image).range.unwrap().1 as usize + 1).div_ceil(256);
            assert_eq!(rows, 256);
            assert!(usize::from(id) / 256 < rows);
        }
        let u8_png = decode_png(
            png_key(),
            &png(ColorType::Indexed, BitDepth::Eight, &[1; 6]),
        )
        .unwrap();
        assert_eq!(mask_palette(&u8_png).range, Some((0.0, 255.0)));
    }

    #[test]
    fn fractional_and_negative_orders_rank_around_images() {
        let layers = [
            ("b", 0.1),
            ("low", -30.0),
            ("middle", -5.0),
            ("a", 0.1),
            ("high", 0.4),
            ("below", -10.5),
            ("equal", -10.0),
        ];
        let masks = layers
            .into_iter()
            .map(|(name, order): (_, f32)| (DrawOrder::from(order), EntityPath::from(name), name))
            .collect();
        let ranked: Vec<_> = rank_masks(masks, -2, 2)
            .map(|(_, name, offset)| (name, offset))
            .collect();
        assert_eq!(
            ranked,
            [
                ("low", -4),
                ("below", -3),
                ("equal", 3),
                ("middle", 4),
                ("a", 5),
                ("b", 6),
                ("high", 7)
            ]
        );
    }

    #[test]
    fn truncated_iend_is_not_a_complete_mask() {
        let bytes = png(ColorType::Grayscale, BitDepth::Eight, &[0; 6]);
        for cut in [1, 12, 18] {
            assert!(decode_png(png_key(), &bytes[..bytes.len() - cut]).is_err());
        }
    }

    /// PNG expansion turns 2 into 170 or a palette color, and reading padding as IDs shifts the next row.
    #[test]
    fn packed_ids_restart_at_each_scanline() {
        for color in [ColorType::Grayscale, ColorType::Indexed] {
            for (bits, packed, ids) in [
                (BitDepth::One, &[0xa0, 0x40][..], [1, 0, 1, 0, 1, 0]),
                (BitDepth::Two, &[0x18, 0xe4], [0, 1, 2, 3, 2, 1]),
                (
                    BitDepth::Four,
                    &[0x03, 0xf0, 0xb2, 0x10],
                    [0, 3, 15, 11, 2, 1],
                ),
                (
                    BitDepth::Eight,
                    &[0, 1, 2, 17, 128, 255],
                    [0, 1, 2, 17, 128, 255],
                ),
            ] {
                let image = decode_png(png_key(), &png(color, bits, packed)).unwrap();
                assert_eq!(&image.buffer[..], ids);
                assert_eq!(image.kind, ImageKind::Segmentation);
                assert_eq!([image.width(), image.height()], [3, 2]);
            }
        }
    }

    /// PNG stores 16-bit IDs big endian, which would swap class 1 and class 256 on upload.
    #[test]
    fn gray16_is_little_endian() {
        let bytes = png(
            ColorType::Grayscale,
            BitDepth::Sixteen,
            &[0, 1, 1, 0, 2, 3, 4, 5, 6, 7, 8, 9],
        );
        let image = decode_png(png_key(), &bytes).unwrap();
        assert_eq!(image.format.channel_datatype, Some(ChannelDatatype::U16));
        assert_eq!(&image.buffer[..], &[1, 0, 0, 1, 3, 2, 5, 4, 7, 6, 9, 8]);
    }

    /// Treating a color or alpha channel as IDs silently creates false classes.
    #[test]
    fn multichannel_png_is_ambiguous() {
        for color in [ColorType::Rgb, ColorType::Rgba, ColorType::GrayscaleAlpha] {
            let bytes = png(color, BitDepth::Eight, &vec![0; 6 * color.samples()]);
            assert!(decode_png(png_key(), &bytes).is_err());
        }
    }
}
