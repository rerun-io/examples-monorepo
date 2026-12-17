//! Catalog replay conversion over borrowed decoder planes.
use crate::catalog::Packet;
use anyhow::{Result, bail, ensure};
use kornia_image::ImageSize;
use kornia_staging_io::video::{ColorRange, PacketCodec, decode_packets};
use slam_rs::catalog::VideoCodec;
use slam_rs::catalog::luma::LumaConverter;

fn dav1d_library() -> String {
    std::env::var("SLAM_RS_DAV1D_LIB").unwrap_or_else(|_| {
        if cfg!(target_os = "macos") {
            // The conda toolchain gives macOS binaries no rpath, so name the active env's copy.
            std::env::var("CONDA_PREFIX").map_or("libdav1d.6.dylib".into(), |prefix| {
                format!("{prefix}/lib/libdav1d.6.dylib")
            })
        } else {
            // The conda toolchain writes the env's lib directory into the binary's RUNPATH.
            "libdav1d.so.6".into()
        }
    })
}

pub(super) fn decode<'a>(
    packets: &[Packet],
    codec: VideoCodec,
    downscale: u32,
    width: usize,
    height: usize,
    mut output: impl FnMut(usize) -> Option<&'a mut [u8]>,
) -> Result<()> {
    let geometry = LumaConverter::new(ImageSize { width, height }, downscale as usize)?;
    let library = dav1d_library();
    let codec = match codec {
        VideoCodec::H264 => PacketCodec::H264,
        VideoCodec::Av1 => PacketCodec::Av1 { library: &library },
        VideoCodec::H265 => bail!("H.265 video has no CPU decoder in this build"),
    };
    let count = decode_packets(
        packets.iter().map(|p| p.data.as_ref()),
        codec,
        |index, y, size, stride, range| {
            kornia_staging_io::video::validate_y_plane(y, size, stride)?;
            geometry.validate_plane(y, size, stride)?;
            // Legacy replay copies H.264 luma without range expansion, regardless of metadata.
            let bypass_range = codec == PacketCodec::H264 || range == ColorRange::Full;
            geometry.copy_validated(y, stride, bypass_range, output(index))
        },
    )?;
    ensure!(
        count == packets.len(),
        "decoded {count} frames from {} packets",
        packets.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h264_replay_preserves_native_luma_without_range_conversion() -> Result<()> {
        let packets = [Packet {
            t: 0,
            data: include_bytes!(
                "../../../../kornia-staging/crates/kornia-staging-io/tests/data/black-16.h264"
            )
            .to_vec()
            .into(),
        }];
        for downscale in [1, 2] {
            let width = 16 / downscale as usize;
            let mut pixels = vec![0; width * width];
            let mut destination = Some(pixels.as_mut_slice());
            decode(
                &packets,
                VideoCodec::H264,
                downscale,
                width,
                width,
                |index| {
                    assert_eq!(index, 0);
                    destination.take()
                },
            )?;
            assert!(destination.is_none());
            assert_eq!(pixels, vec![16; width * width]);
        }
        Ok(())
    }

    #[test]
    fn invalid_picture_does_not_request_output_storage() {
        let geometry = LumaConverter::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            1,
        )
        .unwrap();
        let mut requests = 0;
        let result = decode_packets(
            [include_bytes!(
                "../../../../kornia-staging/crates/kornia-staging-io/tests/data/black-16.h264"
            )
            .as_slice()],
            PacketCodec::H264,
            |_, y, size, stride, range| {
                geometry.validate_plane(y, size, stride)?;
                requests += 1;
                geometry.copy_validated(y, stride, range == ColorRange::Full, None)
            },
        );
        assert!(result.is_err());
        assert_eq!(requests, 0);
    }
}
