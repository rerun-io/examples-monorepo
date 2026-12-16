//! Pure-Rust `re_rav1d` AV1 software decoder (used as automatic fallback when VideoToolbox lacks AV1,
//! e.g. on iOS Simulator, or when `decoder = "sw"` is requested).

use super::CameraDecoder;
use kornia_image::ImageSize;
use slam_rs::catalog::luma::LumaConverter;
use slam_rs::catalog::reader::Packet;

#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub(crate) struct Rav1dCameraDecoder {
    decoder: re_rav1d::Decoder,
    converter: LumaConverter,
}

#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
impl Rav1dCameraDecoder {
    pub(crate) fn new(converter: LumaConverter) -> Result<Self, String> {
        let mut settings = re_rav1d::Settings::new();
        settings.set_n_threads(2);
        settings.set_max_frame_delay(1);
        let decoder = re_rav1d::Decoder::with_settings(&settings)
            .map_err(|e| format!("re_rav1d open: {e:?}"))?;
        Ok(Self { decoder, converter })
    }
}

impl CameraDecoder for Rav1dCameraDecoder {
    fn decode_one(&mut self, packet: &Packet, mut dst: Option<&mut [u8]>) -> Result<(), String> {
        let mut pending = Some(packet.data.as_ref().to_vec());
        let mut got_picture = false;
        while !got_picture {
            if let Some(data) = pending.take() {
                match self.decoder.send_data(data, None, Some(packet.t), None) {
                    Ok(()) | Err(re_rav1d::Error::Again) => {}
                    Err(e) => return Err(format!("re_rav1d send_data: {e:?}")),
                }
            } else {
                match self.decoder.send_pending_data() {
                    Ok(()) | Err(re_rav1d::Error::Again) => {}
                    Err(e) => return Err(format!("re_rav1d send_pending_data: {e:?}")),
                }
            }
            match self.decoder.get_picture() {
                Ok(pic) => {
                    if let Some(out) = dst.as_deref_mut() {
                        let plane = pic.plane(re_rav1d::PlanarImageComponent::Y);
                        let stride = pic.stride(re_rav1d::PlanarImageComponent::Y) as usize;
                        let full_range =
                            matches!(pic.color_range(), re_rav1d::pixel::YUVRange::Full);
                        self.converter
                            .convert(
                                plane.as_ref(),
                                ImageSize {
                                    width: pic.width() as usize,
                                    height: pic.height() as usize,
                                },
                                stride,
                                full_range,
                                Some(out),
                            )
                            .map_err(|e| e.to_string())?;
                    }
                    got_picture = true;
                }
                Err(re_rav1d::Error::Again) => {
                    if pending.is_none() {
                        // A temporal unit with no visible output frame should not occur in Rerun VideoStream,
                        // but avoid spinning indefinitely if one does.
                        return Err("re_rav1d returned Again after full packet".into());
                    }
                }
                Err(e) => return Err(format!("re_rav1d get_picture: {e:?}")),
            }
        }
        Ok(())
    }
}
