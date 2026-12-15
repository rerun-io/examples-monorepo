//! One snapshot per completed batch.
use crate::dataset::{DatasetManifest, LoadedFrame, mat4_from_row_major};
use anyhow::Result;
use brush_render::gaussian_splats::Splats;
use rerun::{Pinhole, Quaternion, RecordingStream, Scalars, Transform3D};

pub fn start(path: &std::path::Path) -> Result<RecordingStream> {
    Ok(rerun::RecordingStreamBuilder::new("k1-splat").save(path)?)
}

pub async fn snapshot(
    rec: &RecordingStream,
    m: &DatasetManifest,
    f: &LoadedFrame,
    map: &Splats,
    step_ms: f64,
) -> Result<()> {
    rec.set_time_sequence("frame", f.record.seq_index as i64);
    rec.log(
        "world/camera",
        &Transform3D::from_translation_rotation(
            f.position.to_array(),
            Quaternion::from_xyzw(f.rotation.to_array()),
        ),
    )?;
    rec.log(
        "world/camera/rgb",
        &Pinhole::from_focal_length_and_resolution(
            [m.fx as f32, m.fy as f32],
            [m.width as f32, m.height as f32],
        )
        .with_principal_point([m.cx as f32, m.cy as f32]),
    )?;
    rec.log(
        "world/camera/rgb",
        &rerun::Image::from_rgb24(f.rgb.clone(), [f.width, f.height]),
    )?;
    let (fx, fy, cx, cy) = if let Some(d) = &m.depth_camera {
        let (_, q, t) = mat4_from_row_major(&d.cam_t_depth_cam).to_scale_rotation_translation();
        rec.log(
            "world/camera/stereo",
            &Transform3D::from_translation_rotation(
                t.to_array(),
                Quaternion::from_xyzw(q.to_array()),
            ),
        )?;
        (d.fx, d.fy, d.cx, d.cy)
    } else {
        (m.fx, m.fy, m.cx, m.cy)
    };
    rec.log(
        "world/camera/stereo/depth",
        &Pinhole::from_focal_length_and_resolution(
            [fx as f32, fy as f32],
            [f.depth_width as f32, f.depth_height as f32],
        )
        .with_principal_point([cx as f32, cy as f32]),
    )?;
    let bytes: Vec<u8> = f
        .depth_m
        .iter()
        .flat_map(|v| ((v * 1000.).round() as u16).to_le_bytes())
        .collect();
    rec.log(
        "world/camera/stereo/depth",
        &rerun::DepthImage::from_gray16(bytes, [f.depth_width, f.depth_height]).with_meter(1000.),
    )?;
    let transforms = map
        .transforms
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let sh = map
        .sh_coeffs
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let alpha = map
        .opacities()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let rows = transforms.chunks_exact(10);
    let colors = sh
        .chunks_exact(sh.len() / alpha.len())
        .zip(alpha)
        .map(|(c, a)| {
            let byte = |v: f32| (v.clamp(0., 1.) * 255.).round() as u8;
            let dc = |x| byte(0.5 + 0.2820948 * x);
            rerun::Color::from_unmultiplied_rgba(dc(c[0]), dc(c[1]), dc(c[2]), byte(a))
        });
    let splats = rerun::GaussianSplats3D::new(rows.clone().map(|t| [t[0], t[1], t[2]]))
        .with_scales(rows.clone().map(|t| [t[7].exp(), t[8].exp(), t[9].exp()]))
        .with_quaternions(rows.map(|t| {
            Quaternion::from_xyzw(
                glam::Quat::from_xyzw(t[4], t[5], t[6], t[3])
                    .normalize()
                    .to_array(),
            )
        }))
        .with_colors(colors);
    rec.log("world/map", &splats)?;
    rec.log("training/splats", &Scalars::single(map.num_splats() as f64))?;
    rec.log("training/step_ms", &Scalars::single(step_ms))?;
    Ok(())
}
