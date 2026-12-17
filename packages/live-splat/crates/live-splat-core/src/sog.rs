//! PlayCanvas SOG v2 for the canonical viewer. Brush arrays stay on the CPU.
use anyhow::{Context, Result, ensure};
use brush_serde::SplatData;
use image::{ExtendedColorType, ImageEncoder, codecs::webp::WebPEncoder};
use rayon::prelude::*;
use serde_json::json;
use std::collections::BTreeMap;

/// Validated Brush rows, with SH in coefficient-major RGB order per splat.
pub struct Scene<'a> {
    pub(crate) means: &'a [[f32; 3]],
    pub(crate) rotations: &'a [[f32; 4]],
    pub(crate) scales: &'a [[f32; 3]],
    pub(crate) logits: &'a [f32],
    pub(crate) sh: &'a [[f32; 3]],
    pub(crate) stride: usize,
    pub(crate) degree: u32,
}

pub struct Encoded {
    pub meta: String,
    pub planes: BTreeMap<&'static str, Vec<u8>>,
    pub order: Vec<u32>,
}

fn codebook(values: impl Iterator<Item = f32>) -> Vec<f64> {
    let mut sorted: Vec<_> = values.collect();
    sorted.sort_unstable_by(f32::total_cmp);
    (0..256)
        .map(|i| sorted[(i * (sorted.len() - 1) + 127) / 255] as f64)
        .collect()
}

fn nearest(book: &[f64], value: f32) -> u8 {
    let v = value as f64;
    let hi = book.partition_point(|&x| x < v);
    if hi == 256 || (hi > 0 && v - book[hi - 1] < book[hi] - v) {
        (hi - 1) as u8
    } else {
        hi as u8
    }
}

fn webp(mut pixels: Vec<u8>, width: usize) -> Result<Vec<u8>> {
    let height = pixels.len().div_ceil(4 * width);
    pixels.resize(width * height * 4, 255);
    let mut bytes = Vec::new();
    WebPEncoder::new_lossless(&mut bytes).write_image(
        &pixels,
        width as u32,
        height as u32,
        ExtendedColorType::Rgba8,
    )?;
    Ok(bytes)
}

fn signed_log(x: f32) -> f64 {
    (x as f64).abs().ln_1p().copysign(x as f64)
}

fn smallest_three(rotation: [f32; 4]) -> [u8; 4] {
    let k = (0..4)
        .max_by(|&a, &b| rotation[a].abs().total_cmp(&rotation[b].abs()))
        .unwrap();
    let mut rgba = [252 + k as u8; 4];
    for (byte, axis) in rgba.iter_mut().zip((0..4).filter(|&a| a != k)) {
        let c = rotation[axis] * rotation[k].signum();
        *byte = ((c * std::f32::consts::SQRT_2 + 1.) * 127.5).round() as u8;
    }
    rgba
}

impl<'a> Scene<'a> {
    pub fn num_splats(&self) -> usize {
        self.means.len()
    }

    pub fn sh_degree(&self) -> u32 {
        self.degree
    }

    pub fn new(data: &'a SplatData) -> Result<Self> {
        let n = data.num_splats();
        ensure!(
            (1..=16384 * 16384).contains(&n),
            "invalid SOG splat count {n}"
        );
        let rotations = data.rotations.as_deref().context("missing rotations")?;
        let scales = data.log_scales.as_deref().context("missing log scales")?;
        let logits = data.raw_opacities.as_deref().context("missing opacity")?;
        let sh = data.sh_coeffs.as_deref().context("missing SH")?;
        ensure!(
            data.means.len() == 3 * n
                && rotations.len() == 4 * n
                && scales.len() == 3 * n
                && logits.len() == n,
            "inconsistent Brush row counts"
        );
        let stride = sh.len() / (3 * n);
        let degree = stride.isqrt();
        ensure!(
            sh.len() == 3 * n * stride && degree * degree == stride && (1..=4).contains(&degree),
            "expected SH degree 0..3"
        );
        ensure!(
            [&data.means[..], rotations, scales, logits, sh]
                .into_iter()
                .flatten()
                .all(|v| v.is_finite()),
            "non-finite Brush data"
        );
        Ok(Self {
            means: data.means.as_chunks().0,
            rotations: rotations.as_chunks().0,
            scales: scales.as_chunks().0,
            logits,
            sh: sh.as_chunks().0,
            stride,
            degree: degree as u32 - 1,
        })
    }

    pub(crate) fn rotation(&self, i: usize) -> [f32; 4] {
        glam::Vec4::from_array(self.rotations[i])
            .try_normalize()
            .unwrap_or(glam::Vec4::X)
            .to_array()
    }

    pub(crate) fn alpha(&self, i: usize) -> u8 {
        (255. / (1. + (-self.logits[i]).exp())).round() as u8
    }

    // Median cut in SH space keeps similar lobes together. Split along the
    // widest coefficient until each leaf fits the palette budget.
    fn sh_palette(
        &self,
        indices: &mut [usize],
        leaf_size: usize,
        palette: &mut Vec<[f32; 3]>,
        labels: &mut [u16],
    ) {
        let rest = self.stride - 1;
        let coefficients = |i: usize| &self.sh[i * self.stride + 1..(i + 1) * self.stride];
        let mut lo = [f32::INFINITY; 45];
        let mut hi = [f32::NEG_INFINITY; 45];
        for &i in indices.iter() {
            for (j, &v) in coefficients(i).as_flattened().iter().enumerate() {
                lo[j] = lo[j].min(v);
                hi[j] = hi[j].max(v);
            }
        }
        let range = |j: usize| hi[j] - lo[j];
        let axis = (0..rest * 3)
            .max_by(|&a, &b| range(a).total_cmp(&range(b)))
            .unwrap();
        if indices.len() > leaf_size && range(axis) > 0. {
            let mid = indices.len() / 2;
            let key = |i| coefficients(i).as_flattened()[axis];
            indices.select_nth_unstable_by(mid, |&i, &j| key(i).total_cmp(&key(j)));
            let (left, right) = indices.split_at_mut(mid);
            self.sh_palette(left, leaf_size, palette, labels);
            self.sh_palette(right, leaf_size, palette, labels);
            return;
        }
        let label = (palette.len() / rest) as u16;
        let mut sum = [[0f64; 3]; 15];
        for &i in indices.iter() {
            labels[i] = label;
            for (total, rgb) in sum.iter_mut().zip(coefficients(i)) {
                for a in 0..3 {
                    total[a] += rgb[a] as f64;
                }
            }
        }
        palette.extend(
            sum[..rest]
                .iter()
                .map(|rgb| rgb.map(|v| (v / indices.len() as f64) as f32)),
        );
    }

    pub fn encode(&self) -> Result<Encoded> {
        let order = crate::fast_train::morton_sort_permutation(self.means);
        let n = order.len();
        // image-webp predicts each texel from the row above. Narrow planes
        // keep predictors close in Morton order, within VP8L’s height limit.
        let width = n.div_ceil(16384).next_multiple_of(4);
        let mut mins = [f64::INFINITY; 3];
        let mut maxs = [f64::NEG_INFINITY; 3];
        for p in self.means {
            for a in 0..3 {
                let v = signed_log(p[a]);
                mins[a] = mins[a].min(v);
                maxs[a] = maxs[a].max(v);
            }
        }
        let scales = codebook(self.scales.iter().flatten().copied());
        let dc = codebook(self.sh.iter().step_by(self.stride).flatten().copied());
        let mut meta = json!({
            "version":2, "count":n,
            "means":{"mins":mins,"maxs":maxs,"files":["means_l.webp","means_u.webp"]},
            "scales":{"codebook":scales,"files":["scales.webp"]},
            "quats":{"files":["quats.webp"]},
            "sh0":{"codebook":dc,"files":["sh0.webp"]}
        });
        let mut inputs = Vec::new();
        let mut pack = |name, texel: &dyn Fn(usize) -> [u8; 4]| {
            let pixels = order.iter().flat_map(|&i| texel(i as usize)).collect();
            inputs.push((name, pixels, width));
        };
        for (byte, name) in ["means_l", "means_u"].into_iter().enumerate() {
            pack(name, &|i| {
                let mut rgba = [255; 4];
                for a in 0..3 {
                    let span = maxs[a] - mins[a];
                    let t = if span == 0. {
                        0.
                    } else {
                        (signed_log(self.means[i][a]) - mins[a]) / span
                    };
                    rgba[a] = ((t * 65535.).round() as u16).to_le_bytes()[byte];
                }
                rgba
            });
        }
        pack("quats", &|i| smallest_three(self.rotation(i)));
        pack("scales", &|i| {
            let [r, g, b] = self.scales[i].map(|v| nearest(&scales, v));
            [r, g, b, 255]
        });
        pack("sh0", &|i| {
            let [r, g, b] = self.sh[i * self.stride].map(|v| nearest(&dc, v));
            [r, g, b, self.alpha(i)]
        });
        if self.degree > 0 {
            let rest = self.stride - 1;
            // Binary subdivision to at most 2^16 palette entries (v2 labels).
            let leaf_size = if n <= 256 {
                1
            } else {
                16.max(n.div_ceil(65536))
            };
            let mut palette = Vec::new();
            let mut ids = vec![0; n];
            self.sh_palette(
                &mut (0..n).collect::<Vec<_>>(),
                leaf_size,
                &mut palette,
                &mut ids,
            );
            let count = palette.len() / rest;
            let labels = order
                .iter()
                .flat_map(|&i| {
                    let [lo, hi] = ids[i as usize].to_le_bytes();
                    [lo, hi, 0, 255]
                })
                .collect();
            let ac = codebook(palette.iter().flatten().copied());
            let pixels = palette
                .into_iter()
                .flat_map(|rgb| {
                    let [r, g, b] = rgb.map(|v| nearest(&ac, v));
                    [r, g, b, 255]
                })
                .collect();
            inputs.push(("shN_centroids", pixels, 64 * rest));
            inputs.push(("shN_labels", labels, width));
            meta["shN"] = json!({"bands":self.degree,"count":count,"codebook":ac,"files":["shN_centroids.webp","shN_labels.webp"]});
        }
        let planes = inputs
            .into_par_iter()
            .map(|(name, pixels, width)| Ok((name, webp(pixels, width)?)))
            .collect::<Result<_>>()?;
        Ok(Encoded {
            meta: meta.to_string(),
            planes,
            order,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brush_serde::SplatData;

    fn synthetic(n: usize) -> SplatData {
        let ramp = |i: usize| (i % n) as f32 / (n - 1) as f32;
        SplatData {
            means: (0..n)
                .flat_map(|i| [1, 37, 173].map(|k| 40. * ramp(i * k) - 20.))
                .collect(),
            rotations: Some(
                (0..n)
                    .flat_map(|i| {
                        let mut q = [0.3, -0.42, 0.12, -0.2];
                        q[i % 4] = if i % 8 < 4 { 1. } else { -1. } * (1. + ramp(i));
                        q
                    })
                    .collect(),
            ),
            log_scales: Some((0..3 * n).map(|i| 9. * ramp(i * 13) - 8.).collect()),
            sh_coeffs: Some((0..3 * n).map(|i| 3.5 * ramp(i * 17) - 1.75).collect()),
            raw_opacities: Some((0..n).map(|i| 20. * ramp(i) - 10.).collect()),
        }
    }

    #[test]
    fn sog_v2_roundtrip_matches_gsplat_core_dequant() -> anyhow::Result<()> {
        let data = synthetic(1000);
        let scene = Scene::new(&data)?;
        let encoded = scene.encode()?;
        let meta: serde_json::Value = serde_json::from_str(&encoded.meta)?;
        assert_eq!(meta["version"], 2);
        assert_eq!(meta["count"], 1000);
        assert!(meta.get("shN").is_none());
        let decode = |name: &str| {
            let bytes = &encoded.planes[name];
            assert_eq!(&bytes[12..16], b"VP8L");
            let img = image::load_from_memory(bytes).unwrap().into_rgba8();
            assert_eq!(img.width() % 4, 0);
            img.into_raw()
        };
        let [lo, hi, rot, scale, dc] = ["means_l", "means_u", "quats", "scales", "sh0"].map(decode);
        for (row, i) in crate::fast_train::morton_sort_permutation(scene.means)
            .into_iter()
            .enumerate()
        {
            let i = i as usize;
            let j = row * 4;
            let mut q = [0f64; 4];
            let k = (rot[j + 3] - 252) as usize;
            let mut sum = 0.;
            for (axis, byte) in (0..4).filter(|a| *a != k).zip(&rot[j..j + 3]) {
                q[axis] = (*byte as f64 / 255. * 2. - 1.) / std::f64::consts::SQRT_2;
                sum += q[axis] * q[axis];
            }
            q[k] = (1. - sum).max(0.).sqrt();
            let original = glam::DVec4::from_array(scene.rotations[i].map(f64::from)).normalize();
            let dot = original.dot(glam::DVec4::from_array(q)).abs().min(1.);
            assert!(2. * dot.acos().to_degrees() < 1.5);
            for a in 0..3 {
                let min = meta["means"]["mins"][a].as_f64().unwrap();
                let max = meta["means"]["maxs"][a].as_f64().unwrap();
                let code = u16::from_le_bytes([lo[j + a], hi[j + a]]);
                let v = min + (max - min) * (code as f64 / 65535.);
                assert!(((v.signum() * v.abs().exp_m1()) as f32 - scene.means[i][a]).abs() < 2e-3);
                let lookup =
                    |key: &str, b: u8| meta[key]["codebook"][b as usize].as_f64().unwrap() as f32;
                assert!((lookup("scales", scale[j + a]) - scene.scales[i][a]).abs() < 0.05);
                assert!((lookup("sh0", dc[j + a]) - scene.sh[i][a]).abs() < 0.03);
            }
            let opacity = 1. / (1. + (-scene.logits[i]).exp());
            assert!((dc[j + 3] as f32 / 255. - opacity).abs() < 0.005);
        }
        Ok(())
    }

    #[test]
    fn sog_rrd_contains_canonical_archetype_and_shrinks_file() -> anyhow::Result<()> {
        let (before, after) = recording_sizes(3)?;
        assert!(4 * after <= before, "raw {before}, SOG {after}");
        Ok(())
    }

    #[test]
    fn degree_one_rrd_keeps_directional_color() -> anyhow::Result<()> {
        let (before, after) = recording_sizes(1)?;
        assert!(after < before);
        Ok(())
    }

    fn recording_sizes(degree: usize) -> anyhow::Result<(u64, u64)> {
        use crate::rerun_log::{log_splats_raw_gaussian, log_splats_sog, open_rrd as start};
        use rerun::external::arrow::datatypes::DataType;
        use std::fs;
        let mut data = synthetic(10_000);
        // A surface with spatially varying directional color.
        data.sh_coeffs = Some(
            data.means
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| {
                    let [x, y, z] = [p[0], p[1], p[2]];
                    let first_band = [
                        x / 20.,
                        y / 20.,
                        z / 20.,
                        x.sin(),
                        y.sin(),
                        z.sin(),
                        x.cos(),
                        y.cos(),
                        z.cos(),
                        x * y / 400.,
                        x * z / 400.,
                        y * z / 400.,
                    ];
                    let higher = (4..(degree + 1).pow(2)).flat_map(move |k| {
                        let frequency = k as f32;
                        [x, y, z].map(|v| (v * frequency).sin() / frequency)
                    });
                    first_band.into_iter().chain(higher)
                })
                .collect(),
        );
        let scene = Scene::new(&data)?;
        let dir = std::env::temp_dir().join(format!("k1-sog-{}", rand::random::<u64>()));
        fs::create_dir(&dir)?;
        let raw = dir.join("raw.rrd");
        let sog = dir.join("sog.rrd");
        {
            let rec = start(&raw)?;
            log_splats_raw_gaussian(&rec, &scene)?;
            rec.flush_blocking()?;
        }
        {
            let rec = start(&sog)?;
            log_splats_sog(&rec, &scene)?;
            rec.flush_blocking()?;
        }
        let stores =
            rerun::ChunkStore::from_rrd_reader(&Default::default(), &mut fs::File::open(&sog)?)?;
        let chunks = || {
            stores
                .values()
                .flat_map(|s| s.physical_chunks())
                .filter(|c| {
                    c.is_static() && c.entity_path().to_string() == crate::rerun_log::MAP_ENTITY
                })
        };
        for field in [
            "format",
            "meta",
            "means_l",
            "means_u",
            "quats",
            "scales",
            "sh0",
            "shN_centroids",
            "shN_labels",
        ] {
            let id = rerun::ComponentIdentifier::from_archetype_field("SogSplats3D".into(), field);
            let chunk = chunks()
                .find(|c| c.components().contains_component(id))
                .expect(field);
            let desc = chunk.components().get_descriptor(id).unwrap();
            assert_eq!(desc.archetype, Some("SogSplats3D".into()));
            assert!(desc.component_type.is_none());
            let values = chunk.components().get_array(id).unwrap().value(0);
            if matches!(field, "format" | "meta") {
                assert_eq!(values.data_type(), &DataType::Utf8);
                assert_eq!(values.len(), 1);
                let text = values
                    .as_any()
                    .downcast_ref::<rerun::external::arrow::array::StringArray>()
                    .unwrap()
                    .value(0);
                if field == "format" {
                    assert_eq!(text, "sog/2");
                } else {
                    let meta: serde_json::Value = serde_json::from_str(text)?;
                    assert_eq!(meta["shN"]["bands"], degree);
                    assert_eq!(meta["shN"]["codebook"].as_array().unwrap().len(), 256);
                }
            } else {
                assert_eq!(values.data_type(), &DataType::UInt8);
                assert!(!values.is_empty());
            }
        }
        for field in ["centers", "scales", "quaternions", "colors"] {
            let id =
                rerun::ComponentIdentifier::from_archetype_field("GaussianSplats3D".into(), field);
            let preview = chunks()
                .find_map(|c| c.components().get_array(id))
                .expect(field);
            assert!((1..=16384).contains(&preview.value(0).len()));
        }
        let (before, after) = (fs::metadata(&raw)?.len(), fs::metadata(&sog)?.len());
        fs::remove_file(raw)?;
        fs::remove_file(sog)?;
        fs::remove_dir(dir)?;
        println!("SH degree {degree}: raw {before}, SOG {after}");
        Ok((before, after))
    }
}
