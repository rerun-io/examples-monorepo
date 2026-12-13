//! Patched upstream `OrbDetector::describe_u8_into` at 500 keypoints of a 1280x960 u8 image,
//! and mutual matching of two such sets (one loop-closing keyframe pair of one camera).

use criterion::{criterion_group, criterion_main, Criterion};
use kornia_image::{Image, ImageSize};
use kornia_imgproc::features::{OrbDetector, OrbFeatures, OrbScratch};
use kornia_staging_imgproc::features::{match_mutual, Descriptor256, MatchConfig};

fn image(width: usize, height: usize) -> Image<u8, 1> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let pixels: Vec<u8> = (0..width * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 56) as u8
        })
        .collect();
    Image::new(ImageSize { width, height }, pixels).expect("image size matches pixels")
}

fn keypoints(count: usize) -> Vec<[f32; 2]> {
    (0..count)
        .map(|i| {
            [
                30.0 + (i * 37 % 1200) as f32 + 0.3,
                30.0 + (i * 53 % 880) as f32 + 0.6,
            ]
        })
        .collect()
}

fn descriptors(img: &Image<u8, 1>, keypoints: &[[f32; 2]]) -> Vec<Descriptor256> {
    let (mut scratch, mut out, mut mask) =
        (OrbScratch::default(), OrbFeatures::default(), Vec::new());
    OrbDetector::default()
        .describe_u8_into(img, keypoints, &mut scratch, &mut out, &mut mask)
        .expect("describe_u8_into");
    out.descriptors
        .iter()
        .map(|b| {
            Descriptor256(std::array::from_fn(|i| {
                u64::from_le_bytes(b[i * 8..(i + 1) * 8].try_into().expect("8 bytes"))
            }))
        })
        .collect()
}

fn brief(c: &mut Criterion) {
    let img = image(1280, 960);
    let points = keypoints(500);
    let orb = OrbDetector::default();
    let (mut scratch, mut out, mut mask) =
        (OrbScratch::default(), OrbFeatures::default(), Vec::new());
    c.bench_function("orb_describe_u8_500", |b| {
        b.iter(|| {
            orb.describe_u8_into(&img, &points, &mut scratch, &mut out, &mut mask)
                .expect("describe_u8_into")
        })
    });
    let a = descriptors(&img, &points);
    let other: Vec<[f32; 2]> = points.iter().map(|&[x, y]| [x + 1.0, y]).collect();
    let b_set = descriptors(&img, &other);
    c.bench_function("match_mutual_500x500", |b| {
        b.iter(|| match_mutual(&a, &b_set, MatchConfig::default()))
    });
}

criterion_group!(benches, brief);
criterion_main!(benches);
