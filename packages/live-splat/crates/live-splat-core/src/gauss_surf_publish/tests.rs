use super::*;
use rerun::{ChunkStore, ComponentIdentifier};
use std::fs::File;

fn read(path: &Path) -> Result<ChunkStore> {
    let stores = ChunkStore::from_rrd_reader(&Default::default(), &mut File::open(path)?)?;
    assert_eq!(stores.len(), 1);
    let (id, store) = stores.into_iter().next().unwrap();
    assert_eq!(id.application_id().to_string(), "dataforge");
    assert_eq!(id.recording_id().to_string(), "video-1");
    Ok(store)
}

#[test]
fn splat_layer_keeps_one_over_255_and_preview() -> Result<()> {
    let dir = tempfile::tempdir_in("/tmp")?;
    let data = SplatData {
        means: vec![0.; 9],
        rotations: Some([1., 0., 0., 0.].repeat(3)),
        log_scales: Some(vec![0.; 9]),
        sh_coeffs: Some(vec![0.; 144]),
        raw_opacities: Some(vec![-6., -254_f32.ln(), 0.]),
    };
    for raw in [false, true] {
        let path = dir.path().join("splat.rrd");
        assert_eq!(write_splat_layer(&path, "video-1", &data, raw)?, 2);
        let store = read(&path)?;
        assert!(store.physical_chunks().all(|c| c.is_static()));
        assert!(store.physical_chunks().any(|c| {
            c.entity_path().to_string() == "/world"
                && c.components()
                    .contains_component(rerun::ViewCoordinates::descriptor_xyz().component)
        }));
        let chunk = store
            .physical_chunks()
            .find(|c| c.entity_path().to_string() == "/world/pred/gauss_surf/splats")
            .unwrap();
        let components = chunk.components();
        assert_eq!(
            components
                .get_array(rerun::GaussianSplats3D::descriptor_centers().component)
                .unwrap()
                .value(0)
                .len(),
            2
        );
        for field in [
            "format",
            "meta",
            "means_l",
            "means_u",
            "scales",
            "quats",
            "sh0",
            "shN_centroids",
            "shN_labels",
        ] {
            assert_eq!(
                components.contains_component(ComponentIdentifier::from_archetype_field(
                    "SogSplats3D".into(),
                    field
                )),
                !raw
            );
        }
    }
    Ok(())
}
