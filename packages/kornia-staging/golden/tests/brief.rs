//! Mutual-matcher parity with Basalt's `matchDescriptors` on the descriptors stored in the
//! golden `.rrd` (`fixtures/basalt_brief/basalt_brief_dump.cpp`). Run with `kornia-staging-golden`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use kornia_staging_golden::BasaltBrief;
use kornia_staging_imgproc::features::{match_mutual, Descriptor256, MatchConfig};

#[test]
#[ignore = "needs the Basalt BRIEF golden .rrd on the NAS (kornia-staging-golden task)"]
fn matches_are_basalts_minus_ties_and_unverified_mutual_checks() {
    let golden = BasaltBrief::load_default();
    let descriptors: Vec<Vec<Descriptor256>> = golden
        .images
        .iter()
        .map(|g| {
            g.keypoints
                .iter()
                .filter_map(|k| k.described.map(|(_, d)| Descriptor256(d)))
                .collect()
        })
        .collect();
    let config = MatchConfig::default();
    let (mut total, mut basalt_only) = (0, 0);
    assert_eq!(golden.matches.len(), 5);
    for m in &golden.matches {
        let (a, b, basalt) = (m.image_a, m.image_b, &m.pairs);
        let (da, db) = (&descriptors[a], &descriptors[b]);
        let ours = match_mutual(da, db, config);
        // Ours is a subset of Basalt's; each pair only Basalt keeps is a tie for the best (B17), or a
        // pair whose reverse search found nothing and passed by reading index 0 (B6).
        assert!(
            ours.iter().all(|m| basalt.contains(m)),
            "images {a}-{b}: a match Basalt does not have"
        );
        for &(i, j) in basalt.iter().filter(|m| !ours.contains(m)) {
            let best = |q: &Descriptor256, set: &[Descriptor256]| {
                let mut d: Vec<u32> = set.iter().map(|x| q.hamming(x)).collect();
                d.sort_unstable();
                (d[0], d.get(1).copied())
            };
            let (forward, forward_second) = best(&da[i], db);
            let (reverse, reverse_second) = best(&db[j], da);
            let tie = forward_second == Some(forward) || reverse_second == Some(reverse);
            assert!(
                tie || i == 0,
                "images {a}-{b}: Basalt-only pair ({i}, {j}) is neither a tie nor B6"
            );
        }
        total += ours.len();
        basalt_only += basalt.len() - ours.len();
    }
    eprintln!("{total} matches over 5 image pairs, {basalt_only} more in Basalt");
    assert!(total > 250, "{total} matches");
}
