//! Pose-graph optimization for large-drift loops (`kornia_staging_slam::pgo`).
//! Loop edges come first (`KeepFirst`), so an island keyframe sharing a map edge with `current` keeps the loop measurement.
//! Window keyframes and the newest keyframe are fixed so raw VIO poses stay bit-identical while the old map moves onto current drift.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use kornia_staging_slam::pgo::{
    EdgeSigmas, PgoConfig, PgoError, PgoReport, PoseGraphEdge as SolverEdge, optimize_pose_graph,
};

use super::MapBackend;
use super::covisibility::CovisibilityGraph;
use super::loop_closing::LoopDetection;
use super::map::KeyframeMap;
use crate::config::LoopClosingConfig;
use crate::lie::Se3;
use crate::types::FrameId;

#[derive(Debug, Clone, PartialEq)]
pub struct PoseGraph {
    pub ids: Vec<FrameId>,
    pub copy: Vec<Se3<f64>>,
    pub fixed: Vec<bool>,
    pub edges: Vec<SolverEdge>,
}

impl PoseGraph {
    pub fn build(
        map: &KeyframeMap,
        graph: &CovisibilityGraph,
        high_covisibility: u32,
        active: &BTreeSet<FrameId>,
        loop_closure: (FrameId, &[FrameId], &Se3<f64>),
        config: &LoopClosingConfig,
    ) -> Self {
        let (current, island, corrected) = loop_closure;
        let ids: Vec<FrameId> = map.keyframes().keys().copied().collect();
        let copy: Vec<Se3<f64>> = map.keyframes().values().map(|kf| kf.pose).collect();
        let index: BTreeMap<FrameId, usize> =
            ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let newest: Option<FrameId> = ids.last().copied();
        let fixed: Vec<bool> = ids
            .iter()
            .map(|id| active.contains(id) || Some(*id) == newest)
            .collect();
        let [translation_m, rotation_rad] = config.pgo_edge_sigmas;
        let sigmas = EdgeSigmas {
            translation_m,
            rotation_rad,
        };
        let edge = |a: usize, b: usize, b_pose: &Se3<f64>| {
            SolverEdge::new(a, b, copy[a].inverse() * *b_pose, &sigmas)
        };
        let map_edges = graph
            .pose_graph_edges(high_covisibility)
            .into_iter()
            .filter_map(|e| Some((*index.get(&e.from)?, *index.get(&e.to)?)))
            .map(|(a, b)| edge(a, b, &copy[b]));
        let loop_edges: Vec<SolverEdge> = index
            .get(&current)
            .into_iter()
            .flat_map(|&c| {
                island
                    .iter()
                    .filter_map(|id| index.get(id))
                    .filter(move |&&i| i != c)
                    .map(move |&i| edge(i, c, corrected))
            })
            .collect();
        // Collected before `copy` moves into Self: the edge closure borrows it.
        let edges: Vec<SolverEdge> = loop_edges.into_iter().chain(map_edges).collect();
        Self {
            ids,
            copy,
            fixed,
            edges,
        }
    }

    pub fn solve(&self) -> Result<(Vec<Se3<f64>>, PgoReport), PgoError> {
        let mut poses: Vec<Se3<f64>> = self.copy.clone();
        let report =
            optimize_pose_graph(&mut poses, &self.fixed, &self.edges, &PgoConfig::default())?;
        Ok((poses, report))
    }
}

// Existing map edges are measured from `copy` (zero initial residual), so solved residuals measure only
// the strain of this loop; nominal sigmas keep the check independent of `pgo_edge_sigmas` overrides.
const MAX_PGO_EDGE_TRANS_M: f64 = 1.5;
const MAX_PGO_EDGE_ROT_DEG: f64 = 5.0;
const MAX_PGO_STRAIN: f64 = 2500.0;
const STRAIN_SIGMA_TRANS_M: f64 = 0.05;
const STRAIN_SIGMA_ROT_RAD: f64 = 0.01;

pub(crate) fn pgo_solution_strain(graph: &PoseGraph, poses: &[Se3<f64>]) -> (f64, f64, f64) {
    let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(graph.edges.len());
    let (mut max_dt, mut max_dr_deg, mut strain) = (0.0_f64, 0.0_f64, 0.0_f64);
    for e in &graph.edges {
        if !seen.insert((e.from.min(e.to), e.from.max(e.to))) {
            continue;
        }
        let err = e.from_t_to.inverse() * (poses[e.from].inverse() * poses[e.to]);
        let dt = err.translation.norm();
        let dr_rad = err.rotation.log().norm();
        max_dt = max_dt.max(dt);
        max_dr_deg = max_dr_deg.max(dr_rad.to_degrees());
        let wt = dt / STRAIN_SIGMA_TRANS_M;
        let wr = dr_rad / STRAIN_SIGMA_ROT_RAD;
        strain += wt * wt + wr * wr;
    }
    (max_dt, max_dr_deg, strain)
}

fn strain_is_consistent((max_dt, max_dr_deg, strain): (f64, f64, f64)) -> bool {
    max_dt <= MAX_PGO_EDGE_TRANS_M && max_dr_deg <= MAX_PGO_EDGE_ROT_DEG && strain <= MAX_PGO_STRAIN
}

#[cfg(test)]
pub(crate) fn pgo_solution_is_consistent(graph: &PoseGraph, poses: &[Se3<f64>]) -> bool {
    strain_is_consistent(pgo_solution_strain(graph, poses))
}

pub fn apply(
    map: &mut KeyframeMap,
    graph: &PoseGraph,
    optimized: &[Se3<f64>],
    raw: &mut BTreeMap<FrameId, Se3<f64>>,
) -> Vec<FrameId> {
    let mut moved: Vec<FrameId> = Vec::new();
    for ((&id, copy), pgo) in graph.ids.iter().zip(&graph.copy).zip(optimized) {
        if pgo != copy {
            raw.entry(id).or_insert(*copy);
            map.upsert_keyframe(id, *pgo, None);
            moved.push(id);
        }
    }
    moved
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PgoRun {
    pub current: FrameId,
    pub candidate: FrameId,
    pub moved: usize,
    pub dropped_edges: usize,
    pub iterations: usize,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PgoState {
    pub runs: Vec<PgoRun>,
    pub failures: u64,
    pub raw: BTreeMap<FrameId, Se3<f64>>,
}

impl PgoState {
    pub fn epoch(&self) -> u64 {
        self.runs.len() as u64
    }
}

impl MapBackend {
    pub(super) fn optimize_loop(&mut self, detection: &LoopDetection) -> bool {
        let Some(loops) = self.loops.as_ref().filter(|loops| loops.config().pgo) else {
            return false;
        };
        let graph = PoseGraph::build(
            &self.map,
            &self.graph,
            self.high_covisibility_weight(),
            &self.active,
            (
                detection.current,
                &detection.island,
                &detection.corrected_pose,
            ),
            loops.config(),
        );
        let solved = graph.solve();
        let Some(loops) = self.loops.as_mut() else {
            return false;
        };
        let (poses, report) = match solved {
            Ok(solved) => solved,
            Err(error) => {
                log::warn!(
                    "pose-graph optimization of loop {} -> {} refused: {error}",
                    detection.current,
                    detection.candidate
                );
                loops.pgo.failures += 1;
                return false;
            }
        };
        let metrics @ (max_dt, max_dr_deg, strain) = pgo_solution_strain(&graph, &poses);
        if !strain_is_consistent(metrics) {
            log::warn!(
                "pose-graph optimization of loop {} -> {} rejected: max edge residual {:.3} m / {:.2} deg, strain {:.1}",
                detection.current,
                detection.candidate,
                max_dt,
                max_dr_deg,
                strain,
            );
            loops.pgo.failures += 1;
            return false;
        }
        let moved = apply(&mut self.map, &graph, &poses, &mut loops.pgo.raw);
        loops.pgo.runs.push(PgoRun {
            current: detection.current,
            candidate: detection.candidate,
            moved: moved.len(),
            dropped_edges: report.dropped_edges,
            iterations: report.iterations,
        });
        true
    }
}

#[cfg(test)]
mod tests;
