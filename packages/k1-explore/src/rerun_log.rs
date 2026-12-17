//! A temporal layer in the source recording. No recording properties or blueprint.
use crate::{
    Summary,
    depth_io::{Frame, Stamp},
    ground::Plane,
    mapper::Mapper,
    planner_eval::Evaluation,
};
use anyhow::Result;
use nav_rs::{
    Grid, Pose2,
    costmap::{FREE, INSCRIBED, LETHAL, NO_INFORMATION},
};
use re_log_types::{StoreId, TimeCell};
use rerun as rr;
use std::path::Path;

const ROOT: &str = "/world/runs/k1_explore";
const MAP: &str = "/world/runs/k1_explore/map_2d";
const LIME: [u8; 3] = [34, 197, 94];
const CYAN: [u8; 3] = [56, 189, 248];
const CORAL: [u8; 3] = [239, 68, 68];
const VIOLET: [u8; 3] = [168, 85, 247];

fn log_plane(rec: &rr::RecordingStream, plane: Plane, robot: Pose2) -> Result<()> {
    let at = |dx: f64, dy: f64| {
        let (x, y) = (robot.x_m + dx, robot.y_m + dy);
        [x as f32, y as f32, plane.z(x, y) as f32]
    };
    let lines = (-2..=2).flat_map(|i| {
        let t = i as f64 * 0.5;
        [[at(-1., t), at(1., t)], [at(t, -1.), at(t, 1.)]]
    });
    rec.log(
        format!("{ROOT}/ground_plane"),
        &rr::LineStrips3D::new(lines)
            .with_colors([[137, 166, 188]])
            .with_radii([0.006]),
    )?;
    Ok(())
}

fn palette(cost: u8) -> [u8; 3] {
    match cost {
        NO_INFORMATION => [17, 22, 29],
        FREE => [30, 75, 69],
        LETHAL => CORAL,
        c => {
            let t = f32::from(c) / f32::from(INSCRIBED);
            [
                (100. + 117. * t) as u8,
                (70. + 49. * t) as u8,
                (42. - 36. * t) as u8,
            ]
        }
    }
}

fn pixel<T: Copy>(g: &Grid<T>, x: f64, y: f64) -> [f32; 2] {
    [
        ((x - g.origin_x) / g.res) as f32,
        (g.height as f64 - (y - g.origin_y) / g.res) as f32,
    ]
}

fn log_map(rec: &rr::RecordingStream, g: &Grid<u8>, z: f32) -> Result<()> {
    let mut rgb = Vec::with_capacity(g.data.len() * 3);
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut colors = Vec::new();
    let d = g.res as f32;
    for y in (0..g.height).rev() {
        for x in 0..g.width {
            let cost = g.at(x, y);
            let color = palette(cost);
            rgb.extend(color);
            if cost == NO_INFORMATION {
                continue;
            }
            let x = (g.origin_x + x as f64 * g.res) as f32;
            let y = (g.origin_y + y as f64 * g.res) as f32;
            let i = vertices.len() as u32;
            vertices.extend([[x, y, z], [x + d, y, z], [x + d, y + d, z], [x, y + d, z]]);
            triangles.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]]);
            colors.extend([color; 4]);
        }
    }
    rec.log(
        format!("{MAP}/costmap"),
        &rr::Image::from_rgb24(rgb, [g.width as u32, g.height as u32]),
    )?;
    rec.log(
        format!("{ROOT}/occupancy_mesh"),
        &rr::Mesh3D::new(vertices)
            .with_triangle_indices(triangles)
            .with_vertex_colors(colors),
    )?;
    Ok(())
}

fn log_pose(
    rec: &rr::RecordingStream,
    g: &Grid<u8>,
    name: &str,
    pose: Pose2,
    color: [u8; 3],
) -> Result<()> {
    let at = pixel(g, pose.x_m, pose.y_m);
    let (s, c) = pose.theta_rad.sin_cos();
    let entity = format!("{MAP}/{name}");
    rec.log(
        entity.as_str(),
        &rr::Points2D::new([at])
            .with_colors([color])
            .with_radii([2.6]),
    )?;
    rec.log(
        entity.as_str(),
        &rr::Arrows2D::from_vectors([[10. * c as f32, -10. * s as f32]])
            .with_origins([at])
            .with_colors([color])
            .with_radii([0.65]),
    )?;
    Ok(())
}

fn log_routes(rec: &rr::RecordingStream, eval: &Evaluation, z: f32) -> Result<()> {
    let g = &eval.cost;
    let project = |&(x, y): &(f64, f64)| pixel(g, x, y);
    if let Some(route) = eval.geodesic_choice() {
        let goal = route.goal;
        log_pose(rec, g, "goal", goal, LIME)?;
        let (s, c) = goal.theta_rad.sin_cos();
        rec.log(
            format!("{ROOT}/goal"),
            &rr::Arrows3D::from_vectors([[0.45 * c as f32, 0.45 * s as f32, 0.]])
                .with_origins([[goal.x_m as f32, goal.y_m as f32, z + 0.18]])
                .with_colors([LIME])
                .with_radii([0.025]),
        )?;
        rec.log(
            format!("{ROOT}/planned_path"),
            &rr::LineStrips3D::new([route
                .path
                .iter()
                .map(|&(x, y)| [x as f32, y as f32, z + 0.08])])
            .with_colors([LIME])
            .with_radii([0.025]),
        )?;
        rec.log(
            format!("{MAP}/planned_path"),
            &rr::LineStrips2D::new([route.path.iter().map(project)])
                .with_colors([LIME])
                .with_radii([0.9]),
        )?;
    } else {
        for parent in [ROOT, MAP] {
            for name in ["goal", "planned_path"] {
                rec.log(format!("{parent}/{name}"), &rr::Clear::flat())?;
            }
        }
    }
    let alt = format!("{MAP}/alt_path");
    if let Some(route) = eval.nav_rs_choice().filter(|_| eval.disagrees()) {
        rec.log(
            alt,
            &rr::LineStrips2D::new([route.path.iter().map(project)])
                .with_colors([VIOLET])
                .with_radii([0.85]),
        )?;
    } else {
        rec.log(alt, &rr::Clear::flat())?;
    }
    Ok(())
}

pub struct Layer {
    rec: rr::RecordingStream,
    trail: Vec<Vec<[f32; 2]>>,
}

impl Layer {
    pub fn set_time(&self, stamp: Stamp) {
        self.rec
            .set_time("video_time", TimeCell::from_duration_nanos(stamp.time_ns));
        self.rec.set_time_sequence("frame_index", stamp.frame_index);
    }

    /// Keep the accumulated map but never carry a stale goal through a pose outage.
    pub fn reject(&self, stamp: Stamp, count: usize, clear: bool) -> Result<()> {
        self.set_time(stamp);
        self.rec.log(
            format!("{ROOT}/metrics/rejected_frames"),
            &rr::Scalars::new([count as f64]),
        )?;
        if clear {
            for parent in [ROOT, MAP] {
                for name in ["frontiers", "goal", "planned_path"] {
                    self.rec
                        .log(format!("{parent}/{name}"), &rr::Clear::flat())?;
                }
            }
            for path in [
                "map_2d/robot",
                "ground_plane",
                "map_2d/alt_path",
                "obstacle_points",
                "metrics/best_goal_dist_m",
                "metrics/planned_path_m",
                "metrics/nav_rs_path_m",
                "metrics/frontier_count",
            ] {
                self.rec.log(format!("{ROOT}/{path}"), &rr::Clear::flat())?;
            }
        }
        Ok(())
    }

    pub fn track(&mut self, g: &Grid<i8>, robot: Pose2, discontinuity: bool) {
        if discontinuity || self.trail.is_empty() {
            self.trail.push(Vec::new());
        }
        if let Some(strip) = self.trail.last_mut() {
            strip.push(pixel(g, robot.x_m, robot.y_m));
        }
    }
    pub fn save(id: &StoreId, path: &Path) -> Result<Self> {
        let rec = rr::RecordingStreamBuilder::new(id.application_id().clone())
            .recording_id(id.recording_id().clone())
            .send_properties(false)
            .save(path)?;
        Ok(Self {
            rec,
            trail: Vec::new(),
        })
    }

    pub fn log(
        &mut self,
        frame: &Frame,
        plane: Plane,
        map: &Mapper,
        eval: &Evaluation,
        summary: &Summary,
        step_ms: f64,
    ) -> Result<()> {
        let rec = &self.rec;
        let z = summary.final_ground_plane_z as f32;
        log_plane(rec, plane, frame.robot)?;
        let g = &eval.cost;
        log_map(rec, g, z)?;
        log_pose(rec, g, "robot", frame.robot, [225, 245, 255])?;
        rec.log(
            format!("{MAP}/trail"),
            &rr::LineStrips2D::new(self.trail.iter().map(|strip| strip.iter().copied()))
                .with_colors([[245, 158, 11]])
                .with_radii([0.55]),
        )?;
        rec.log(
            format!("{MAP}/frontiers"),
            &rr::Points2D::new(eval.frontiers.iter().map(|f| pixel(g, f.x, f.y)))
                .with_radii([1.8])
                .with_colors([CYAN]),
        )?;
        rec.log(
            format!("{ROOT}/frontiers"),
            &rr::Points3D::new(
                eval.frontiers
                    .iter()
                    .map(|f| [f.x as f32, f.y as f32, z + 0.15]),
            )
            .with_labels(
                eval.frontiers
                    .iter()
                    .enumerate()
                    .map(|(i, f)| format!("#{}: {}c / {:.1}m", i + 1, f.cells, f.distance_m)),
            )
            .with_show_labels(true)
            .with_radii([0.08])
            .with_colors([CYAN]),
        )?;
        rec.log(
            format!("{ROOT}/obstacle_points"),
            &rr::Points3D::new(map.obstacles.iter().copied())
                .with_colors([CORAL])
                .with_radii([0.02]),
        )?;
        log_routes(rec, eval, z)?;
        let chosen = eval.geodesic_choice();
        for (name, value) in [
            ("ground_plane_z", Some(summary.final_ground_plane_z)),
            ("ground_plane_tilt_deg", Some(plane.tilt_deg())),
            ("ground_plane_inliers", Some(plane.inliers as f64)),
            ("known_free_m2", Some(summary.known_free_m2)),
            ("occupied_m2", Some(summary.occupied_m2)),
            ("frontier_count", Some(eval.frontiers.len() as f64)),
            (
                "best_goal_dist_m",
                chosen.map(|r| (r.goal.x_m - frame.robot.x_m).hypot(r.goal.y_m - frame.robot.y_m)),
            ),
            ("planned_path_m", chosen.map(|r| r.length_m)),
            ("nav_rs_path_m", eval.nav_rs_choice().map(|r| r.length_m)),
            ("step_ms", Some(step_ms)),
            ("rejected_frames", Some(summary.rejected_frames as f64)),
        ] {
            let entity = format!("{ROOT}/metrics/{name}");
            if let Some(v) = value {
                rec.log(entity, &rr::Scalars::new([v]))?;
            } else {
                rec.log(entity, &rr::Clear::flat())?;
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        self.rec.flush_blocking()?;
        Ok(())
    }
}
