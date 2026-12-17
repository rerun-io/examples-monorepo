//! Height-band evidence in a fixed Z-up world. Only floor returns cast clearing rays.
use crate::depth_io::Frame;
use crate::ground::Plane;
use nalgebra::Point3;
use nav_rs::{
    Grid, Pose2,
    cells::{CLEARED_LOGIT, GRID_UNKNOWN},
};

pub fn world_points<'a>(
    frame: &'a Frame,
    metres: &'a [f32],
    stride: usize,
) -> impl Iterator<Item = [f64; 3]> + 'a {
    let [fx, fy, cx, cy] = frame.intrinsics;
    let transform = frame.world_t_cam.to_homogeneous();
    frame
        .codes
        .chunks_exact(frame.width)
        .enumerate()
        .step_by(stride)
        .flat_map(move |(v, row)| {
            let y = (v as f64 - cy) / fy;
            row.iter()
                .enumerate()
                .step_by(stride)
                .filter_map(move |(u, &code)| {
                    let z = f64::from(*metres.get(code as usize)?);
                    if !(0.30..=4.50).contains(&z) {
                        return None;
                    }
                    let p = Point3::new((u as f64 - cx) * z / fx, y * z, z);
                    Some(transform.transform_point(&p).into())
                })
        })
}

const FREE: u8 = 1;
const HIT: u8 = 2;

pub struct Mapper {
    pub grid: Grid<i8>,
    obstacle_max_height: f64,
    pub obstacles: Vec<[f32; 3]>,
    marks: Vec<u8>,
    landings: Vec<usize>,
}

impl Mapper {
    pub fn new(obstacle_max_height: f64) -> Self {
        let grid = Grid::new(-7., -7., 0.05, 280, 280, GRID_UNKNOWN);
        Self {
            marks: vec![0; grid.data.len()],
            grid,
            obstacle_max_height,
            obstacles: Vec::new(),
            landings: Vec::new(),
        }
    }

    pub fn integrate(
        &mut self,
        robot: Pose2,
        plane: Plane,
        points: impl IntoIterator<Item = [f64; 3]>,
    ) {
        let Some(start) = self.grid.cell_of(robot.x_m, robot.y_m) else {
            return;
        };
        self.marks.fill(0);
        self.landings.clear();
        self.obstacles.clear();
        let mut hit_count = 0;
        for [x, y, z] in points {
            let h = plane.height([x, y, z]);
            if !(-0.12..=self.obstacle_max_height).contains(&h) {
                continue;
            }
            let Some((ix, iy)) = self.grid.cell_of(x, y) else {
                continue;
            };
            let i = iy * self.grid.width + ix;
            if h > 0.12 {
                self.marks[i] = HIT;
                if hit_count % 32 == 0 {
                    self.obstacles.push([x as f32, y as f32, z as f32])
                }
                hit_count += 1;
            } else if self.marks[i] == 0 {
                self.marks[i] = FREE;
                self.landings.push(i);
            }
        }
        for &i in &self.landings {
            if self.marks[i] == FREE {
                floor_ray(
                    &self.grid,
                    &mut self.marks,
                    start,
                    (i % self.grid.width, i / self.grid.width),
                );
            }
        }
        for (logit, &mark) in self.grid.data.iter_mut().zip(&self.marks) {
            if mark == 0 {
                continue;
            }
            let prior = if *logit == GRID_UNKNOWN { 0 } else { *logit };
            *logit = (prior + if mark == HIT { 20 } else { -6 }).clamp(-100, 100);
        }

        // Standing on a cell supplies weak evidence only where nothing has been seen.
        let r = (0.25 / self.grid.res).ceil() as usize;
        for y in start.1.saturating_sub(r)..=(start.1 + r).min(self.grid.height - 1) {
            for x in start.0.saturating_sub(r)..=(start.0 + r).min(self.grid.width - 1) {
                let (wx, wy) = self.grid.center(x, y);
                let value = &mut self.grid.data[y * self.grid.width + x];
                if *value == GRID_UNKNOWN && (wx - robot.x_m).hypot(wy - robot.y_m) <= 0.25 {
                    *value = CLEARED_LOGIT;
                }
            }
        }
    }
}

/// Integer DDA between cell centres. Compare the next half-cell crossings
/// by cross multiplication, advancing both axes at a corner.
fn floor_ray(
    grid: &Grid<i8>,
    marks: &mut [u8],
    (mut x, mut y): (usize, usize),
    (gx, gy): (usize, usize),
) {
    let (dx, dy) = (x.abs_diff(gx), y.abs_diff(gy));
    let (mut tx, mut ty) = (dy, dx);
    while (x, y) != (gx, gy) {
        let i = y * grid.width + x;
        if marks[i] == HIT || grid.data[i] > 20 {
            break;
        }
        marks[i] = FREE;
        let advance_y = ty <= tx;
        if tx <= ty {
            x = if x < gx { x + 1 } else { x - 1 };
            tx += 2 * dy;
        }
        if advance_y {
            y = if y < gy { y + 1 } else { y - 1 };
            ty += 2 * dx;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramp_is_floor_but_vertical_wall_is_occupied() {
        let slope = 8_f64.to_radians().tan();
        let robot = Pose2::default();
        let mut points: Vec<_> = (0..40)
            .flat_map(|i| {
                (0..30).map(move |j| {
                    let x = i as f64 * 0.1;
                    [x, j as f64 * 0.1, x * slope]
                })
            })
            .collect();
        for j in 0..30 {
            for k in 2..12 {
                points.push([2., j as f64 * 0.1, 2. * slope + k as f64 * 0.1]);
            }
        }
        let plane = crate::ground::GroundEstimator::default()
            .update(&points, 2.)
            .unwrap();
        assert!((plane.tilt_deg() - 8.).abs() < 0.01);
        let mut map = Mapper::new(1.50);
        map.integrate(robot, plane, points);
        assert_eq!(map.grid.at_xy(3., 1.), Some(-6));
        assert_eq!(map.grid.at_xy(2., 1.), Some(20));
    }
    #[test]
    fn unprojects_rdf_from_valid_returns() {
        let frame = Frame {
            robot: Pose2::default(),
            world_t_cam: nalgebra::Isometry3::translation(1., 2., -2.),
            intrinsics: [2., 4., 1., 1.],
            width: 3,
            codes: vec![0, 1, 2, 3, 4, 5],
        };
        let metres = [0., 0.2, 1.5, 2., 4.5, 5.];
        let points: Vec<_> = world_points(&frame, &metres, 2).collect();
        assert_eq!(points, [[1.75, 1.625, -0.5]]);
    }

    #[test]
    fn floor_rays_respect_walls_and_ignore_ceiling_and_dropoffs() {
        let robot = Pose2::default();
        let mut map = Mapper::new(1.50);
        let plane = Plane::horizontal(-0.6);
        let floor = [2.02, 0.02, -0.61];
        let wall = [1.02, 0.02, -0.35];
        let ceiling = [1.02, 1.02, 1.5];
        let pit = [-1., 0., -1.];
        map.integrate(
            robot,
            plane,
            [floor, floor, wall, wall, ceiling, pit, [1.02, 0.02, -0.60]],
        );
        assert_eq!(map.grid.at_xy(1.02, 0.02), Some(20));
        assert_eq!(map.grid.at_xy(0.52, 0.02), Some(-6));
        assert_eq!(map.grid.at_xy(1.52, 0.02), Some(GRID_UNKNOWN));
        assert_eq!(map.grid.at_xy(2.02, 0.02), Some(-6));
        assert_eq!(map.grid.at_xy(-0.12, 0.), Some(CLEARED_LOGIT));
        assert_eq!(map.grid.at_xy(1.02, 1.02), Some(GRID_UNKNOWN));
        assert_eq!(map.grid.at_xy(-1., 0.), Some(GRID_UNKNOWN));
        map.integrate(robot, plane, [wall]);
        map.integrate(robot, plane, [floor, [0.52, 0.02, 1.5]]);
        assert_eq!(map.grid.at_xy(1.02, 0.02), Some(40));
        assert_eq!(map.grid.at_xy(1.52, 0.02), Some(GRID_UNKNOWN));
        assert_eq!(map.grid.at_xy(0.52, 0.02), Some(-12));
    }
}
