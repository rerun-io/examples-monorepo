//! Compare two rankings on exactly the same reachable nav-rs offers.
use nav_rs::{
    Grid, Pose2,
    costmap::{CostParams, Footprint, UnknownPolicy, costmap},
    explore::{Frontier, frontiers, next_goals},
    planner::{PlanOpts, path_length, plan},
};

pub struct Route {
    pub goal: Pose2,
    pub path: Vec<(f64, f64)>,
    pub length_m: f64,
}

pub struct Evaluation {
    pub cost: Grid<u8>,
    pub frontiers: Vec<Frontier>,
    pub attempts: usize,
    pub reachable: Vec<Route>,
}

impl Evaluation {
    pub fn nav_rs_choice(&self) -> Option<&Route> {
        self.reachable.first()
    }
    pub fn geodesic_choice(&self) -> Option<&Route> {
        self.reachable
            .iter()
            .min_by(|a, b| a.length_m.total_cmp(&b.length_m))
    }
    pub fn disagrees(&self) -> bool {
        self.nav_rs_choice()
            .zip(self.geodesic_choice())
            .is_some_and(|(a, b)| a.goal != b.goal)
    }
}

pub fn evaluate(grid: &Grid<i8>, robot: Pose2) -> Evaluation {
    let cost = costmap(
        grid,
        &CostParams {
            footprint: Footprint::Circle { radius_m: 0.28 },
            inflation_radius_m: 0.55,
            cost_scaling: 4.,
            unknown_policy: UnknownPolicy::Forbid,
            ..Default::default()
        },
    );
    let clearance = 0.30;
    let min_cells = 6;
    let frontiers = frontiers(grid, robot, clearance, min_cells);
    // Keep next_goals ordering including its alternate approach for an already reached goal.
    let candidates = next_goals(grid, robot, clearance, min_cells, 0.25, &[]);
    let attempts = candidates.len();
    let reachable = candidates
        .into_iter()
        .filter_map(|goal| {
            let path = plan(
                &cost,
                (robot.x_m, robot.y_m),
                (goal.x_m, goal.y_m),
                &PlanOpts::default(),
            )
            .ok()?;
            Some(Route {
                goal,
                length_m: path_length(&path),
                path,
            })
        })
        .collect();
    Evaluation {
        cost,
        frontiers,
        attempts,
        reachable,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use nav_rs::cells::GRID_UNKNOWN;

    #[test]
    fn nearer_frontier_requires_a_detour_around_partition() {
        let mut grid = Grid::new(0., 0., 0.1, 100, 100, -6);
        // Start on the left. The only crossing is above y=8.
        for y in 0..80 {
            grid.data[y * 100 + 50] = 100;
        }
        for y in 28..32 {
            for x in (8..12).chain(58..62) {
                grid.data[y * 100 + x] = GRID_UNKNOWN;
            }
        }
        let robot = Pose2 {
            x_m: 4.,
            y_m: 3.,
            theta_rad: 0.,
        };
        let result = evaluate(&grid, robot);
        assert_eq!(result.frontiers.len(), 2);
        assert_eq!(result.reachable.len(), 2);
        let nearest = result.nav_rs_choice().unwrap();
        let shortest = result.geodesic_choice().unwrap();
        assert!(nearest.goal.x_m > 5.);
        assert!(nearest.path.iter().any(|p| p.1 >= 8.));
        assert!(shortest.goal.x_m < 2.);
        assert!(shortest.length_m < 4.);
        assert!(result.disagrees());
    }
}
