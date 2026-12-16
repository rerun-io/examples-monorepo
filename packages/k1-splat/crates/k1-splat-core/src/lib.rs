//! Core modules for Booster K1 real-time stereo Gaussian splatting SLAM on Brush (wgpu).

pub(crate) mod adam;
pub mod bench;
pub mod camera;
pub mod dataset;
pub mod fast_schedule;
pub mod fast_train;
pub mod fisheye_eval;
pub mod incremental;
pub mod live;
mod map;
pub mod metrics;
pub mod photometric;
pub mod pose_opt;
pub mod ppisp;
pub mod render_budget;
pub mod rerun_log;
pub mod seeding;
pub mod sog;
mod splat_adam;
pub mod thermal;
