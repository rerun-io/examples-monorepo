//! Depth-agnostic, camera-agnostic real-time Gaussian splatting on Brush (wgpu).

pub(crate) mod adam;
pub mod bench;
pub mod camera;
pub mod exoego;
pub mod fast_schedule;
pub mod fast_train;
pub mod frame;
pub mod gauss_surf_publish;
pub mod incremental;
mod incremental_ops;
mod incremental_types;
pub mod live;
mod live_stream;
pub mod map;
pub mod metrics;
pub mod pose_opt;
pub mod ppisp;
mod refine;
pub mod render_budget;
pub mod render_layer;
pub mod rerun_log;
pub mod seeding;
pub mod sog;
mod splat_adam;
pub mod surface;
mod surface_kernel;
