//! Extension kernels for nonlinear least-squares solvers.
mod levenberg_marquardt;
pub use levenberg_marquardt::{
    levenberg_marquardt, marquardt_scaling, nielsen_damping, predicted_reduction, DampingRule,
    LmConfig, LmProblem, LmReport, LmTermination, NielsenPolicy, ScalingFloor,
};

mod damped_solve;
pub use damped_solve::{solve_scaled_damped, DampedSolveError};

mod marginalization;
pub use marginalization::{
    marginalize, marginalize_with_pool, MarginalizationError, ReducedSystem,
};
