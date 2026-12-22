"""Operations module for multiview optimization.

Re-exports triangulation from simplecv and provides loss functions and optimizer.
"""

# Re-export triangulation from simplecv (already a dependency)
from simplecv.ops.triangulate import (
    batch_triangulate,
    proj_3d_vectorized,
)

from posekit.ops.multiview_body.losses import (
    MHR70_ANATOMICAL_GROUPS,
    MHR70_GROUP_ORDER,
    GemanMcClureReprojectionLoss,
    LossWeights,
    MultiviewLossOutput,
    MultiviewOptimizationLoss,
    MultiviewReprojectionLoss,
    SequenceAccelerationLoss,
    SequenceTemporalLoss,
    TemporalSmoothnessLoss,
    Triangulated3DLoss,
    geman_mcclure,
    mhr70_anatomical_weights,
)
from posekit.ops.multiview_body.occlusion import (
    compute_observation_weights,
    crop_edge_falloff,
    mask_visibility_weights,
    mesh_self_occlusion_weights,
)
from posekit.ops.multiview_body.optimizer import (
    MultiviewBodyOptimizer,
    MultiviewOptimizerConfig,
    OptimizationResult,
)
from posekit.ops.multiview_body.sequence_optimizer import (
    BODY_LOWER_BODY_INDICES,
    MHR_ROOT_PIVOT_M,
    MultiviewSequenceOptimizer,
    SequenceInit,
    SequenceObservations,
    SequenceOptimizationResult,
    SequenceOptimizerConfig,
    body_pose_continuous_to_params,
    body_pose_params_to_continuous,
    evaluate_sequence_meshes,
    initialize_sequence_world,
    rot6d_to_rotmat,
    rotmat_to_rot6d,
)
from posekit.ops.multiview_body.validation import (
    ValidationResult,
    compute_reprojection_errors,
    validate_reprojection,
)

__all__ = [
    # Triangulation (from simplecv)
    "batch_triangulate",
    "proj_3d_vectorized",
    # Loss functions
    "MHR70_ANATOMICAL_GROUPS",
    "MHR70_GROUP_ORDER",
    "mhr70_anatomical_weights",
    "geman_mcclure",
    "GemanMcClureReprojectionLoss",
    "SequenceTemporalLoss",
    "SequenceAccelerationLoss",
    "LossWeights",
    "MultiviewLossOutput",
    "MultiviewOptimizationLoss",
    "MultiviewReprojectionLoss",
    "TemporalSmoothnessLoss",
    "Triangulated3DLoss",
    # Occlusion weights
    "crop_edge_falloff",
    "mask_visibility_weights",
    "mesh_self_occlusion_weights",
    "compute_observation_weights",
    # Per-frame optimizer (legacy)
    "MultiviewBodyOptimizer",
    "MultiviewOptimizerConfig",
    "OptimizationResult",
    # Whole-sequence FORM-HOI optimizer
    "BODY_LOWER_BODY_INDICES",
    "MHR_ROOT_PIVOT_M",
    "rotmat_to_rot6d",
    "rot6d_to_rotmat",
    "body_pose_params_to_continuous",
    "body_pose_continuous_to_params",
    "SequenceObservations",
    "SequenceOptimizerConfig",
    "SequenceInit",
    "SequenceOptimizationResult",
    "initialize_sequence_world",
    "MultiviewSequenceOptimizer",
    "evaluate_sequence_meshes",
    # Validation
    "ValidationResult",
    "compute_reprojection_errors",
    "validate_reprojection",
]

