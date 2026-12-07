"""The raw ARKitScenes conversion's TSDF fuser: a sparse colour TSDF with marching cubes (``packages/tsdf-rs``).

Same conventions as the Open3D ``ScalableTSDFVolume`` it replaced (simplecv ``Open3DFuser``): millimetre depth,
pixel intrinsics on the depth raster, ``cam_T_world`` poses, a truncation of three voxels and averaged RGB. The Rust
volume releases the GIL while it integrates, so the pipelined loop's fusion worker no longer stalls the other threads.
"""

from dataclasses import dataclass, field

import numpy as np
from jaxtyping import Float, Float32, UInt8, UInt16
from numpy import ndarray
from simplecv.rerun_live_mesh import MeshArrays
from tsdf_rs import TsdfVolume

TRUNCATION_VOXELS: float = 3.0
"""Signed-distance truncation in voxels (Open3D's ``3 * voxel`` convention, as the legacy fuser used)."""


@dataclass
class TsdfRsFuser:
    """Fuses millimetre depth frames into one colour TSDF; one thread at a time (the volume is not shared)."""

    voxel_size_m: float
    """Voxel edge, metres."""
    max_depth_m: float
    """Farthest depth integrated, metres; zero depth (no prediction) is never integrated."""
    volume: TsdfVolume = field(init=False)
    """The Rust volume."""

    def __post_init__(self) -> None:
        self.volume = TsdfVolume(voxel_size=self.voxel_size_m, sdf_trunc=TRUNCATION_VOXELS * self.voxel_size_m, fuse_color=True)

    def fuse_frames(
        self,
        depth_hw: UInt16[ndarray, "h w"],
        K_33: Float[ndarray, "3 3"],
        cam_T_world_44: Float[ndarray, "4 4"],
        rgb_hw3: UInt8[ndarray, "h w 3"],
    ) -> None:
        """Integrate one frame.

        Args:
            depth_hw: Camera-Z depth in millimetres; 0 marks no depth.
            K_33: Pinhole intrinsics in pixels on the depth raster.
            cam_T_world_44: Rigid world-to-camera transform, metres.
            rgb_hw3: 8-bit RGB on the depth raster.
        """
        depth_m: Float32[ndarray, "h w"] = depth_hw.astype(np.float32) / np.float32(1000.0)
        self.volume.integrate(
            depth_m,
            np.ascontiguousarray(K_33, dtype=np.float32),
            np.ascontiguousarray(cam_T_world_44, dtype=np.float32),
            np.ascontiguousarray(rgb_hw3, dtype=np.uint8),
            max_depth=self.max_depth_m,
        )

    def get_mesh(self) -> MeshArrays:
        """The marching-cubes mesh of every observed zero crossing: vertices (metres), triangles, RGB, unit normals."""
        return self.volume.extract_mesh()
