import cv2
import numpy as np
from jaxtyping import Bool, Float

NEAREST_RATIO: float = 0.5
"""How close a painted surface may come: this many times the nearest rendered depth."""


class Connect_Tool:
    """
    Aligns depth maps from different sources using scale and shift transformations.

    This tool is used to align inpainted depth maps with rendered depth maps from the
    Gaussian scene to ensure depth consistency across different estimation methods.
    Uses linear regression to find optimal scale and shift parameters.
    """

    def __init__(self) -> None:
        """Initialize the connection tool."""
        pass

    def _align_scale_shift_numpy(self, pred: np.ndarray, target: np.ndarray):
        """
        Compute scale and shift parameters to align predicted depth to target depth.

        Uses linear regression (polyfit) to find the best linear transformation:
        aligned_pred = pred * scale + shift

        Args:
            pred: Predicted depth values (e.g., from depth estimation model)
            target: Target depth values (e.g., from rendered Gaussian scene)

        Returns:
            tuple: (scale, shift) parameters for alignment

        Algorithm:
            1. Filter valid depth correspondences (target > 0, pred < 199)
            2. Use linear regression if sufficient samples (>10 points)
            3. Fall back to median ratio if regression fails (negative scale)
            4. Return identity transform if insufficient data
        """
        # Filter valid depth correspondences for alignment
        mask = (target > 0) & (pred < 199)  # 199: max valid depth threshold
        target_mask = target[mask]
        pred_mask = pred[mask]

        if np.sum(mask) > 10:  # Minimum sample size for reliable estimation
            # Linear regression: target = pred * scale + shift
            scale, shift = np.polyfit(pred_mask, target_mask, deg=1)
            if scale < 0:  # Fallback if regression produces invalid scale
                # Use median ratio scaling with zero shift
                scale = np.median(target[mask]) / (np.median(pred[mask]) + 1e-8)
                shift = 0
        else:
            # Identity transform if insufficient data
            scale = 1
            shift = 0
        return scale, shift

    def __call__(self, render_dpt, inpaint_dpt, inpaint_msk):
        """
        Align inpainted depth map to rendered depth map using scale and shift.

        Args:
            render_dpt: Depth map rendered from Gaussian scene
            inpaint_dpt: Depth map from inpainting/estimation process
            inpaint_msk: Binary mask indicating inpainted regions (True = inpainted)

        Returns:
            np.ndarray: Aligned inpainted depth map

        Process:
            1. Extract non-inpainted areas for alignment reference
            2. Compute scale/shift from overlapping valid regions
            3. Apply transformation to entire inpainted depth map
        """
        if np.sum(inpaint_msk > 0.5) < 1.0:  # No inpainted areas to align
            return render_dpt

        # Extract overlapping regions for alignment calculation
        render_dpt_valid = render_dpt[~inpaint_msk]  # Non-inpainted rendered depth
        inpaint_dpt_valid = inpaint_dpt[~inpaint_msk]  # Non-inpainted estimated depth

        # Compute alignment parameters and apply transformation
        scale, shift = self._align_scale_shift_numpy(inpaint_dpt_valid, render_dpt_valid)
        inpaint_dpt = inpaint_dpt * scale + shift
        return inpaint_dpt


class Smooth_Connect_Tool:
    """
    Advanced depth alignment tool that provides smooth transitions between rendered
    and inpainted depth regions using iterative diffusion-based refinement.

    This tool extends basic depth alignment with spatial smoothing to avoid sharp
    discontinuities at the boundaries between rendered and inpainted areas.
    Implements the method from https://arxiv.org/pdf/2311.13384
    """

    def __init__(self) -> None:
        """Initialize the smooth connection tool with a basic alignment component."""
        self.coarse_align = Connect_Tool()

    def _coarse_alignment(self, render_dpt, ipaint_dpt, ipaint_msk):
        """
        Perform initial coarse alignment using basic scale and shift transformation.

        Args:
            render_dpt: Depth map rendered from Gaussian scene
            ipaint_dpt: Depth map from inpainting process
            ipaint_msk: Binary mask indicating inpainted regions

        Returns:
            np.ndarray: Coarsely aligned inpainted depth map
        """
        # determine the scale and shift of inpaint_dpt to coarsely align it to render_dpt
        inpaint_dpt = self.coarse_align(render_dpt, ipaint_dpt, ipaint_msk)
        return inpaint_dpt

    def _refine_movements(self, render_dpt, ipaint_dpt, ipaint_msk):
        """
        Refine depth alignment using iterative diffusion to create smooth transitions.

        This method implements spatial smoothing by:
        1. Computing depth adjustments in non-inpainted regions
        2. Iteratively diffusing these adjustments across the entire image
        3. Creating smooth transitions at inpaint boundaries

        Reference: https://arxiv.org/pdf/2311.13384

        Args:
            render_dpt: Depth map rendered from Gaussian scene
            ipaint_dpt: Depth map from inpainting process
            ipaint_msk: Binary mask indicating inpainted regions

        Returns:
            np.ndarray: Smoothly refined depth map with seamless transitions

        Algorithm:
            - Computes depth corrections in known (non-inpainted) areas
            - Uses iterative Gaussian blurring (100 iterations, 15x15 kernel)
            - Propagates corrections into inpainted regions smoothly
            - Maintains known depth values while smoothing boundaries
        """
        # Follow https://arxiv.org/pdf/2311.13384

        # Convert mask to binary and get image dimensions
        ipaint_msk = ipaint_msk > 0.5
        H, W = ipaint_msk.shape[0:2]

        # Compute depth adjustments in non-inpainted (known) areas
        known = ~ipaint_msk & (render_dpt > 0)  # a pinhole too small for the mask renders no depth
        keep_render_dpt = render_dpt[known]  # Known rendered depths
        keep_ipaint_dpt = ipaint_dpt[known]  # Known inpainted depths
        keep_adjust_dpt = keep_render_dpt - keep_ipaint_dpt  # Required corrections

        # Iterative diffusion refinement to smooth transitions
        complete_adjust = np.zeros_like(ipaint_dpt)
        for _i in range(100):  # 100 iterations for stable convergence
            # Reset known corrections (boundary conditions)
            complete_adjust[known] = keep_adjust_dpt
            # Diffuse corrections spatially using Gaussian blur
            complete_adjust = cv2.blur(complete_adjust, (15, 15))  # 15x15 kernel

        # Apply smoothed corrections to inpainted depth
        ipaint_dpt = ipaint_dpt + complete_adjust
        return ipaint_dpt

    def _affine_dpt_to_GS(
        self,
        render_dpt: Float[np.ndarray, "H W"],
        inpaint_dpt: Float[np.ndarray, "H W"],
        inpaint_msk: Bool[np.ndarray, "H W"],
    ) -> Float[np.ndarray, "H W"]:
        """
        Full two-stage depth alignment: coarse alignment + smooth refinement.

        Args:
            render_dpt: Depth map rendered from Gaussian scene
            inpaint_dpt: Depth map from inpainting process
            inpaint_msk: Binary mask indicating inpainted regions

        Returns:
            np.ndarray: Fully aligned and smoothed depth map
        """
        if np.sum(inpaint_msk > 0.5) < 1.0:  # No inpainted areas
            return render_dpt
        # Two-stage alignment process
        inpaint_dpt = self._coarse_alignment(render_dpt, inpaint_dpt, inpaint_msk)
        inpaint_dpt = self._refine_movements(render_dpt, inpaint_dpt, inpaint_msk)
        # The fit's shift can push the closest surfaces to the camera or behind it: they stay the closest ones.
        known = ~inpaint_msk & (render_dpt > 0)
        nearest: float = float(render_dpt[known].min()) if known.any() else 0.0
        return np.maximum(inpaint_dpt, max(NEAREST_RATIO * nearest, 1e-3))
