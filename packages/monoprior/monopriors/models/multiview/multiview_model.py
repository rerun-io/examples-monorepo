from collections.abc import Iterator, Sized
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, TypedDict

import cv2
import numpy as np
import torch
from einops import rearrange
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray
from PIL import Image
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters, rescale_intri
from torch import Tensor
from torchvision import transforms as TF


@contextmanager
def amp_autocast(device_type: Literal["cpu", "cuda"], dtype: torch.dtype) -> Iterator[None]:
    """Context manager that wraps torch.amp.autocast with explicit enter/exit."""

    if device_type == "cuda":
        autocast_cm: torch.amp.autocast = torch.amp.autocast(device_type=device_type, dtype=dtype)
        autocast_cm.__enter__()
        try:
            yield None
        finally:
            autocast_cm.__exit__(None, None, None)
    else:
        yield None


class PreprocessingMetadata(TypedDict):
    original_size: tuple[int, int]  # (width, height)
    mode: Literal["crop", "pad"]  # Processing mode
    target_size: int  # Target long side (518 px for VGGT/G3T, 512 px for LoopMap)
    padding: dict[Literal["top", "left", "right", "bottom"], int]  # Padding values
    new_size: tuple[int, int]  # (width, height) after resizing


@dataclass(slots=True)
class MultiviewModelPredictions:
    """Minimal model outputs consumed by Monopriors post-processing."""

    depth: Float32[ndarray, "batch num_cams h w 1"]
    """Per-camera depth maps."""
    depth_conf: Float32[ndarray, "batch num_cams h w"] | None
    """Per-pixel depth confidence; None for a backend without a confidence head."""
    intrinsic: Float32[ndarray, "batch num_cams 3 3"]
    """Per-camera pinhole intrinsics."""
    cam_T_world_b34: Float32[ndarray, "batch num_cams 3 4"]
    """World-to-camera extrinsics."""
    valid_mask: Bool[ndarray, "batch num_cams h w"] | None = None
    """Pixels the backend vouches for (LoopMap: not a depth edge); None keeps every pixel."""


@dataclass
class PreprocessResults:
    images: Float32[torch.Tensor, "N 3 H W"]
    metadata: list[PreprocessingMetadata]


def _preprocess_image(
    rgb: UInt8[ndarray, "H W 3"],
    mode: Literal["crop", "pad"],
    target_size: int,
    patch_size: int,
) -> tuple[Float32[Tensor, "3 resized_h resized_w"], PreprocessingMetadata]:
    """Resize one RGB image with the model's exact PIL preprocessing."""
    pil_img = Image.fromarray(rgb)
    original_width, original_height = pil_img.size
    metadata = PreprocessingMetadata(
        original_size=(original_width, original_height),
        mode=mode,
        target_size=target_size,
        padding={"top": 0, "left": 0, "right": 0, "bottom": 0},
        new_size=(0, 0),
    )

    if mode == "pad":
        if original_width >= original_height:
            new_width = target_size
            new_height = round(original_height * (new_width / original_width) / patch_size) * patch_size
        else:
            new_height = target_size
            new_width = round(original_width * (new_height / original_height) / patch_size) * patch_size

        metadata["new_size"] = (new_width, new_height)
        pad_top = (target_size - new_height) // 2
        pad_bottom = target_size - new_height - pad_top
        pad_left = (target_size - new_width) // 2
        pad_right = target_size - new_width - pad_left
        metadata["padding"] = {"top": pad_top, "bottom": pad_bottom, "left": pad_left, "right": pad_right}

        pil_img = pil_img.resize((new_width, new_height), Image.Resampling.BICUBIC)
        image = TF.ToTensor()(pil_img)
        image = torch.nn.functional.pad(
            image,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant",
            value=1.0,
        )
    else:
        new_width = target_size
        new_height = round(original_height * (new_width / original_width) / patch_size) * patch_size
        metadata["new_size"] = (new_width, new_height)
        pil_img = pil_img.resize((new_width, new_height), Image.Resampling.BICUBIC)
        image = TF.ToTensor()(pil_img)
        if new_height > target_size:
            start_y = (new_height - target_size) // 2
            metadata["padding"]["top"] = -start_y
            image = image[:, start_y : start_y + target_size, :]
            metadata["new_size"] = (new_width, target_size)

    return image, metadata


def preprocess_images(
    rgb_list: list[UInt8[ndarray, "H W 3"]],
    mode: Literal["crop", "pad"] = "crop",
    target_size: int = 518,
    patch_size: int = 14,
) -> PreprocessResults:
    """
    A quick start function to preprocess images for model input.

    Args:
        rgb_list (list): List of RGB images as numpy arrays
        mode (str): Processing mode, either "crop" or "pad"
        target_size (int): Long side in pad mode, width in crop mode
        patch_size (int): The model's patch size; the other side is rounded to a multiple of it

    Returns:
        tuple: (
            torch.Tensor: Batched tensor of preprocessed images with shape (N, 3, H, W),
            list: List of preprocessing metadata dictionaries for each image
        )

    Raises:
        ValueError: If the input list is empty

    Notes:
        - Images with different dimensions will be padded with white (value=1.0)
        - A warning is printed when images have different shapes
        - The function ensures width=target_size while maintaining aspect ratio
        - Height is adjusted to be divisible by patch_size for compatibility with model requirements
    """
    # Check for empty list
    if len(rgb_list) == 0:
        raise ValueError("At least 1 image is required")

    if len(rgb_list) == 1:
        processed = [_preprocess_image(rgb_list[0], mode, target_size, patch_size)]
    else:
        with ThreadPoolExecutor(max_workers=min(8, len(rgb_list))) as executor:
            processed = list(executor.map(lambda rgb: _preprocess_image(rgb, mode, target_size, patch_size), rgb_list))

    images = [image for image, _ in processed]
    metadata_list = [metadata for _, metadata in processed]
    shapes = {(image.shape[1], image.shape[2]) for image in images}

    # Check if we have different shapes
    if len(shapes) > 1:
        print(f"Warning: Found images with different shapes: {shapes}")
        # Find maximum dimensions
        max_height = max(shape[0] for shape in shapes)
        max_width = max(shape[1] for shape in shapes)

        # Pad images if necessary
        padded_images = []
        for i, img in enumerate(images):
            h_padding = max_height - img.shape[1]
            w_padding = max_width - img.shape[2]

            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                # Update metadata with additional padding
                metadata_list[i]["padding"]["top"] += pad_top
                metadata_list[i]["padding"]["bottom"] += pad_bottom
                metadata_list[i]["padding"]["left"] += pad_left
                metadata_list[i]["padding"]["right"] += pad_right

                img = torch.nn.functional.pad(
                    img,
                    (pad_left, pad_right, pad_top, pad_bottom),
                    mode="constant",
                    value=1.0,
                )
            padded_images.append(img)
        images = padded_images

    images = torch.stack(images)  # concatenate images

    # Ensure correct shape when single image is (1, C, H, W)
    if len(rgb_list) == 1 and images.dim() == 3:
        images = images.unsqueeze(0)

    return PreprocessResults(images=images, metadata=metadata_list)


def remove_padding_from_prediction(
    pred: np.ndarray,
    metadata: PreprocessingMetadata,
) -> np.ndarray:
    """
    Remove padding from a prediction tensor based on preprocessing metadata.

    Args:
        pred: The prediction tensor/array with padding
        metadata: Dictionary containing padding information

    Returns:
        The unpadded array/tensor
    """
    # Get padding values
    pad_top: int = metadata["padding"]["top"]
    pad_left: int = metadata["padding"]["left"]
    new_width: int = metadata["new_size"][0]
    new_height: int = metadata["new_size"][1]

    if metadata["mode"] == "pad":
        # For pad mode, we need to crop out the padding
        if pred.ndim == 2:  # For 2D arrays like depth maps or masks
            return pred[pad_top : pad_top + new_height, pad_left : pad_left + new_width]
        elif pred.ndim == 3:  # For RGB images (H, W, C)
            return pred[pad_top : pad_top + new_height, pad_left : pad_left + new_width, :]
        else:
            raise ValueError(f"Unsupported tensor dimension: {pred.ndim}")
    else:  # For crop mode
        # In crop mode, padding values are used differently and might be negative
        # But we generally don't need to uncrop - we just need to resize later
        return pred


def filter_confidences(confidence: Float32[ndarray, "H W"], keep_top_percent: int | float) -> UInt8[ndarray, "H W"]:
    """
    Create a confidence mask by keeping the top percentage of pixels.

    Args:
        confidence: 2D confidence map where higher values indicate higher confidence
        keep_top_percent: Percentage of pixels to keep (0-100). E.g., 25.0 keeps top 25%

    Returns:
        Binary mask as UInt8 array with values 0 (filtered out) or 255 (kept)

    Notes:
        - Selects the order statistic equivalent to pixels >= the linear
          (100 - keep_top_percent) percentile without sorting the full array
        - Also filters out very low confidence values (< 1e-5) regardless of percentile
    """
    percentile: float = 100.0 - float(keep_top_percent)
    rank: int = int(np.ceil((percentile / 100.0) * (confidence.size - 1)))
    conf_threshold: float = float(np.partition(confidence, rank, axis=None)[rank])
    mask: Bool[ndarray, "H W"] = (confidence >= conf_threshold) & (confidence > 1e-5)
    mask: UInt8[ndarray, "H W"] = (mask * 255).astype(np.uint8)
    return mask


def robust_filter_confidences(
    confidence: Float32[ndarray, "H W"], keep_top_percent: int | float
) -> UInt8[ndarray, "H W"]:
    """
    Robust confidence filtering that handles edge cases in percentile-based thresholding.

    This function addresses the issue where standard percentile thresholding can overshoot
    the target percentage when many pixels share the same confidence value as the percentile
    pivot (e.g., in nearly constant confidence maps).

    Args:
        confidence: 2D confidence map where higher values indicate higher confidence
        keep_top_percent: Target percentage of pixels to keep (0-100)

    Returns:
        Binary mask as UInt8 array with values 0 (filtered out) or 255 (kept)

    Notes:
        - Iteratively reduces the percentile threshold until the actual kept percentage
          is within tolerance (±10 percentage points) of the target
        - Uses filter_confidences() internally for the actual filtering
        - Handles degenerate cases like uniform confidence distributions
        - May keep slightly fewer pixels than requested to avoid significant overshoot
    """

    keep_top_percent: int | float = keep_top_percent
    mask: UInt8[ndarray, "H W"] = filter_confidences(confidence, keep_top_percent)
    # check percentage of values in masks that are 255
    percentage_255: float = float(100.0 * np.sum(mask == 255) / mask.size)
    tol: float = 10.0  # allowable deviation in percentage points
    target: float = float(keep_top_percent)
    while percentage_255 >= target + tol:
        keep_top_percent -= 1.0
        mask: UInt8[ndarray, "H W"] = filter_confidences(confidence, keep_top_percent)
        percentage_255: float = float(100.0 * np.sum(mask == 255) / mask.size)

    return mask


@dataclass
class MultiviewPred:
    """
    Multiview Consistent Depth Prediction.

    Attributes:
        cam_name (str): Name of the camera.
        rgb_image (UInt8[ndarray, "H W 3"]): RGB image.
        depth_map (UInt16[ndarray, "H W"]): Depth map computed from multi-view structure-from-motion.
            The depth values are scale-consistent across views, but only accurate up to an unknown global scale factor.
        pinhole_param (PinholeParameters): Pinhole camera parameters.
    """

    cam_name: str
    rgb_image: UInt8[ndarray, "H W 3"]
    depth_map: Float32[ndarray, "H W"]
    confidence_mask: Float32[ndarray, "H W"] | None
    """Per-pixel depth confidence; None for a backend without a confidence head."""
    pinhole_param: PinholeParameters
    valid_mask: Bool[ndarray, "H W"] | None = None
    """Pixels the backend vouches for; None keeps every pixel."""


def generate_multiview_pred(
    pred_class: MultiviewModelPredictions,
    img_tensors: Float32[Tensor, "num_img 3 resized_h resized_w"],
    rgb_list: list[UInt8[ndarray, "original_h original_w 3"]],
    metadata_list: list[PreprocessingMetadata] | None = None,
) -> list[MultiviewPred]:
    batch_size: int = pred_class.depth.shape[0]
    if batch_size != 1:
        raise ValueError(f"generate_multiview_pred supports a batch of one scene, got {batch_size}.")
    # Index the single scene; these are views, so the padding fix below writes through as before.
    depth_map_batch: Float32[ndarray, "num_cams resized_h resized_w 1"] = pred_class.depth[0]
    depth_conf_batch: Float32[ndarray, "num_cams resized_h resized_w"] | None = (
        None if pred_class.depth_conf is None else pred_class.depth_conf[0]
    )
    valid_mask_batch: Bool[ndarray, "num_cams resized_h resized_w"] | None = (
        None if pred_class.valid_mask is None else pred_class.valid_mask[0]
    )
    intrinsics: Float32[ndarray, "num_cams 3 3"] = pred_class.intrinsic[0]
    cam_T_world: Float32[ndarray, "num_cams 3 4"] = pred_class.cam_T_world_b34[0]

    # Get colors from original images and reshape them to match points
    processed_img_batch: Float32[ndarray, "num_cams 3 resized_h resized_w"] = img_tensors.numpy(force=True)
    # Rearrange to match point shape expectation
    processed_img_batch: Float32[ndarray, "num_cams resized_h resized_w 3"] = rearrange(
        processed_img_batch,
        "num_cams C resized_h resized_w -> num_cams resized_h resized_w C",
    )

    # Process each image's data first - remove padding if metadata is available
    if metadata_list:
        depth_maps: list[Float32[ndarray, "H W 1"]] = []
        processed_imgs: list[Float32[ndarray, "H W 3"]] = []
        depth_confs: list[Float32[ndarray, "H W"]] | None = None if depth_conf_batch is None else []
        valid_masks: list[Bool[ndarray, "H W"]] | None = None if valid_mask_batch is None else []

        for i in range(len(processed_img_batch)):
            # Remove padding from depths, world points, processed images, and confidence maps
            depth_maps.append(remove_padding_from_prediction(depth_map_batch[i], metadata_list[i]))
            processed_imgs.append(remove_padding_from_prediction(processed_img_batch[i], metadata_list[i]))
            if depth_confs is not None and depth_conf_batch is not None:
                depth_confs.append(remove_padding_from_prediction(depth_conf_batch[i], metadata_list[i]))
            if valid_masks is not None and valid_mask_batch is not None:
                valid_masks.append(remove_padding_from_prediction(valid_mask_batch[i], metadata_list[i]))

            # Also need to update camera intrinsics to account for removed padding
            if metadata_list[i]["mode"] == "pad":
                pad_left: int = metadata_list[i]["padding"]["left"]
                pad_top: int = metadata_list[i]["padding"]["top"]

                # Adjust principal point to account for removed padding
                intrinsics[i, 0, 2] -= pad_left
                intrinsics[i, 1, 2] -= pad_top

    else:
        depth_maps = list(depth_map_batch)
        processed_imgs = list(processed_img_batch)
        depth_confs = None if depth_conf_batch is None else list(depth_conf_batch)
        valid_masks = None if valid_mask_batch is None else list(valid_mask_batch)

    num_cams = len(rgb_list)
    per_camera_outputs: list[Sized] = [intrinsics, cam_T_world, processed_imgs, depth_maps]
    per_camera_outputs += [values for values in (depth_confs, valid_masks) if values is not None]
    if not all(len(values) == num_cams for values in per_camera_outputs):
        raise ValueError("Model outputs and RGB inputs must contain the same number of cameras.")

    def materialize_prediction(idx: int) -> MultiviewPred:
        intri = intrinsics[idx]
        extri = cam_T_world[idx]
        processed_img = processed_imgs[idx]
        original_img = rgb_list[idx]
        depth_map = depth_maps[idx]
        cam_name: str = f"camera_{idx}"
        intri_param = Intrinsics(
            camera_conventions="RDF",
            fl_x=float(intri[0, 0]),
            fl_y=float(intri[1, 1]),
            cx=float(intri[0, 2]),
            cy=float(intri[1, 2]),
            width=processed_img.shape[1],
            height=processed_img.shape[0],
        )
        extri_param: Extrinsics = Extrinsics(cam_R_world=extri[:, :3], cam_t_world=extri[:, 3])

        pinhole_param = PinholeParameters(name=cam_name, intrinsics=intri_param, extrinsics=extri_param)

        depth_map = depth_map.squeeze()
        processed_min: float = float(processed_img.min())
        processed_range: float = float(processed_img.max()) - processed_min
        normalized: Float32[ndarray, "resized_h resized_w 3"] = (
            (processed_img - processed_min) / processed_range
            if processed_range > 0.0
            else np.clip(processed_img, 0.0, 1.0)
        )
        lowres_rgb: UInt8[ndarray, "resized_h resized_w 3"] = (normalized * 255).clip(0, 255).astype(np.uint8)
        rgb_image: UInt8[ndarray, "orig_h orig_w 3"] = cv2.resize(
            lowres_rgb,
            (original_img.shape[1], original_img.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

        original_wh: tuple[int, int] = (original_img.shape[1], original_img.shape[0])
        # INTER_NEAREST keeps confidence and mask values from blending across depth edges.
        conf_mask: Float32[ndarray, "orig_h orig_w"] | None = (
            None
            if depth_confs is None
            else cv2.resize(depth_confs[idx].astype(np.float32), original_wh, interpolation=cv2.INTER_NEAREST)
        )
        valid_mask: Bool[ndarray, "orig_h orig_w"] | None = (
            None
            if valid_masks is None
            else cv2.resize(valid_masks[idx].astype(np.uint8), original_wh, interpolation=cv2.INTER_NEAREST).astype(bool)
        )
        # Use INTER_NEAREST for depth map to preserve discontinuities and avoid floating artifacts
        depth_map: Float32[ndarray, "orig_h orig_w"] = cv2.resize(
            depth_map, (original_img.shape[1], original_img.shape[0]), interpolation=cv2.INTER_NEAREST
        )

        # rescale camera parameters to original image size
        pinhole_param.intrinsics = rescale_intri(
            pinhole_param.intrinsics,
            target_width=original_img.shape[1],
            target_height=original_img.shape[0],
        )

        return MultiviewPred(
            cam_name=cam_name,
            rgb_image=rgb_image,
            depth_map=depth_map,
            confidence_mask=conf_mask,
            pinhole_param=pinhole_param,
            valid_mask=valid_mask,
        )

    if num_cams == 1:
        return [materialize_prediction(0)]
    with ThreadPoolExecutor(max_workers=min(8, num_cams)) as executor:
        return list(executor.map(materialize_prediction, range(num_cams)))
