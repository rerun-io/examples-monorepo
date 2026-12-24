import cv2
import numpy as np
from jaxtyping import Float


def dpt2xyz(
    dpt: Float[np.ndarray, "H W"],
    intrinsic: Float[np.ndarray, "3 3"],
) -> Float[np.ndarray, "H W 3"]:
    # get grid
    height, width = dpt.shape[0:2]
    grid_u = np.arange(width)[None, :].repeat(height, axis=0)
    grid_v = np.arange(height)[:, None].repeat(width, axis=1)
    grid = np.concatenate([grid_u[:, :, None], grid_v[:, :, None], np.ones_like(grid_v)[:, :, None]], axis=-1)
    uvz = grid * dpt[:, :, None]
    # inv intrinsic
    inv_intrinsic = np.linalg.inv(intrinsic)
    xyz = np.einsum("ab,hwb->hwa", inv_intrinsic, uvz)
    return xyz


def transform_points(pts, transform):
    h, w = transform.shape
    if h == 3 and w == 3:
        return pts @ transform.T
    if h == 3 and w == 4:
        return pts @ transform[:, :3].T + transform[:, 3:].T
    elif h == 4 and w == 4:
        return pts @ transform[0:3, :3].T + transform[0:3, 3:].T
    else:
        raise NotImplementedError


def alpha_inpaint_mask(render_alpha):
    render_alpha = render_alpha.detach().squeeze().cpu().numpy()
    paint_mask = 1.0 - np.around(render_alpha)
    # slightly clean mask
    kernel = np.ones((5, 5), np.uint8)
    paint_mask = cv2.erode(paint_mask, kernel, iterations=1)
    paint_mask = cv2.dilate(paint_mask, kernel, iterations=3)
    paint_mask = paint_mask > 0.5
    return paint_mask
