import math

from PIL import Image


def add_border_and_mask(
    image: Image.Image,
    zoom_all: int | float = 1.0,
    zoom_left: int | float = 0,
    zoom_right: int | float = 0,
    zoom_up: int | float = 0,
    zoom_down: int | float = 0,
    overlap: int | float = 0,
) -> tuple[Image.Image, Image.Image]:
    """
    Adds a black border around the given image with individual side control and generates a corresponding mask.

    Parameters:
        image (Image.Image): The input PIL image to which the border will be added.
        zoom_all (int | float, optional): Uniform zoom factor applied to all sides. Default is 1.0 (no zoom).
        zoom_left (int | float, optional): Zoom factor for the left border as a fraction of the image width. Default is 0.
        zoom_right (int | float, optional): Zoom factor for the right border as a fraction of the image width. Default is 0.
        zoom_up (int | float, optional): Zoom factor for the top border as a fraction of the image height. Default is 0.
        zoom_down (int | float, optional): Zoom factor for the bottom border as a fraction of the image height. Default is 0.
        overlap (int | float, optional): Overlap between the mask and the original image as a fraction of the image size. Default is 0.

    Returns:
        tuple[Image.Image, Image.Image]:
            - The new image with the black border added.
            - A mask image (mode "L") where the border is white (255) and the original image area is black (0), with overlap applied.
    """
    orig_width, orig_height = image.size

    # Calculate padding for each side (in pixels)
    left_pad = int(orig_width * zoom_left)
    right_pad = int(orig_width * zoom_right)
    top_pad = int(orig_height * zoom_up)
    bottom_pad = int(orig_height * zoom_down)

    # Calculate overlap in pixels
    overlap_left = int(orig_width * overlap)
    overlap_right = int(orig_width * overlap)
    overlap_top = int(orig_height * overlap)
    overlap_bottom = int(orig_height * overlap)

    # If using the all-sides zoom, add it to each side
    if zoom_all > 1.0:
        extra_each_side: float = (zoom_all - 1.0) / 2
        left_pad += int(orig_width * extra_each_side)
        right_pad += int(orig_width * extra_each_side)
        top_pad += int(orig_height * extra_each_side)
        bottom_pad += int(orig_height * extra_each_side)

    # Calculate new dimensions (multiples of 32, rounded up: rounding down would cut the photo when the border is thin)
    new_width = 32 * math.ceil((orig_width + left_pad + right_pad) / 32)
    new_height = 32 * math.ceil((orig_height + top_pad + bottom_pad) / 32)

    # Create new image with black border
    bordered_image = Image.new("RGB", (new_width, new_height), (0, 0, 0))
    # Paste original image in position
    paste_x = left_pad
    paste_y = top_pad
    bordered_image.paste(image, (paste_x, paste_y))

    # Create mask (white where the border is, black where the original image was)
    mask: Image.Image = Image.new("L", (new_width, new_height), 255)  # White background
    # Paste black rectangle with overlap adjustment
    mask.paste(
        0,
        (
            paste_x + overlap_left,  # Left edge moves right
            paste_y + overlap_top,  # Top edge moves down
            paste_x + orig_width - overlap_right,  # Right edge moves left
            paste_y + orig_height - overlap_bottom,  # Bottom edge moves up
        ),
    )

    return bordered_image, mask


def process_image(image: Image.Image, max_dimension: int = 1920) -> Image.Image:
    """The photo scaled down to fit ``max_dimension``, never up, with both sides rounded to multiples of 32 (at least 32).

    Args:
        image: The photo.
        max_dimension: Longest side of the result in pixels, a multiple of 32.
    """
    scale: float = min(1.0, max_dimension / max(image.size))
    width, height = (max(32, 32 * round(side * scale / 32)) for side in image.size)
    return image if (width, height) == image.size else image.resize((width, height), Image.Resampling.LANCZOS)
