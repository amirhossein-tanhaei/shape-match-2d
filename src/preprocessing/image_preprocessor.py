import cv2
import numpy as np
from pathlib import Path


def load_image(image_path):
    path = Path(str(image_path).strip().strip('"'))

    if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise ValueError("Only PNG and JPG images are supported.")

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None or image.size == 0:
        raise ValueError(f"Unable to read image: {path}")

    return image


def convert_to_grayscale(image):
    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if image.dtype != np.uint8:
        raise ValueError("Image must have uint8 data type.")

    if image.ndim == 2:
        return image.copy()

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be grayscale or BGR.")

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_threshold(gray_image, method="otsu"):
    if gray_image is None or gray_image.size == 0:
        raise ValueError("Invalid grayscale image.")

    if gray_image.ndim != 2 or gray_image.dtype != np.uint8:
        raise ValueError("Input must be an 8-bit grayscale image.")

    if method == "global":
        _, binary = cv2.threshold(
            gray_image, 127, 255, cv2.THRESH_BINARY
        )

    elif method == "otsu":
        _, binary = cv2.threshold(
            gray_image, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    elif method == "adaptive":
        block_size = min(11, min(gray_image.shape))

        if block_size % 2 == 0:
            block_size -= 1

        if block_size < 3:
            raise ValueError(
                "Image is too small for adaptive thresholding."
            )

        binary = cv2.adaptiveThreshold(
            gray_image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            2
        )

    else:
        raise ValueError(
            "Method must be global, otsu or adaptive."
        )

    # Assume the background occupies most of the image border.
    border = np.concatenate((
        binary[0, :],
        binary[-1, :],
        binary[1:-1, 0],
        binary[1:-1, -1]
    ))

    if np.count_nonzero(border == 255) > border.size / 2:
        binary = cv2.bitwise_not(binary)

    return binary


def preprocess_image(image, method="otsu"):
    gray = convert_to_grayscale(image)

    kernel_size = min(5, min(gray.shape))

    if kernel_size % 2 == 0:
        kernel_size -= 1

    if kernel_size >= 3:
        gray = cv2.GaussianBlur(
            gray, (kernel_size, kernel_size), 0
        )

    return apply_threshold(gray, method)
