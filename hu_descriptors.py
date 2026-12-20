
import cv2
import numpy as np

from hu_preprocessing import signed_log_hu


def extract_hu_moments(binary_mask):
    """
    Extract seven raw Hu moments and their
    signed logarithmic transformations.

    Parameters
    ----------
    binary_mask : numpy.ndarray
        2D binary image.
        Background = 0
        Object = 255

    Returns
    -------
    dict
        Seven raw Hu moments and seven signed-log values.
    """

    if binary_mask is None:
        raise ValueError("binary_mask cannot be None")

    if not isinstance(binary_mask, np.ndarray):
        raise TypeError("binary_mask must be a NumPy array")

    if binary_mask.ndim != 2:
        raise ValueError("binary_mask must be a 2D array")

    if binary_mask.size == 0:
        raise ValueError("binary_mask cannot be empty")

    binary_mask = (binary_mask > 0).astype(np.uint8)

    moments = cv2.moments(binary_mask, binaryImage=True)

    if moments["m00"] == 0:
        raise ValueError("No object found in binary_mask")

    hu_moments = cv2.HuMoments(moments).flatten()

    hu_log = signed_log_hu(hu_moments)

    hu_features = {}

    for i in range(7):
        hu_features[f"hu_moment_{i+1}"] = float(hu_moments[i])
        hu_features[f"hu_log_{i+1}"] = float(hu_log[i])

    return hu_features
