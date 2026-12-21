
import cv2
import numpy as np


def extract_hu_moments(shape_id: str, contour: np.ndarray):
    """
    Extract seven raw Hu moments from an object's contour.

    Parameters
    ----------
    shape_id : str
        Unique identifier of the shape.

    contour : numpy.ndarray
        Object contour in OpenCV format.
        Usually obtained from cv2.findContours().

    Returns
    -------
    hu_features : dict
        Shape ID and seven raw Hu moments.
    """

    if not isinstance(shape_id, str) or not shape_id.strip():
        raise ValueError("shape_id must be a non-empty string.")

    if not isinstance(contour, np.ndarray):
        raise TypeError("contour must be a NumPy array")

    if contour.size == 0:
        raise ValueError("contour cannot be empty")

    if contour.ndim == 2:
        if contour.shape[1] != 2:
            raise ValueError("contour must have shape (N, 2) or (N, 1, 2)")

    elif contour.ndim == 3:
        if contour.shape[1:] != (1, 2):
            raise ValueError("contour must have shape (N, 2) or (N, 1, 2)")

    else:
        raise ValueError("Invalid contour dimensions")

    if len(contour) < 3:
        raise ValueError("contour must contain at least 3 points")

    # Convert contour to OpenCV-compatible format
    try:
        contour = np.asarray(contour, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("contour must contain numeric values")

    if not np.all(np.isfinite(contour)):
        raise ValueError("contour must contain only finite values")

    # Calculate image moments from contour
    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        raise ValueError("Contour has zero area")

    # Extract seven raw Hu moments
    hu_moments = cv2.HuMoments(moments).flatten()

    # Build output dictionary
    hu_features = {
        "shape_id": shape_id
    }

    for i in range(7):
        hu_features[f"hu_moment_{i+1}"] = float(hu_moments[i])

    return hu_features
