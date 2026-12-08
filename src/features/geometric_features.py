
import cv2
import numpy as np


def extract_geometric_features(contour, binary_mask):
    """
    Extract 11 geometric features from a 2D contour.

    binary_mask convention:
        0   = background
        255 = object
    """

    # 1. Validate binary mask
    if not isinstance(binary_mask, np.ndarray):
        raise ValueError("binary_mask must be a NumPy array.")

    if binary_mask.ndim != 2 or binary_mask.size == 0:
        raise ValueError("Invalid binary mask.")

    if not np.isin(binary_mask, [0, 255]).all():
        raise ValueError("binary_mask must contain only 0 and 255.")

    image_height, image_width = binary_mask.shape

    # 2. Validate contour
    if not isinstance(contour, np.ndarray):
        raise ValueError("contour must be a NumPy array.")

    if not np.issubdtype(contour.dtype, np.number) or not np.isrealobj(contour):
        raise ValueError("Contour must contain real numeric coordinates.")

    if contour.ndim == 3 and contour.shape[1:] == (1, 2):
        contour = contour.reshape(-1, 2)

    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError("Invalid contour shape.")

    if len(contour) < 3:
        raise ValueError("Contour must contain at least 3 points.")

    if not np.isfinite(contour).all():
        raise ValueError("Contour contains invalid coordinates.")

    # 3. Check contour coordinates against image dimensions
    if (
        np.any(contour[:, 0] < 0)
        or np.any(contour[:, 0] >= image_width)
        or np.any(contour[:, 1] < 0)
        or np.any(contour[:, 1] >= image_height)
    ):
        raise ValueError("Contour coordinates are outside the image.")

    contour = contour.astype(np.float32).reshape(-1, 1, 2)

    # 4. Area and perimeter
    area_px2 = float(cv2.contourArea(contour))
    perimeter_px = float(cv2.arcLength(contour, True))

    if area_px2 <= 0 or perimeter_px <= 0:
        raise ValueError("Invalid contour geometry.")

    # 5. Bounding box
    x, y, w, h = cv2.boundingRect(contour)

    if w <= 0 or h <= 0:
        raise ValueError("Invalid bounding box.")

    # 6. Centroid
    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        raise ValueError("Cannot calculate centroid.")

    centroid_x_px = moments["m10"] / moments["m00"]
    centroid_y_px = moments["m01"] / moments["m00"]

    # 7. Convex hull and solidity
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    if hull_area <= 0:
        raise ValueError("Invalid convex hull.")

    # 8. Shape features
    aspect_ratio = w / h

    circularity = (4 * np.pi * area_px2) / (perimeter_px ** 2)
    circularity = float(np.clip(circularity, 0.0, 1.0))

    solidity = float(np.clip(area_px2 / hull_area, 0.0, 1.0))

    extent = float(np.clip(area_px2 / (w * h), 0.0, 1.0))

    # 9. Eccentricity
    covariance = np.array([
        [
            moments["mu20"] / moments["m00"],
            moments["mu11"] / moments["m00"]
        ],
        [
            moments["mu11"] / moments["m00"],
            moments["mu02"] / moments["m00"]
        ]
    ], dtype=np.float64)

    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)

    if eigenvalues[1] > 0:
        ratio = np.clip(eigenvalues[0] / eigenvalues[1], 0.0, 1.0)
        eccentricity = float(np.sqrt(1.0 - ratio))
    else:
        eccentricity = 0.0

    # 10. Return all 11 features
    return {
        "area_px2": float(area_px2),
        "perimeter_px": float(perimeter_px),
        "centroid_x_px": float(centroid_x_px),
        "centroid_y_px": float(centroid_y_px),
        "bounding_box_width_px": float(w),
        "bounding_box_height_px": float(h),
        "aspect_ratio": float(aspect_ratio),
        "circularity": circularity,
        "solidity": solidity,
        "extent": extent,
        "eccentricity": eccentricity
    }
