
import cv2
import numpy as np
import uuid


def extract_geometric_features(contour, binary_mask, shape_id=None):
    """
Extract 11 geometric features from a shape contour.

Parameters
----------
contour : numpy.ndarray
    Shape boundary coordinates.
    Accepts OpenCV contour format (N, 1, 2)
    or coordinate format (N, 2).

binary_mask : numpy.ndarray
    Two-dimensional binary image.
    0 represents the background.
    255 represents the foreground object.
    Used to validate image dimensions and contour coordinates.

shape_id : str, optional
    Unique identifier for the shape.
    If not provided, a UUID-based identifier is generated.

Returns
-------
dict
    Structured shape information containing:

    shape_id : str
        Shape identifier.

    contour : numpy.ndarray
        A copy of the validated contour.

    geometric_features : dict
        Contains 11 geometric features:

        area_px2:
            Contour area in square pixels.

        perimeter_px:
            Contour perimeter in pixels.

        centroid_x_px:
            Horizontal centroid coordinate.

        centroid_y_px:
            Vertical centroid coordinate.

        bounding_box_width_px:
            Bounding box width in pixels.

        bounding_box_height_px:
            Bounding box height in pixels.

        aspect_ratio:
            Bounding box width divided by height.

        circularity:
            Measure of how close the shape is to a circle.

        solidity:
            Ratio of contour area to convex hull area.

        extent:
            Ratio of contour area to bounding box area.

        eccentricity:
            Measure of shape elongation, from 0 to 1.

Notes
-----
This function calculates geometric features from an existing contour.
It does not extract contours from the binary mask.
Contour extraction must be performed separately.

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

    # 3. Validate contour coordinates
    if (
        np.any(contour[:, 0] < 0)
        or np.any(contour[:, 0] >= image_width)
        or np.any(contour[:, 1] < 0)
        or np.any(contour[:, 1] >= image_height)
    ):
        raise ValueError("Contour coordinates are outside the image.")

    contour = contour.astype(np.float32).reshape(-1, 1, 2)

    # 4. Generate shape ID
    if shape_id is None:
        shape_id = f"shape_{uuid.uuid4().hex}"

    if not isinstance(shape_id, str) or not shape_id.strip():
        raise ValueError("shape_id must be a non-empty string.")

    # 5. Calculate area and perimeter
    area_px2 = float(cv2.contourArea(contour))
    perimeter_px = float(cv2.arcLength(contour, True))

    if area_px2 <= 0 or perimeter_px <= 0:
        raise ValueError("Invalid contour geometry.")

    # 6. Calculate bounding box
    x, y, w, h = cv2.boundingRect(contour)

    if w <= 0 or h <= 0:
        raise ValueError("Invalid bounding box.")

    # 7. Calculate centroid
    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        raise ValueError("Cannot calculate centroid.")

    centroid_x_px = moments["m10"] / moments["m00"]
    centroid_y_px = moments["m01"] / moments["m00"]

    # 8. Calculate convex hull and solidity
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    if hull_area <= 0:
        raise ValueError("Invalid convex hull.")

    # 9. Calculate geometric features
    aspect_ratio = w / h

    circularity = (4 * np.pi * area_px2) / (perimeter_px ** 2)
    circularity = float(np.clip(circularity, 0.0, 1.0))

    solidity = float(np.clip(area_px2 / hull_area, 0.0, 1.0))

    extent = float(np.clip(area_px2 / (w * h), 0.0, 1.0))

    # 10. Calculate eccentricity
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

    # 11. Store geometric features
    geometric_features = {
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

    # 12. Return structured shape data
    return {
        "shape_id": shape_id,
        "contour": contour.copy(),
        "geometric_features": geometric_features
    }
