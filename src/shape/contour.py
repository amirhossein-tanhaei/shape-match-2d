import cv2
import numpy as np


def extract_contours(binary_mask):
    if binary_mask is None or binary_mask.size == 0:
        raise ValueError("Invalid binary mask.")

    if binary_mask.ndim != 2 or binary_mask.dtype != np.uint8:
        raise ValueError("Input must be an 8-bit binary mask.")

    contours, _ = cv2.findContours(
        binary_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    return contours


def extract_features(contours):
    features = []

    for contour in contours:

        # Calculate contour area and perimeter
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        # Calculate center coordinates
        moments = cv2.moments(contour)

        if abs(moments["m00"]) > 1e-7:
            center_x = moments["m10"] / moments["m00"]
            center_y = moments["m01"] / moments["m00"]
        else:
            points = contour.reshape(-1, 2)
            center_x, center_y = points.mean(axis=0)

        # Calculate bounding box dimensions
        x, y, width, height = cv2.boundingRect(contour)

        # Calculate circularity
        if perimeter > 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
        else:
            circularity = 0.0

        # Each row contains:
        # Column 0: Center X coordinate
        # Column 1: Center Y coordinate
        # Column 2: Width of the bounding box
        # Column 3: Height of the bounding box
        # Column 4: Circularity (0 to 1)

        features.append([
            center_x,
            center_y,
            width,
            height,
            circularity
        ])
    return np.array(features, dtype=np.float32).reshape(-1, 5)

    return np.array(features, dtype=np.float32).reshape(-1, 5)
