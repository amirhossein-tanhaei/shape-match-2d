
import cv2
import numpy as np


NUM_POINTS = 100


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


def resample_contour(contour, num_points=NUM_POINTS):
    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    points = np.asarray(contour, dtype=np.float32).reshape(-1, 2)

    if len(points) < 2:
        raise ValueError("Contour has insufficient points.")

    points = points[
        np.concatenate((
            [True],
            np.any(np.diff(points, axis=0) != 0, axis=1)
        ))
    ]

    if len(points) < 2:
        raise ValueError("Insufficient distinct points.")

    points = np.vstack((points, points[0]))

    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0], np.cumsum(distances)))
    perimeter = cumulative[-1]

    if perimeter <= 0:
        raise ValueError("Invalid contour perimeter.")

    samples = np.linspace(
        0, perimeter, num_points, endpoint=False
    )

    x = np.interp(samples, cumulative, points[:, 0])
    y = np.interp(samples, cumulative, points[:, 1])

    return np.column_stack((x, y)).astype(np.float32)


def normalize_contour(contour):
    points = np.asarray(contour, dtype=np.float32).reshape(-1, 2)

    if len(points) < 2:
        raise ValueError("Invalid contour.")

    centered = points - points.mean(axis=0)
    scale = np.max(np.linalg.norm(centered, axis=1))

    if scale <= 0:
        raise ValueError("Cannot normalize contour.")

    return (centered / scale).astype(np.float32)


def prepare_contours(binary_mask, num_points=NUM_POINTS):
    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    contours = extract_contours(binary_mask)
    prepared = []

    for contour in contours:
        if cv2.arcLength(contour, True) <= 0:
            continue

        sampled = resample_contour(contour, num_points)
        normalized = normalize_contour(sampled)
        prepared.append(normalized)

    if not prepared:
        return np.empty(
            (0, num_points, 2),
            dtype=np.float32
        )

    return np.stack(prepared).astype(np.float32)
