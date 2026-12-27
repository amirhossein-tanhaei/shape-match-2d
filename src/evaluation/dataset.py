
from pathlib import Path
import csv
import math

import cv2
import numpy as np


SHAPE_CLASSES = [
    "circle",
    "triangle",
    "square",
    "rectangle",
    "star",
    "ellipse",
    "polygon",
]


def create_base_shape(shape_name, image_size, rng):
    """Create one binary geometric shape."""

    mask = np.zeros((image_size, image_size), dtype=np.uint8)

    center = image_size // 2
    size = int(image_size * rng.uniform(0.25, 0.32))

    if shape_name == "circle":
        cv2.circle(mask, (center, center), size, 255, -1)

    elif shape_name == "ellipse":
        cv2.ellipse(
            mask,
            (center, center),
            (size, int(size * 0.65)),
            0, 0, 360, 255, -1
        )

    elif shape_name in ("square", "rectangle"):
        width = size * (2 if shape_name == "square" else 2)
        height = size * 2

        if shape_name == "rectangle":
            width = int(size * 1.7)
            height = size

        cv2.rectangle(
            mask,
            (center - width // 2, center - height // 2),
            (center + width // 2, center + height // 2),
            255,
            -1,
        )

    elif shape_name == "triangle":
        points = np.array([
            [center, center - size],
            [center - size, center + size],
            [center + size, center + size],
        ], dtype=np.int32)

        cv2.fillPoly(mask, [points], 255)

    elif shape_name == "star":
        points = []

        for i in range(10):
            angle = -math.pi / 2 + i * math.pi / 5
            radius = size if i % 2 == 0 else size * 0.42

            x = int(center + radius * math.cos(angle))
            y = int(center + radius * math.sin(angle))

            points.append([x, y])

        cv2.fillPoly(
            mask,
            [np.array(points, dtype=np.int32)],
            255,
        )

    elif shape_name == "polygon":
        sides = int(rng.integers(5, 9))
        points = []

        for i in range(sides):
            angle = -math.pi / 2 + 2 * math.pi * i / sides
            radius = size * rng.uniform(0.85, 1.0)

            x = int(center + radius * math.cos(angle))
            y = int(center + radius * math.sin(angle))

            points.append([x, y])

        cv2.fillPoly(
            mask,
            [np.array(points, dtype=np.int32)],
            255,
        )

    return mask


def apply_transformations(base_mask, rng, image_size):
    """Apply geometric and visual transformations."""

    scale = float(rng.uniform(0.75, 1.20))
    rotation = float(rng.uniform(0, 360))

    tx = int(rng.integers(-20, 21))
    ty = int(rng.integers(-20, 21))

    center = image_size // 2

    matrix = cv2.getRotationMatrix2D(
        (center, center),
        rotation,
        scale,
    )

    matrix[0, 2] += tx
    matrix[1, 2] += ty

    transformed = cv2.warpAffine(
        base_mask,
        matrix,
        (image_size, image_size),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Optional boundary variation
    boundary_change = "none"
    if rng.random() < 0.5:
        kernel = np.ones((3, 3), dtype=np.uint8)

        if rng.random() < 0.5:
            boundary_change = "dilate"
            transformed = cv2.dilate(
                transformed, kernel, iterations=1
            )
        else:
            boundary_change = "erode"
            transformed = cv2.erode(
                transformed, kernel, iterations=1
            )

    # Salt-and-pepper noise
    noise_level = float(rng.uniform(0, 0.015))

    if noise_level > 0.005:
        noise = rng.random(transformed.shape)

        transformed[noise < noise_level / 2] = 255
        transformed[noise > 1 - noise_level / 2] = 0
    else:
        noise_level = 0.0  # no noise was applied

    return transformed, {
        "rotation_deg": round(rotation, 2),
        "scale": round(scale, 3),
        "translation_x": tx,
        "translation_y": ty,
        "noise_level": round(noise_level, 4),
        "boundary_change": boundary_change,
    }


def generate_dataset(
    output_dir="data/generated",
    samples_per_source=6,
    sources_per_class=3,
    image_size=256,
    seed=42,
):
    """
    Generate a reproducible geometric shape dataset.

    Returns:
        list[dict]: Metadata for generated images.
    """

    if samples_per_source < 1:
        raise ValueError("samples_per_source must be at least 1.")

    if sources_per_class < 1:
        raise ValueError("sources_per_class must be at least 1.")

    if image_size < 64:
        raise ValueError("image_size must be at least 64.")

    rng = np.random.default_rng(seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = []

    for class_label in SHAPE_CLASSES:

        class_dir = output_dir / class_label
        class_dir.mkdir(parents=True, exist_ok=True)

        for source_index in range(sources_per_class):

            source_shape_id = (
                f"{class_label}_source_{source_index:02d}"
            )

            base_mask = create_base_shape(
                class_label,
                image_size,
                rng,
            )

            for sample_index in range(samples_per_source):

                shape_id = (
                    f"{source_shape_id}_sample_{sample_index:02d}"
                )

                if sample_index == 0:
                    transformed = base_mask.copy()

                    transform_info = {
                        "rotation_deg": 0.0,
                        "scale": 1.0,
                        "translation_x": 0,
                        "translation_y": 0,
                        "noise_level": 0.0,
                        "boundary_change": "none",
                    }

                    transformation = "original"

                else:
                    transformed, transform_info = (
                        apply_transformations(
                            base_mask,
                            rng,
                            image_size,
                        )
                    )

                    transformation = "transformed"

                image_path = class_dir / f"{shape_id}.png"

                success = cv2.imwrite(
                    str(image_path),
                    transformed,
                )

                if not success:
                    raise IOError(
                        f"Could not save image: {image_path}"
                    )

                metadata.append({
                    "shape_id": shape_id,
                    "class_label": class_label,
                    "source_shape_id": source_shape_id,
                    "image_path": image_path.as_posix(),
                    "transformation": transformation,
                    **transform_info,
                })

    # Save dataset metadata
    csv_path = output_dir / "metadata.csv"

    fieldnames = list(metadata[0].keys())

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata)

    print(f"Dataset generated successfully: {len(metadata)} images")
    print(f"Metadata saved to: {csv_path}")

    return metadata
