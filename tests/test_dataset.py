
from pathlib import Path

import pandas as pd

from src.evaluation.dataset import generate_dataset


def test_dataset_generation(tmp_path):
    """Check the number of generated samples and their classes."""

    output_dir = tmp_path / "generated"

    dataset = generate_dataset(
        output_dir=str(output_dir),
        samples_per_source=6,
        sources_per_class=3,
        image_size=256,
        seed=42,
    )

    assert len(dataset) == 126

    expected_classes = {
        "circle",
        "triangle",
        "square",
        "rectangle",
        "star",
        "ellipse",
        "polygon",
    }

    actual_classes = {
        item["class_label"] for item in dataset
    }

    assert actual_classes == expected_classes


def test_dataset_unique_ids(tmp_path):
    """Check that every generated shape has a unique ID."""

    dataset = generate_dataset(
        output_dir=str(tmp_path / "generated"),
        seed=42,
    )

    shape_ids = [
        item["shape_id"] for item in dataset
    ]

    assert len(shape_ids) == len(set(shape_ids))


def test_generated_images_exist(tmp_path):
    """Check that generated image files actually exist."""

    dataset = generate_dataset(
        output_dir=str(tmp_path / "generated"),
        seed=42,
    )

    for item in dataset:
        assert Path(item["image_path"]).is_file()


def test_dataset_reproducibility(tmp_path):
    """Check that the same seed generates the same metadata."""

    first = generate_dataset(
        output_dir=str(tmp_path / "first"),
        seed=42,
    )

    second = generate_dataset(
        output_dir=str(tmp_path / "second"),
        seed=42,
    )

    first_df = pd.DataFrame(first)
    second_df = pd.DataFrame(second)

    pd.testing.assert_frame_equal(
        first_df.drop(columns=["image_path"]),
        second_df.drop(columns=["image_path"]),
    )


def test_recorded_noise_matches_applied_noise(tmp_path):
    """Noise is only applied above 0.005, so smaller levels must be recorded as 0."""

    dataset = generate_dataset(output_dir=str(tmp_path / "generated"), seed=42)

    for item in dataset:
        assert item["noise_level"] == 0 or item["noise_level"] >= 0.005
        assert item["boundary_change"] in {"none", "dilate", "erode"}
