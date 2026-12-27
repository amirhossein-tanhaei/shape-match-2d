
"""
Tests for the Hu Moments Descriptor module.

This test suite verifies:
1. Correct extraction of seven raw Hu moments.
2. Correct output structure and data types.
3. Preservation of the input shape ID.
4. Handling of invalid shape IDs and contours.
5. Rejection of contours with zero area.
"""

import cv2
import numpy as np
import pytest

from src.features.hu_descriptors import extract_hu_moments


@pytest.fixture
def sample_contour():
    """
    Create an L-shaped object and extract its contour.

    Returns
    -------
    numpy.ndarray
        A valid contour in OpenCV format.
    """
    binary_mask = np.zeros((200, 200), dtype=np.uint8)

    cv2.rectangle(binary_mask, (40, 40), (80, 160), 255, -1)
    cv2.rectangle(binary_mask, (40, 120), (150, 160), 255, -1)

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    assert contours, "No contour was extracted from the test image."

    return max(contours, key=cv2.contourArea)


def test_hu_moments_extraction(sample_contour):
    """Test successful extraction of seven raw Hu moments."""

    result = extract_hu_moments("shape_001", sample_contour)

    assert result["shape_id"] == "shape_001"
    assert len(result["hu_moments"]) == 7


def test_output_dictionary_keys(sample_contour):
    """Test that the output contains exactly the expected keys."""

    result = extract_hu_moments("shape_001", sample_contour)

    assert set(result.keys()) == {"shape_id", "hu_moments"}


def test_hu_moments_data_types(sample_contour):
    """Test that all Hu moments are Python float values."""

    result = extract_hu_moments("shape_001", sample_contour)

    for value in result["hu_moments"]:
        assert isinstance(value, float)


def test_hu_moments_are_finite(sample_contour):
    """Test that all extracted Hu moments are finite numbers."""

    result = extract_hu_moments("shape_001", sample_contour)

    assert np.all(np.isfinite(result["hu_moments"]))


def test_shape_id_is_preserved(sample_contour):
    """Test that the input shape ID is returned unchanged."""

    shape_id = "custom_shape_123"

    result = extract_hu_moments(shape_id, sample_contour)

    assert result["shape_id"] == shape_id


@pytest.mark.parametrize("shape_id", ["", "   ", None, 123])
def test_invalid_shape_id(sample_contour, shape_id):
    """Test rejection of empty or non-string shape IDs."""

    with pytest.raises(ValueError):
        extract_hu_moments(shape_id, sample_contour)


def test_contour_must_be_numpy_array():
    """Test rejection of contours that are not NumPy arrays."""

    with pytest.raises(TypeError):
        extract_hu_moments("shape_001", [(0, 0), (1, 1), (2, 2)])


def test_empty_contour():
    """Test rejection of an empty contour."""

    empty_contour = np.array([], dtype=np.int32)

    with pytest.raises(ValueError):
        extract_hu_moments("shape_001", empty_contour)


def test_invalid_contour_shape():
    """Test rejection of contours with unsupported dimensions."""

    invalid_contour = np.zeros((5, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        extract_hu_moments("shape_001", invalid_contour)


def test_contour_with_insufficient_points():
    """Test rejection of contours containing fewer than three points."""

    short_contour = np.array(
        [[0, 0], [10, 10]],
        dtype=np.float32
    )

    with pytest.raises(ValueError):
        extract_hu_moments("shape_001", short_contour)


def test_contour_with_non_numeric_values():
    """Test rejection of contours containing non-numeric values."""

    invalid_contour = np.array(
        [["a", "b"], ["c", "d"], ["e", "f"]]
    )

    with pytest.raises(ValueError):
        extract_hu_moments("shape_001", invalid_contour)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_contour_with_non_finite_values(invalid_value):
    """Test rejection of contours containing NaN or infinity."""

    invalid_contour = np.array(
        [[0, 0], [10, 0], [10, 10], [0, 10]],
        dtype=np.float32
    )

    invalid_contour[0, 0] = invalid_value

    with pytest.raises(ValueError):
        extract_hu_moments("shape_001", invalid_contour)


def test_zero_area_contour():
    """Test rejection of contours with zero geometric area."""

    zero_area_contour = np.array(
        [[0, 0], [10, 10], [20, 20]],
        dtype=np.float32
    )

    with pytest.raises(ValueError, match="zero area"):
        extract_hu_moments("shape_001", zero_area_contour)
