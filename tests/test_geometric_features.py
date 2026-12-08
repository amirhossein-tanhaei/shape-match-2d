
import numpy as np
import pytest

from src.features.geometric_features import extract_geometric_features


def make_rectangle():
    return np.array([
        [[10, 10]],
        [[30, 10]],
        [[30, 20]],
        [[10, 20]]
    ], dtype=np.int32)


def test_rectangle_features():
    binary_mask = np.zeros((100, 100), dtype=np.uint8)
    contour = make_rectangle()

    features = extract_geometric_features(contour, binary_mask)

    assert features["area_px2"] == pytest.approx(200.0)
    assert features["perimeter_px"] == pytest.approx(60.0)
    assert features["centroid_x_px"] == pytest.approx(20.0)
    assert features["centroid_y_px"] == pytest.approx(15.0)
    assert features["solidity"] == pytest.approx(1.0)
    assert features["aspect_ratio"] == pytest.approx(21 / 11)


def test_feature_keys():
    binary_mask = np.zeros((100, 100), dtype=np.uint8)
    features = extract_geometric_features(
        make_rectangle(), binary_mask
    )

    expected_keys = {
        "area_px2",
        "perimeter_px",
        "centroid_x_px",
        "centroid_y_px",
        "bounding_box_width_px",
        "bounding_box_height_px",
        "aspect_ratio",
        "circularity",
        "solidity",
        "extent",
        "eccentricity"
    }

    assert set(features.keys()) == expected_keys
    assert len(features) == 11


def test_feature_values_are_valid():
    binary_mask = np.zeros((100, 100), dtype=np.uint8)
    features = extract_geometric_features(
        make_rectangle(), binary_mask
    )

    for value in features.values():
        assert np.isfinite(value)

    assert 0 <= features["circularity"] <= 1
    assert 0 <= features["solidity"] <= 1
    assert 0 <= features["extent"] <= 1
    assert 0 <= features["eccentricity"] <= 1


def test_invalid_contour():
    binary_mask = np.zeros((100, 100), dtype=np.uint8)

    contour = np.array([
        [[10, 10]],
        [[20, 20]]
    ], dtype=np.int32)

    with pytest.raises(ValueError):
        extract_geometric_features(contour, binary_mask)


def test_invalid_mask():
    binary_mask = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_geometric_features(
            make_rectangle(), binary_mask
        )


def test_empty_mask():
    binary_mask = np.zeros((0, 0), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_geometric_features(
            make_rectangle(), binary_mask
        )
