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


def make_mask():
    return np.zeros((100, 100), dtype=np.uint8)


def test_rectangle_features():
    result = extract_geometric_features(
        make_rectangle(), make_mask()
    )

    features = result["geometric_features"]

    assert features["area_px2"] == pytest.approx(200.0)
    assert features["perimeter_px"] == pytest.approx(60.0)
    assert features["centroid_x_px"] == pytest.approx(20.0)
    assert features["centroid_y_px"] == pytest.approx(15.0)
    assert features["solidity"] == pytest.approx(1.0)
    assert features["aspect_ratio"] == pytest.approx(21 / 11)


def test_structured_output():
    result = extract_geometric_features(
        make_rectangle(), make_mask()
    )

    assert set(result.keys()) == {
        "shape_id",
        "contour",
        "geometric_features"
    }

    assert isinstance(result["shape_id"], str)
    assert result["shape_id"].startswith("shape_")
    assert isinstance(result["contour"], np.ndarray)


def test_custom_shape_id():
    result = extract_geometric_features(
        make_rectangle(), make_mask(), shape_id="shape_001"
    )

    assert result["shape_id"] == "shape_001"


def test_unique_shape_ids():
    first = extract_geometric_features(
        make_rectangle(), make_mask()
    )

    second = extract_geometric_features(
        make_rectangle(), make_mask()
    )

    assert first["shape_id"] != second["shape_id"]


def test_feature_keys():
    result = extract_geometric_features(
        make_rectangle(), make_mask()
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

    features = result["geometric_features"]

    assert set(features.keys()) == expected_keys
    assert len(features) == 11


def test_feature_values_are_valid():
    result = extract_geometric_features(
        make_rectangle(), make_mask()
    )

    features = result["geometric_features"]

    for value in features.values():
        assert np.isfinite(value)

    assert 0 <= features["circularity"] <= 1
    assert 0 <= features["solidity"] <= 1
    assert 0 <= features["extent"] <= 1
    assert 0 <= features["eccentricity"] <= 1


def test_invalid_contour():
    invalid_contour = np.array([
        [[10, 10]],
        [[20, 20]]
    ], dtype=np.int32)

    with pytest.raises(ValueError):
        extract_geometric_features(invalid_contour, make_mask())


def test_invalid_mask():
    invalid_mask = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_geometric_features(make_rectangle(), invalid_mask)


def test_empty_mask():
    invalid_mask = np.zeros((0, 0), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_geometric_features(make_rectangle(), invalid_mask)


def test_invalid_shape_id():
    with pytest.raises(ValueError):
        extract_geometric_features(
            make_rectangle(), make_mask(), shape_id=""
        )


# Additional validation tests


def test_contour_outside_image():
    invalid_contour = np.array([
        [[10, 10]],
        [[120, 10]],
        [[120, 30]],
        [[10, 30]]
    ], dtype=np.int32)

    with pytest.raises(ValueError):
        extract_geometric_features(invalid_contour, make_mask())


def test_contour_with_nan():
    invalid_contour = np.array([
        [[10.0, 10.0]],
        [[30.0, 10.0]],
        [[30.0, np.nan]],
        [[10.0, 20.0]]
    ], dtype=np.float64)

    with pytest.raises(ValueError):
        extract_geometric_features(invalid_contour, make_mask())


def test_contour_with_infinity():
    invalid_contour = np.array([
        [[10.0, 10.0]],
        [[30.0, 10.0]],
        [[np.inf, 20.0]],
        [[10.0, 20.0]]
    ], dtype=np.float64)

    with pytest.raises(ValueError):
        extract_geometric_features(invalid_contour, make_mask())


def test_mask_with_invalid_values():
    invalid_mask = make_mask()
    invalid_mask[0, 0] = 100

    with pytest.raises(ValueError):
        extract_geometric_features(make_rectangle(), invalid_mask)


def test_zero_area_contour():
    invalid_contour = np.array([
        [[10, 10]],
        [[20, 20]],
        [[30, 30]],
        [[40, 40]]
    ], dtype=np.int32)

    with pytest.raises(ValueError):
        extract_geometric_features(invalid_contour, make_mask())


def test_returned_contour_is_independent():
    original_contour = make_rectangle()

    result = extract_geometric_features(
        original_contour, make_mask()
    )

    result["contour"][0, 0, 0] = 99

    assert original_contour[0, 0, 0] == 10
