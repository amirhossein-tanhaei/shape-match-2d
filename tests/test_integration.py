"""تست یکپارچه‌ی کل خط لوله (ماژول‌های ۱ تا ۶)."""

import cv2
import numpy as np
import pytest

import main


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    return main.load_reference(tmp_path_factory.mktemp("integration_data"))


def test_data_contract(reference):
    analysis = next(iter(reference[1].values()))
    assert analysis["gray_image"].dtype == np.uint8
    assert set(np.unique(analysis["binary_mask"])) <= {0, 255}
    assert analysis["normalized_contour"].shape == (256, 2)
    assert "area_px2" in analysis["geometric_features"]
    assert "hu_log_7" in analysis["hu_features"]


def test_ranking_is_sorted_and_excludes_query(reference):
    database = main.vectors(reference[1], "combined")
    query_id = next(iter(database))
    ranked = main.rank_similar_shapes(
        database[query_id], database, k=5, exclude_ids={query_id})
    distances = [r["distance"] for r in ranked]
    assert len(ranked) == 5
    assert distances == sorted(distances)
    assert query_id not in [r["shape_id"] for r in ranked]


def test_invalid_metric_is_rejected():
    with pytest.raises(ValueError):
        main.rank_similar_shapes(np.zeros(2), {"a": np.zeros(2)}, metric="cosine")


def test_blank_image_is_rejected():
    with pytest.raises(ValueError):
        main.analyze_image(np.zeros((64, 64, 3), np.uint8))


def test_end_to_end(tmp_path):
    image = np.zeros((256, 256, 3), np.uint8)
    cv2.circle(image, (128, 128), 60, (255, 255, 255), -1)
    path = tmp_path / "my_circle.png"
    cv2.imwrite(str(path), image)

    code = main.main(["--image", str(path), "--data", str(tmp_path / "data"),
                      "--output", str(tmp_path / "out"), "--no-eval"])

    assert code == 0
    assert (tmp_path / "out" / "dashboard.png").is_file()


def test_missing_image_returns_error(tmp_path):
    code = main.main(["--image", str(tmp_path / "none.png"),
                      "--data", str(tmp_path / "data"),
                      "--output", str(tmp_path / "out"), "--no-eval"])
    assert code == 1
