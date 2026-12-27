"""تست رابط تصویر چندشکلی."""

import numpy as np
import pytest

import demo


@pytest.fixture(scope="module")
def model():
    return demo.train_classifier()


def test_all_shapes_in_sample_are_found(model):
    image, truth = demo.make_sample_image()
    detections = demo.detect_shapes(image, model)
    assert len(detections) == len(truth)
    assert demo.draw_detections(image, detections).shape[1] == image.shape[1]


def test_blank_image_has_no_shapes(model):
    blank = np.full((100, 100, 3), 255, np.uint8)
    assert demo.detect_shapes(blank, model) == []


def test_command_line_saves_result(tmp_path):
    output = tmp_path / "result.png"
    assert demo.main(["--sample", "-o", str(output)]) == 0
    assert output.is_file()
