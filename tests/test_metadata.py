
def test_metadata_required_columns(metadata):
    """Check that all required metadata columns exist."""

    required_columns = {
        "shape_id",
        "class_label",
        "source_shape_id",
        "image_path",
        "transformation",
        "rotation_deg",
        "scale",
        "translation_x",
        "translation_y",
        "noise_level",
    }

    assert required_columns.issubset(metadata.columns)


def test_metadata_unique_shape_ids(metadata):
    """Every generated shape must have a unique ID."""

    assert metadata["shape_id"].is_unique


def test_metadata_class_distribution(metadata):
    """Every class must contain exactly 18 samples."""

    expected_classes = {
        "circle",
        "triangle",
        "square",
        "rectangle",
        "star",
        "ellipse",
        "polygon",
    }

    assert set(metadata["class_label"]) == expected_classes

    samples_per_class = metadata.groupby("class_label").size()

    assert (samples_per_class == 18).all()


def test_metadata_samples_per_source(metadata):
    """Every source shape must have exactly 6 samples."""

    samples_per_source = metadata.groupby("source_shape_id").size()

    assert len(samples_per_source) == 21
    assert (samples_per_source == 6).all()


def test_metadata_source_class_consistency(metadata):
    """Every source shape must belong to exactly one class."""

    classes_per_source = (
        metadata.groupby("source_shape_id")["class_label"].nunique()
    )

    assert (classes_per_source == 1).all()


def test_metadata_original_samples(metadata):
    """Every source shape must have exactly one original sample."""

    original_samples = metadata[
        metadata["transformation"] == "original"
    ]

    original_counts = (
        original_samples.groupby("source_shape_id").size()
    )

    all_sources = set(metadata["source_shape_id"])
    original_sources = set(original_counts.index)

    assert original_sources == all_sources
    assert (original_counts == 1).all()
