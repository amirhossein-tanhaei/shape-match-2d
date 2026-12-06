
import cv2

from src.visualization.plots import (
    plot_dataset_samples,
    plot_shape_analysis,
    plot_retrieval_results,
    plot_metrics,
    plot_robustness,
)

from src.evaluation.metrics import evaluate_multiple_queries


def test_dataset_visualization(metadata):
    """Check dataset sample visualization."""

    plot_dataset_samples(
        metadata,
        samples_per_class=3,
        show=False,
    )


def test_shape_analysis_visualization(metadata):
    """Check shape analysis visualization."""

    query = metadata.iloc[0]

    image_bgr = cv2.imread(query["image_path"])

    assert image_bgr is not None

    gray = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2GRAY,
    )

    _, binary_mask = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY,
    )

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    assert len(contours) > 0

    contour = max(contours, key=cv2.contourArea)

    plot_shape_analysis(
        image_bgr=image_bgr,
        binary_mask=binary_mask,
        contour=contour,
        geometric_features={
            "area_px2": cv2.contourArea(contour),
            "perimeter_px": cv2.arcLength(contour, True),
        },
        show=False,
    )


def test_retrieval_visualization(metadata):
    """Check retrieval result visualization."""

    query = metadata.iloc[0]

    same_class = metadata[
        (metadata["class_label"] == query["class_label"])
        & (metadata["shape_id"] != query["shape_id"])
    ]

    ranked_results = [
        {
            "shape_id": row["shape_id"],
            "distance": index * 0.05,
        }
        for index, (_, row) in enumerate(
            same_class.head(5).iterrows(),
            start=1,
        )
    ]

    plot_retrieval_results(
        query_image=query["image_path"],
        ranked_results=ranked_results,
        metadata=metadata,
        top_k=5,
        show=False,
    )


def test_metrics_visualization(metadata):
    """Check evaluation metrics visualization."""

    query_results = {}

    for class_name in metadata["class_label"].unique():

        query_row = metadata[
            metadata["class_label"] == class_name
        ].iloc[0]

        query_id = query_row["shape_id"]

        candidates = metadata[
            (metadata["class_label"] == class_name)
            & (metadata["shape_id"] != query_id)
        ]

        query_results[query_id] = [
            {"shape_id": shape_id}
            for shape_id in candidates["shape_id"].tolist()
        ]

    metrics = evaluate_multiple_queries(
        query_results,
        metadata,
        k=5,
        relevance="class",
    )

    plot_metrics(
        metrics,
        show=False,
    )


def test_robustness_visualization():
    """Check robustness plot generation."""

    # Illustrative values for testing the plotting function only.
    # These are not actual retrieval evaluation results.

    robustness_results = {
        "Original": 1.0,
        "Rotation": 0.90,
        "Scaling": 0.85,
        "Noise": 0.75,
    }

    plot_robustness(
        robustness_results,
        show=False,
    )
