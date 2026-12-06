
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


def _get_metadata(metadata):
    """Convert metadata into a dictionary indexed by shape_id."""

    if hasattr(metadata, "to_dict"):
        records = metadata.to_dict("records")
    else:
        records = metadata

    return {
        item["shape_id"]: item
        for item in records
    }


def _load_image(image):
    """Load an image from a path or accept an existing image array."""

    if isinstance(image, (str, Path)):
        loaded = cv2.imread(str(image))

        if loaded is None:
            raise ValueError(f"Could not load image: {image}")

        return cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB)

    if image is None:
        raise ValueError("Image cannot be None.")

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _prepare_results(ranked_results):
    """Normalize retrieval results into dictionaries."""

    results = []

    for item in ranked_results:

        if isinstance(item, str):
            results.append({
                "shape_id": item,
                "distance": None,
            })
        else:
            results.append({
                "shape_id": item["shape_id"],
                "distance": item.get("distance"),
            })

    return results


def plot_dataset_samples(
    metadata,
    samples_per_class=3,
    figsize=(12, 12),
    show=True,
):
    """Display samples from each dataset class."""

    if samples_per_class < 1:
        raise ValueError("samples_per_class must be positive.")

    metadata_by_id = _get_metadata(metadata)

    classes = sorted(set(
        item["class_label"]
        for item in metadata_by_id.values()
    ))

    rows = len(classes)
    cols = samples_per_class

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=figsize,
        squeeze=False,
    )

    for row, class_name in enumerate(classes):

        samples = [
            item
            for item in metadata_by_id.values()
            if item["class_label"] == class_name
        ][:samples_per_class]

        for col in range(cols):

            ax = axes[row, col]
            ax.axis("off")

            if col >= len(samples):
                continue

            sample = samples[col]
            image = _load_image(sample["image_path"])

            ax.imshow(image)
            ax.set_title(
                f"{class_name}\n{sample['transformation']}",
                fontsize=9,
            )

    fig.suptitle("Generated Dataset Samples", fontsize=15)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, axes


def plot_shape_analysis(
    image_bgr,
    binary_mask,
    contour=None,
    geometric_features=None,
    hu_features=None,
    show=True,
):
    """
    Display original image, binary mask, contour and extracted features.
    """

    original = _load_image(image_bgr)

    if binary_mask is None:
        raise ValueError("binary_mask cannot be None.")

    if binary_mask.ndim != 2:
        raise ValueError("binary_mask must be a grayscale image.")

    mask = binary_mask.copy()

    if contour is not None:

        contour = np.asarray(contour, dtype=np.int32)

        if contour.size == 0:
            contour = None

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
    )

    # Original image
    axes[0].imshow(original)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Binary mask
    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Binary Mask")
    axes[1].axis("off")

    # Contour overlay
    contour_image = original.copy()

    if contour is not None:
        cv2.drawContours(
            contour_image,
            [contour],
            -1,
            (255, 0, 0),
            2,
        )

    axes[2].imshow(contour_image)
    axes[2].set_title("Extracted Contour")
    axes[2].axis("off")

    feature_data = {}

    if geometric_features:
        feature_data.update(geometric_features)

    if hu_features:
        feature_data.update(hu_features)

    if feature_data:

        feature_text = "\n".join(
            f"{key}: {value:.5g}"
            if isinstance(value, (int, float, np.number))
            else f"{key}: {value}"
            for key, value in feature_data.items()
        )

        fig.text(
            0.5,
            0.01,
            feature_text,
            ha="center",
            fontsize=8,
        )

        fig.subplots_adjust(bottom=0.25)

    fig.suptitle("Shape Analysis", fontsize=15)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, axes


def plot_retrieval_results(
    query_image,
    ranked_results,
    metadata,
    top_k=5,
    figsize=None,
    show=True,
):
    """
    Display the query image and its top-K retrieved results.

    ranked_results:
        [
            {"shape_id": "...", "distance": 0.12},
            ...
        ]
    """

    if top_k < 1:
        raise ValueError("top_k must be positive.")

    metadata_by_id = _get_metadata(metadata)

    query = _load_image(query_image)

    results = _prepare_results(ranked_results)[:top_k]

    if figsize is None:
        figsize = (3 * (len(results) + 1), 4)

    fig, axes = plt.subplots(
        1,
        len(results) + 1,
        figsize=figsize,
        squeeze=False,
    )

    axes = axes[0]

    axes[0].imshow(query)
    axes[0].set_title("Query Image")
    axes[0].axis("off")

    for index, result in enumerate(results, start=1):

        shape_id = result["shape_id"]

        if shape_id not in metadata_by_id:
            axes[index].set_title("Unknown Shape")
            axes[index].axis("off")
            continue

        sample = metadata_by_id[shape_id]
        retrieved_image = _load_image(sample["image_path"])

        axes[index].imshow(retrieved_image)

        distance = result["distance"]

        title = f"Rank {index}\n{sample['class_label']}"

        if distance is not None:
            title += f"\nDistance: {distance:.4f}"

        axes[index].set_title(title)
        axes[index].axis("off")

    fig.suptitle("Shape Retrieval Results", fontsize=15)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, axes


def plot_metrics(metrics, show=True):
    """Display Precision@K, Recall@K and mAP."""

    required = [
        "precision_at_k",
        "recall_at_k",
        "mAP",
    ]

    missing = [
        key for key in required
        if key not in metrics
    ]

    if missing:
        raise ValueError(f"Missing metrics: {missing}")

    names = [
        "Precision@K",
        "Recall@K",
        "mAP",
    ]

    values = [
        metrics["precision_at_k"],
        metrics["recall_at_k"],
        metrics["mAP"],
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(names, values)

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval Evaluation Metrics")
    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
        )

    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax


def plot_robustness(results, show=True):
    """
    Plot retrieval performance under different transformations.

    results format:
        {
            "original": 0.95,
            "rotation": 0.90,
            "scaling": 0.88,
            "noise": 0.75
        }
    """

    if not results:
        raise ValueError("Robustness results cannot be empty.")

    names = list(results.keys())
    values = list(results.values())

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(names, values)

    ax.set_ylim(0, 1)
    ax.set_ylabel("Retrieval Score")
    ax.set_title("Robustness Evaluation")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
        )

    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax
