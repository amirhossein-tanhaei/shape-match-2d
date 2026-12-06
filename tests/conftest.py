
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.evaluation.dataset import generate_dataset


@pytest.fixture(scope="session")
def generated_dataset(tmp_path_factory):
    """Generate one temporary dataset for the test session."""

    output_dir = tmp_path_factory.mktemp("shape_dataset")

    dataset = generate_dataset(
        output_dir=str(output_dir),
        samples_per_source=6,
        sources_per_class=3,
        image_size=256,
        seed=42,
    )

    return dataset


@pytest.fixture(scope="session")
def metadata(generated_dataset):
    """Load metadata from the generated dataset."""

    return pd.DataFrame(generated_dataset)


@pytest.fixture(autouse=True)
def close_matplotlib_figures():
    """Close figures after each test to avoid memory accumulation."""

    yield

    plt.close("all")
