
from src.evaluation.metrics import (
    evaluate_retrieval,
    evaluate_multiple_queries,
    measure_execution_time,
)


def test_single_query_evaluation(metadata):
    """Check evaluation metrics for a single query."""

    query = metadata.iloc[0]

    query_id = query["shape_id"]
    query_class = query["class_label"]

    same_class = metadata[
        (metadata["class_label"] == query_class)
        & (metadata["shape_id"] != query_id)
    ]

    ranked_results = same_class["shape_id"].tolist()[:5]

    result = evaluate_retrieval(
        query_shape_id=query_id,
        ranked_results=ranked_results,
        metadata=metadata,
        k=5,
        relevance="class",
    )

    assert result["precision_at_k"] == 1.0
    assert result["recall_at_k"] > 0
    assert 0 <= result["recall_at_k"] <= 1


def test_multiple_queries_evaluation(metadata):
    """Check evaluation metrics across multiple queries."""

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

    summary = evaluate_multiple_queries(
        query_results,
        metadata,
        k=5,
        relevance="class",
    )

    assert summary["precision_at_k"] == 1.0

    assert 0 <= summary["recall_at_k"] <= 1
    assert summary["recall_at_k"] > 0

    assert 0 <= summary["mAP"] <= 1


def test_execution_time_measurement():
    """Check that execution time measurement works correctly."""

    def sample_operation():
        return sum(range(10000))

    result, elapsed_ms = measure_execution_time(
        sample_operation
    )

    assert result == sum(range(10000))
    assert elapsed_ms >= 0


def test_perfect_ranking_has_average_precision_one(metadata):
    """A perfect top-K ranking must score 1.0 even if more items are relevant."""

    query = metadata.iloc[0]
    ranked = metadata[
        (metadata["class_label"] == query["class_label"])
        & (metadata["shape_id"] != query["shape_id"])
    ]["shape_id"].tolist()

    result = evaluate_retrieval(query["shape_id"], ranked, metadata, k=5)

    assert result["average_precision"] == 1.0
