
import time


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


def _get_shape_id(result):
    """Accept either a shape ID string or a retrieval result dictionary."""

    if isinstance(result, str):
        return result

    return result["shape_id"]


def _is_relevant(query, candidate, relevance):
    """Check whether a retrieved sample is relevant."""

    if relevance == "class":
        return query["class_label"] == candidate["class_label"]

    if relevance == "instance":
        return (
            query["source_shape_id"]
            == candidate["source_shape_id"]
        )

    raise ValueError(
        "relevance must be 'class' or 'instance'."
    )


def evaluate_retrieval(
    query_shape_id,
    ranked_results,
    metadata,
    k=5,
    relevance="class",
):
    """
    Evaluate one retrieval query.

    Parameters:
        query_shape_id: ID of the query image.
        ranked_results: Ranked list of retrieved shape IDs or dictionaries.
        metadata: Dataset metadata (list of dictionaries or DataFrame).
        k: Number of top results to evaluate.
        relevance: 'class' or 'instance'.

    Returns:
        Dictionary containing Precision@K, Recall@K and AP.
    """

    if k < 1:
        raise ValueError("k must be at least 1.")

    metadata_by_id = _get_metadata(metadata)

    if query_shape_id not in metadata_by_id:
        raise ValueError("Query shape ID not found in metadata.")

    query = metadata_by_id[query_shape_id]

    # Exclude the query itself and remove duplicate results.
    retrieved_ids = []
    seen = {query_shape_id}

    for result in ranked_results:
        shape_id = _get_shape_id(result)

        if shape_id in seen:
            continue

        if shape_id not in metadata_by_id:
            continue

        seen.add(shape_id)
        retrieved_ids.append(shape_id)

    top_results = retrieved_ids[:k]

    relevant_flags = [
        _is_relevant(
            query,
            metadata_by_id[shape_id],
            relevance,
        )
        for shape_id in top_results
    ]

    relevant_count = sum(
        1
        for shape_id, item in metadata_by_id.items()
        if shape_id != query_shape_id
        and _is_relevant(query, item, relevance)
    )

    retrieved_relevant = sum(relevant_flags)

    precision = retrieved_relevant / k

    recall = (
        retrieved_relevant / relevant_count
        if relevant_count > 0 else 0.0
    )

    # Average Precision
    average_precision = 0.0
    hits = 0

    for rank, is_relevant in enumerate(relevant_flags, start=1):

        if is_relevant:
            hits += 1
            average_precision += hits / rank

    # AP@K: normalize by the best achievable number of hits in the top K.
    if relevant_count > 0:
        average_precision /= min(k, relevant_count)

    return {
        "query_shape_id": query_shape_id,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "average_precision": average_precision,
        "relevant_count": relevant_count,
        "retrieved_relevant": retrieved_relevant,
        "k": k,
        "relevance": relevance,
    }


def evaluate_multiple_queries(
    query_results,
    metadata,
    k=5,
    relevance="class",
):
    """
    Evaluate multiple queries and calculate mAP.

    query_results format:
    {
        "query_shape_id": [
            {"shape_id": "result_1", "distance": 0.1},
            {"shape_id": "result_2", "distance": 0.2}
        ]
    }
    """

    if not query_results:
        raise ValueError("query_results cannot be empty.")

    all_metrics = []

    for query_id, ranked_results in query_results.items():

        metrics = evaluate_retrieval(
            query_shape_id=query_id,
            ranked_results=ranked_results,
            metadata=metadata,
            k=k,
            relevance=relevance,
        )

        all_metrics.append(metrics)

    map_score = sum(
        item["average_precision"]
        for item in all_metrics
    ) / len(all_metrics)

    mean_precision = sum(
        item["precision_at_k"]
        for item in all_metrics
    ) / len(all_metrics)

    mean_recall = sum(
        item["recall_at_k"]
        for item in all_metrics
    ) / len(all_metrics)

    return {
        "precision_at_k": mean_precision,
        "recall_at_k": mean_recall,
        "mAP": map_score,
        "k": k,
        "relevance": relevance,
        "query_count": len(all_metrics),
        "individual_results": all_metrics,
    }


def measure_execution_time(function, *args, **kwargs):
    """
    Measure function execution time in milliseconds.

    Returns:
        result, execution_time_ms
    """

    start_time = time.perf_counter()

    result = function(*args, **kwargs)

    end_time = time.perf_counter()

    execution_time_ms = (
        end_time - start_time
    ) * 1000

    return result, execution_time_ms
