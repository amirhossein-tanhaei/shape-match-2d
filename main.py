"""ShapeMatch 2D - اجرای یکپارچه‌ی ماژول‌های ۱ تا ۶.

فایل‌های اعضا فقط import می‌شوند و هیچ‌کدام تغییر نمی‌کنند.

    python main.py                          # تحلیل یک نمونه + ارزیابی کامل
    python main.py --image path/to.png      # تحلیل و بازیابی برای یک تصویر
    python main.py --image path.png --show --no-eval
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

if "--show" not in sys.argv:
    matplotlib.use("Agg")  # باید قبل از import شدن pyplot باشد
import matplotlib.pyplot as plt

from hu_preprocessing import signed_log_hu                        # عضو ۵
from knn_model import (FEATURE_COLUMNS, build_knn_model,          # عضو ۵
                       load_dataset, predict_shape)
from src.evaluation.dataset import generate_dataset               # عضو ۶
from src.evaluation.metrics import (evaluate_multiple_queries,    # عضو ۶
                                    measure_execution_time)
from src.features.geometric_features import extract_geometric_features  # عضو ۳
from src.features.hu_descriptors import extract_hu_moments        # عضو ۴
from src.preprocessing.image_preprocessor import (convert_to_grayscale,  # عضو ۱
                                                  load_image, preprocess_image)
from src.shape.contour import (extract_contours, normalize_contour,      # عضو ۲
                               resample_contour)
from src.visualization.plots import (plot_dataset_samples,        # عضو ۶
                                     plot_metrics,
                                     plot_retrieval_results,
                                     plot_robustness, plot_shape_analysis)

ROOT = Path(__file__).resolve().parent
NUM_POINTS = 256  # قرارداد تیم (پیش‌فرض contour.py برابر ۱۰۰ است)

# مقدارهای Hu بسیار کوچک‌تر از این آستانه نویز عددی‌اند.
# آستانه روی داده‌هایی با seedهای 7 و 123 و 2024 انتخاب شده است (نه seed=42).
HU_NOISE_FLOOR = 1e-6

FEATURE_SETS = {
    # پیشنهاد سند پروژه: ویژگی‌های مستقل از اندازه و موقعیت + Hu
    "combined": ["circularity", "solidity", "eccentricity"]
                + [f"hu_log_{i}" for i in range(1, 8)],
    "hu": [f"hu_log_{i}" for i in range(1, 8)],
    "geometric": ["circularity", "solidity", "eccentricity"],
    # فقط برای مقایسه در گزارش: همان ترکیب بدون مهار نویز
    "combined_raw": ["circularity", "solidity", "eccentricity"]
                    + [f"hu_log_{i}" for i in range(1, 8)],
}


# --------------------------------------------------------------------------
# اتصال ماژول‌های ۱ تا ۴
# --------------------------------------------------------------------------
def analyze_image(image_bgr, shape_id="query"):
    """تصویر BGR را از ماژول‌های ۱ تا ۴ عبور می‌دهد."""
    gray_image = convert_to_grayscale(image_bgr)
    binary_mask = preprocess_image(image_bgr)

    contours = extract_contours(binary_mask)
    if not contours:
        raise ValueError("No object contour was found in the image.")
    # extract_main_contour در contour.py وجود ندارد؛ بزرگ‌ترین کانتور انتخاب می‌شود
    contour = max(contours, key=cv2.contourArea)

    geometric = extract_geometric_features(contour, binary_mask, shape_id)
    raw_hu = extract_hu_moments(shape_id, contour)["hu_moments"]

    hu_features = {f"hu_moment_{i}": v for i, v in enumerate(raw_hu, 1)}
    hu_features.update(
        {f"hu_log_{i}": float(v) for i, v in enumerate(signed_log_hu(raw_hu), 1)}
    )

    return {
        "shape_id": shape_id,
        "image_bgr": image_bgr,
        "gray_image": gray_image,
        "binary_mask": binary_mask,
        "contour": contour,
        "normalized_contour": normalize_contour(
            resample_contour(contour, NUM_POINTS)
        ),
        "geometric_features": geometric["geometric_features"],
        "hu_features": hu_features,
    }


# --------------------------------------------------------------------------
# موتور بازیابی
# در ریپو build_feature_vector و rank_similar_shapes وجود ندارد (ماژول ۵ فقط
# طبقه‌بند KNN دارد). تا زمانی که عضو ۵ آن‌ها را اضافه کند از این دو استفاده می‌شود.
# --------------------------------------------------------------------------
def build_feature_vector(geometric_features, hu_features, feature_set="combined"):
    merged = {**geometric_features, **hu_features}
    if feature_set != "combined_raw":
        # تبدیل لگاریتمی علامت‌دار با کف نویز: مقدارهای نزدیک صفر، نزدیک صفر می‌مانند
        for i in range(1, 8):
            raw = hu_features[f"hu_moment_{i}"]
            merged[f"hu_log_{i}"] = float(
                np.sign(raw) * np.log10(1 + abs(raw) / HU_NOISE_FLOOR))
    return np.array([merged[n] for n in FEATURE_SETS[feature_set]], dtype=np.float64)


def rank_similar_shapes(query_features, database_features, k=5,
                        metric="euclidean", exclude_ids=()):
    """database_features: دیکشنری {shape_id: feature_vector}."""
    if metric not in ("euclidean", "manhattan"):
        raise ValueError("metric must be euclidean or manhattan.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    ids = list(database_features)
    matrix = np.stack([database_features[i] for i in ids])

    # مقیاس‌کردن فقط با آمار مجموعه‌ی مرجع
    mean, std = matrix.mean(axis=0), matrix.std(axis=0)
    std[std == 0] = 1.0
    difference = (matrix - mean) / std - (np.asarray(query_features) - mean) / std
    order = 2 if metric == "euclidean" else 1
    distances = np.linalg.norm(difference, ord=order, axis=1)

    ranked = [
        {"shape_id": ids[i], "distance": float(distances[i])}
        for i in np.argsort(distances, kind="stable")
        if ids[i] not in exclude_ids
    ]
    return ranked[:k]


# --------------------------------------------------------------------------
# مجموعه‌ی مرجع و مدل عضو ۵
# --------------------------------------------------------------------------
def load_reference(data_dir):
    csv_path = data_dir / "metadata.csv"
    if not csv_path.is_file():
        generate_dataset(output_dir=data_dir)

    metadata = pd.read_csv(csv_path, encoding="utf-8-sig")
    # مسیرهای داخل CSV ویندوزی و نسبی‌اند؛ مسیر را از نو می‌سازیم
    metadata["image_path"] = [
        str(data_dir / r.class_label / f"{r.shape_id}.png")
        for r in metadata.itertuples()
    ]
    analyses = {
        r.shape_id: analyze_image(load_image(r.image_path), r.shape_id)
        for r in metadata.itertuples()
    }
    return metadata, analyses


def vectors(analyses, feature_set):
    return {
        i: build_feature_vector(a["geometric_features"], a["hu_features"], feature_set)
        for i, a in analyses.items()
    }


def train_classifier():
    """مدل عضو ۵ از روی CSV خودش دوباره آموزش می‌بیند (بدون وابستگی به نسخه‌ی joblib)."""
    data = load_dataset(ROOT / "data" / "shape_features.csv",
                        ROOT / "data" / "dataset_split.csv")
    train = data[data["split"] == "train"]
    model = build_knn_model().fit(
        train[FEATURE_COLUMNS].to_numpy(dtype=np.float64),
        train["label"].astype(str).to_numpy(),
    )
    return model


def classify(model, analysis):
    raw = [analysis["hu_features"][f"hu_moment_{i}"] for i in range(1, 8)]
    return predict_shape(analysis["shape_id"], raw, model)["predicted_label"]


# --------------------------------------------------------------------------
# تحلیل یک تصویر
# --------------------------------------------------------------------------
def save(figure, path, show):
    figure.savefig(path, dpi=150, bbox_inches="tight")
    if not show:
        plt.close(figure)


def plot_dashboard(analysis, ranked, metadata, predicted):
    """ورودی، ماسک، کانتور، ویژگی‌ها و K شکل مشابه در یک تصویر."""
    rows = metadata.set_index("shape_id")
    cols = max(4, len(ranked))
    fig, axes = plt.subplots(2, cols, figsize=(3 * cols, 7), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    original = cv2.cvtColor(analysis["image_bgr"], cv2.COLOR_BGR2RGB)
    overlay = original.copy()
    cv2.drawContours(overlay, [analysis["contour"]], -1, (255, 0, 0), 2)
    axes[0, 0].imshow(original)
    axes[0, 0].set_title("Input")
    axes[0, 1].imshow(analysis["binary_mask"], cmap="gray")
    axes[0, 1].set_title("Binary mask")
    axes[0, 2].imshow(overlay)
    axes[0, 2].set_title("Contour")

    features = analysis["geometric_features"]
    lines = [f"KNN class: {predicted}", ""]
    lines += [f"{k}: {v:.4g}" for k, v in features.items()]
    lines += [f"hu_log_{i}: {analysis['hu_features'][f'hu_log_{i}']:.3g}"
              for i in range(1, 8)]
    axes[0, 3].text(0, 1, "\n".join(lines), va="top", fontsize=8, family="monospace")

    for rank, (ax, item) in enumerate(zip(axes[1], ranked), 1):
        row = rows.loc[item["shape_id"]]
        ax.imshow(cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE), cmap="gray")
        ax.set_title(f"#{rank} {row['class_label']}\nd = {item['distance']:.3f}")

    fig.tight_layout()
    return fig


def run_query(args, image_path, metadata, analyses, model):
    image = load_image(image_path)
    query = analyze_image(image, Path(image_path).stem)

    # تصویر ورودی نباید با خودش مقایسه شود (حتی اگر کپی آن با نام دیگری باشد)
    content = Path(image_path).read_bytes()
    exclude = {r.shape_id for r in metadata.itertuples()
               if Path(r.image_path).read_bytes() == content}

    vector = build_feature_vector(query["geometric_features"],
                                  query["hu_features"], args.features)
    ranked = rank_similar_shapes(vector, vectors(analyses, args.features),
                                 args.k, args.metric, exclude)
    predicted = classify(model, query)

    labels = dict(zip(metadata["shape_id"], metadata["class_label"]))
    print(f"\nQUERY: {image_path}")
    print(f"KNN class (member 5 model): {predicted}")
    for name, value in query["geometric_features"].items():
        print(f"  {name:>24}: {value:.4f}")
    print(f"\nTop {args.k} ({args.features}, {args.metric}):")
    for rank, item in enumerate(ranked, 1):
        print(f"  {rank}. {item['shape_id']:<32} {labels[item['shape_id']]:<10}"
              f" distance={item['distance']:.4f}")

    figure, _ = plot_shape_analysis(
        image_bgr=query["image_bgr"], binary_mask=query["binary_mask"],
        contour=query["contour"], show=False,
    )
    save(figure, args.output / "analysis.png", args.show)
    figure, _ = plot_retrieval_results(image_path, ranked, metadata,
                                       top_k=args.k, show=False)
    save(figure, args.output / "retrieval.png", args.show)
    save(plot_dashboard(query, ranked, metadata, predicted),
         args.output / "dashboard.png", args.show)


# --------------------------------------------------------------------------
# ارزیابی (عضو ۶)
# --------------------------------------------------------------------------
def evaluate(metadata, analyses, feature_set, metric, relevance):
    """Leave-one-out: هر تصویر یک بار query می‌شود."""
    database = vectors(analyses, feature_set)
    results = {
        i: rank_similar_shapes(v, database, len(database), metric, {i})
        for i, v in database.items()
    }
    at_5 = evaluate_multiple_queries(results, metadata, k=5, relevance=relevance)
    # mAP روی کل رتبه‌بندی حساب می‌شود، نه فقط ۵ نتیجه‌ی اول
    full = evaluate_multiple_queries(results, metadata, k=len(database) - 1,
                                     relevance=relevance)
    return {"precision_at_k": at_5["precision_at_k"],
            "recall_at_k": at_5["recall_at_k"], "mAP": full["mAP"]}


def perturb(gray, condition, rng):
    """یک تغییر کنترل‌شده روی تصویر اصلی."""
    size = gray.shape[0]
    center = (size / 2, size / 2)
    matrix = None
    if condition == "rotation":
        matrix = cv2.getRotationMatrix2D(center, float(rng.uniform(20, 340)), 1.0)
    elif condition == "scaling":
        matrix = cv2.getRotationMatrix2D(center, 0, float(rng.choice([0.7, 1.2])))
    elif condition == "translation":
        matrix = np.float32([[1, 0, rng.integers(-20, 21)],
                             [0, 1, rng.integers(-20, 21)]])

    if matrix is not None:
        return cv2.warpAffine(gray, matrix, (size, size), flags=cv2.INTER_NEAREST)

    out = gray.copy()
    if condition == "noise":
        noise = rng.random(out.shape)
        out[noise < 0.01] = 255
        out[noise > 0.99] = 0
    elif condition == "boundary":
        kernel = np.ones((5, 5), np.uint8)
        operation = cv2.dilate if rng.random() < 0.5 else cv2.erode
        out = operation(out, kernel)
    return out


def evaluate_robustness(metadata, analyses, feature_set, metric, seed=42):
    rng = np.random.default_rng(seed)
    database = vectors(analyses, feature_set)
    labels = dict(zip(metadata["shape_id"], metadata["class_label"]))
    originals = metadata[metadata["transformation"] == "original"]
    scores = {}
    for condition in ["original", "rotation", "scaling", "translation",
                      "noise", "boundary"]:
        precisions = []
        for row in originals.itertuples():
            gray = cv2.imread(row.image_path, cv2.IMREAD_GRAYSCALE)
            image = cv2.cvtColor(perturb(gray, condition, rng), cv2.COLOR_GRAY2BGR)
            a = analyze_image(image)
            vector = build_feature_vector(a["geometric_features"],
                                          a["hu_features"], feature_set)
            ranked = rank_similar_shapes(vector, database, 5, metric, {row.shape_id})
            precisions.append(np.mean(
                [labels[r["shape_id"]] == row.class_label for r in ranked]))
        scores[condition] = float(np.mean(precisions))
    return scores


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def run_evaluation(args, metadata, analyses, model):
    print("\nEvaluating (leave-one-out)...")
    comparison = []
    for feature_set in FEATURE_SETS:
        for metric in ("euclidean", "manhattan"):
            for relevance in ("class", "instance"):
                comparison.append({
                    "features": feature_set, "metric": metric,
                    "relevance": relevance,
                    **evaluate(metadata, analyses, feature_set, metric, relevance),
                })
    selected = next(
        c for c in comparison
        if (c["features"], c["metric"], c["relevance"])
        == (args.features, args.metric, "class"))

    robustness = evaluate_robustness(metadata, analyses, args.features, args.metric)

    # دقت طبقه‌بند عضو ۵ روی تصاویر عضو ۶
    known = set(model.classes_)
    predictions = pd.DataFrame(
        [(r.class_label, classify(model, analyses[r.shape_id]))
         for r in metadata.itertuples()], columns=["true", "predicted"])
    per_class = []
    for name, group in predictions.groupby("true"):
        top = group["predicted"].value_counts()
        score = f"{(group['predicted'] == name).mean():.3f}" if name in known \
            else "در آموزش نیست"
        per_class.append([name, score, ", ".join(f"{a}: {b}" for a, b in top.items())])

    # زمان اجرای کامل یک query
    database = vectors(analyses, args.features)

    def one_query(path):
        a = analyze_image(load_image(path))
        v = build_feature_vector(a["geometric_features"], a["hu_features"],
                                 args.features)
        return rank_similar_shapes(v, database, 5, args.metric)

    milliseconds = float(np.mean(
        [measure_execution_time(one_query, p)[1] for p in metadata["image_path"]]))

    save(plot_dataset_samples(metadata, show=False)[0],
         args.output / "dataset_samples.png", args.show)
    for name, figure_axes in (("metrics", plot_metrics(selected, show=False)),
                              ("robustness", plot_robustness(robustness, show=False))):
        save(figure_axes[0], args.output / f"{name}.png", args.show)

    report = f"""# گزارش آزمایش‌های ShapeMatch 2D

مجموعه‌ی مرجع: {len(metadata)} تصویر مصنوعی، {metadata['class_label'].nunique()} کلاس.
تنظیم اصلی: ویژگی `{args.features}`، فاصله‌ی `{args.metric}`.

## بازیابی (leave-one-out)

Precision و Recall در K=5 و mAP روی کل رتبه‌بندی است. در relevance از نوع class هر query
۱۷ نمونه‌ی مرتبط دارد، پس حداکثر Recall@5 برابر {5 / 17:.3f} است.

{markdown_table(["features", "metric", "relevance", "P@5", "R@5", "mAP"],
                [[c["features"], c["metric"], c["relevance"],
                  f"{c['precision_at_k']:.3f}", f"{c['recall_at_k']:.3f}",
                  f"{c['mAP']:.3f}"] for c in comparison])}

## مقاومت (Precision@5 بر اساس کلاس)

۲۱ تصویر اصلی با یک تغییر کنترل‌شده query شده‌اند (seed=42) و تصویر مبدأ حذف شده است.

{markdown_table(["condition", "P@5"], [[k, f"{v:.3f}"] for k, v in robustness.items()])}

## طبقه‌بند KNN عضو ۵ روی تصاویر عضو ۶

{markdown_table(["class", "accuracy", "predictions"], per_class)}

## زمان اجرا

میانگین هر query (خواندن تصویر تا رتبه‌بندی): {milliseconds:.2f} ms. به سخت‌افزار وابسته است.

## محدودیت‌ها

- داده فقط مصنوعی است و هر کلاس فقط ۳ شکل مبدأ دارد.
- ممان‌های بالاتر Hu در شکل‌های متقارن نزدیک صفرند؛ برای رتبه‌بندی، مقدارهای کوچک‌تر از
  {HU_NOISE_FLOOR:g} مهار می‌شوند. سطرهای `combined_raw` نتیجه‌ی بدون این کار را نشان می‌دهند.
- در relevance از نوع instance عدد پایین است، چون سه شکل مبدأ هر کلاس (مثلاً سه دایره) فقط در
  اندازه فرق دارند و ویژگی‌های مستقل از مقیاس نباید آن‌ها را از هم جدا کنند.
- hu_7 با بازتاب آینه‌ای تغییر علامت می‌دهد؛ درباره‌ی آینه‌ها تصمیمی گرفته نشده است.
"""
    (args.output / "report.md").write_text(report, encoding="utf-8")
    (args.output / "evaluation.json").write_text(json.dumps(
        {"comparison": comparison, "robustness": robustness,
         "mean_query_ms": milliseconds}, indent=2), encoding="utf-8")

    print(f"  P@5={selected['precision_at_k']:.3f}  R@5={selected['recall_at_k']:.3f}"
          f"  mAP={selected['mAP']:.3f}  time={milliseconds:.2f} ms")
    print("  robustness: " + ", ".join(f"{k}={v:.3f}" for k, v in robustness.items()))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ShapeMatch 2D")
    parser.add_argument("--image", type=Path, help="query image (PNG/JPG)")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "generated")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--metric", choices=["euclidean", "manhattan"],
                        default="euclidean")
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="combined")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--show", action="store_true", help="open plot windows")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be at least 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        metadata, analyses = load_reference(args.data)
        model = train_classifier()

        # بدون --image یک نمونه‌ی تغییر‌یافته از مجموعه استفاده می‌شود
        image_path = args.image or metadata.loc[
            metadata["transformation"] == "transformed", "image_path"].iloc[0]
        run_query(args, image_path, metadata, analyses, model)

        if not args.no_eval:
            run_evaluation(args, metadata, analyses, model)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"\nOutputs saved to: {args.output}")
    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
