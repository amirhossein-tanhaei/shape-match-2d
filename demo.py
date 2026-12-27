"""رابط ساده: تصویر چندشکلی بگیر، دور هر شکل قاب بکش و دسته‌اش را بنویس.

    python demo.py                        # پنجره با دکمه‌ی انتخاب تصویر
    python demo.py photo.png -o out.png   # بدون پنجره
    python demo.py --sample               # ساخت و تحلیل تصویر نمونه
    python demo.py photo.png --no-log     # مدل پیشنهادی بدون لگاریتم
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from knn_model import FEATURE_COLUMNS, load_dataset                  # عضو ۵
from main import ROOT, classify, train_classifier
from src.features.geometric_features import extract_geometric_features  # عضو ۳
from src.features.hu_descriptors import extract_hu_moments              # عضو ۴
from src.preprocessing.image_preprocessor import load_image, preprocess_image  # عضو ۱
from src.shape.contour import extract_contours                          # عضو ۲

GREEN = (0, 170, 0)
MIN_AREA_RATIO = 0.001  # لکه‌های کوچک‌تر از این نسبت، نویز حساب می‌شوند


def train_without_log():
    """پیشنهاد بهبود: همان داده و KNN عضو ۵، بدون تبدیل لگاریتمی."""
    data = load_dataset(ROOT / "data" / "shape_features.csv",
                        ROOT / "data" / "dataset_split.csv")
    train = data[data["split"] == "train"]
    model = make_pipeline(StandardScaler(),
                          KNeighborsClassifier(n_neighbors=5, weights="distance"))
    return model.fit(train[FEATURE_COLUMNS].to_numpy(dtype=np.float64),
                     train["label"].astype(str).to_numpy())


def detect_shapes(image_bgr, model):
    """برای هر شکل داخل تصویر: کادر، دسته و ویژگی‌ها."""
    binary_mask = preprocess_image(image_bgr)
    min_area = MIN_AREA_RATIO * binary_mask.size
    contours = [c for c in extract_contours(binary_mask)
                if cv2.contourArea(c) >= min_area]
    # ترتیب خواندن: چپ به راست
    contours.sort(key=lambda c: cv2.boundingRect(c)[0])

    detections = []
    for index, contour in enumerate(contours, 1):
        shape_id = f"shape_{index}"
        hu = extract_hu_moments(shape_id, contour)["hu_moments"]
        analysis = {"shape_id": shape_id,
                    "hu_features": {f"hu_moment_{i}": v for i, v in enumerate(hu, 1)}}
        detections.append({
            "shape_id": shape_id,
            "box": cv2.boundingRect(contour),
            "label": classify(model, analysis),
            "geometric_features": extract_geometric_features(
                contour, binary_mask, shape_id)["geometric_features"],
        })
    return detections


def draw_detections(image_bgr, detections):
    """قاب سبز دور هر شکل و نام دسته زیر آن."""
    scale = max(0.6, image_bgr.shape[1] / 1400)
    thickness = max(2, round(2 * scale))
    margin = int(45 * scale)
    # حاشیه‌ی پایین تا نوشته‌ی شکل‌های لبه‌ی تصویر بریده نشود
    output = cv2.copyMakeBorder(image_bgr, 0, margin, 0, 0,
                                cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for item in detections:
        x, y, w, h = item["box"]
        cv2.rectangle(output, (x - 6, y - 6), (x + w + 6, y + h + 6), GREEN, thickness)
        (text_w, text_h), _ = cv2.getTextSize(
            item["label"], cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        text_x = int(np.clip(x + (w - text_w) / 2, 0, max(0, output.shape[1] - text_w)))
        cv2.putText(output, item["label"], (text_x, y + h + text_h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, GREEN, thickness, cv2.LINE_AA)
    return output


def make_sample_image(seed=7):
    """پنج شکل رنگی با اندازه و چرخش متفاوت روی زمینه‌ی سفید."""
    rng = np.random.default_rng(seed)
    canvas = np.full((520, 1300, 3), 255, np.uint8)
    colors = [(40, 40, 200), (180, 90, 30), (40, 130, 40), (140, 40, 130), (0, 110, 220)]
    names = ["triangle", "circle", "square", "star", "pentagon"]
    truth = []
    for i, (name, color) in enumerate(zip(names, colors)):
        center = np.array([140 + i * 255, 250 + rng.integers(-90, 91)])
        radius = int(rng.integers(65, 111))
        angle = rng.uniform(0, 2 * np.pi)
        if name == "circle":
            cv2.circle(canvas, tuple(map(int, center)), radius, color, -1, cv2.LINE_AA)
        else:
            count = {"triangle": 3, "square": 4, "star": 10, "pentagon": 5}[name]
            radii = np.full(count, radius, float)
            if name == "star":
                radii[1::2] *= 0.45
            angles = angle + np.arange(count) * 2 * np.pi / count
            points = center + np.c_[radii * np.cos(angles), radii * np.sin(angles)]
            cv2.fillPoly(canvas, [points.astype(np.int32)], color, cv2.LINE_AA)
        truth.append(name)
    return canvas, truth


def run_window(model):
    try:
        import base64
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except ImportError:
        sys.exit("tkinter is not available. Use: python demo.py image.png -o result.png")

    window = tk.Tk()
    window.title("ShapeMatch 2D")
    picture = tk.Label(window, text="Choose a simple image with shapes (PNG/JPG)",
                       width=70, height=18)

    def show(image_bgr):
        result = draw_detections(image_bgr, detect_shapes(image_bgr, model))
        ratio = min(1.0, 1100 / result.shape[1], 620 / result.shape[0])
        small = cv2.resize(result, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        data = base64.b64encode(cv2.imencode(".png", small)[1])
        photo = tk.PhotoImage(data=data)
        picture.configure(image=photo, width=small.shape[1], height=small.shape[0])
        picture.image = photo

    def open_image():
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg")])
        if not path:
            return
        try:
            show(load_image(path))
        except (FileNotFoundError, ValueError) as error:
            messagebox.showerror("ShapeMatch 2D", str(error))

    buttons = tk.Frame(window)
    tk.Button(buttons, text="Open image", command=open_image).pack(side="left", padx=5)
    tk.Button(buttons, text="Sample",
              command=lambda: show(make_sample_image()[0])).pack(side="left", padx=5)
    buttons.pack(pady=8)
    picture.pack(padx=8, pady=8)
    window.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(description="ShapeMatch 2D demo")
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "results" / "demo.png")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--no-log", action="store_true",
                        help="improved variant: KNN without the log transform")
    args = parser.parse_args(argv)

    model = train_without_log() if args.no_log else train_classifier()
    if args.image is None and not args.sample:
        run_window(model)
        return 0

    try:
        image = make_sample_image()[0] if args.sample else load_image(args.image)
        detections = detect_shapes(image, model)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # imencode تا مسیرهای غیرانگلیسی در ویندوز هم کار کنند
    args.output.write_bytes(cv2.imencode(".png", draw_detections(image, detections))[1])
    for item in detections:
        print(f"{item['shape_id']}: {item['label']}  box={item['box']}")
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
