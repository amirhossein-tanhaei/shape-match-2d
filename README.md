# ShapeMatch 2D
### Geometric Shape Analysis & Similarity Retrieval

**ShapeMatch 2D** is a computer vision project focused on extracting geometric features from 2D shapes and retrieving visually similar shapes based on their geometric properties.

The system aims to analyze the geometry of objects in images, represent their shapes using numerical descriptors, and rank similar objects using geometric similarity measures.

> **Project Status:** 🚧 Under Development

---

## 🎯 Project Overview

The main goal of this project is to develop a system that can identify and compare geometrically similar shapes, regardless of variations in their position, scale, or orientation.

Unlike traditional pixel-based image comparison, ShapeMatch 2D focuses on the geometric structure of objects rather than their colors, textures, or visual appearance.

The planned system will:

- Process input images and extract foreground objects.
- Detect and analyze object contours.
- Extract geometric features and shape descriptors.
- Construct numerical feature representations.
- Calculate similarity between shapes.
- Retrieve and rank the most geometrically similar objects.

## ⚙️ Proposed Workflow

The system is designed around the following processing pipeline:

1. **Image Preprocessing**
   - Image loading and validation
   - Grayscale conversion
   - Noise reduction
   - Image thresholding and binary mask generation

2. **Contour Extraction**
   - Object boundary detection
   - Main contour selection
   - Contour normalization and resampling

3. **Geometric Feature Extraction**
   - Area and perimeter
   - Aspect ratio
   - Circularity
   - Solidity and extent
   - Eccentricity

4. **Shape Descriptors**
   - Image moments
   - Hu invariant moments
   - Potentially Fourier descriptors

5. **Similarity Analysis**
   - Feature vector construction
   - Feature normalization
   - Distance calculation
   - Similarity ranking and retrieval

6. **Evaluation & Visualization**
   - Retrieval performance evaluation
   - Robustness analysis
   - Visual comparison of retrieved shapes

## 🧮 Geometric Features

The project will investigate several geometric properties and shape descriptors.

| Feature | Description |
|---|---|
| Area | Number of pixels occupied by the shape |
| Perimeter | Length of the shape boundary |
| Aspect Ratio | Ratio between width and height |
| Circularity | Degree of similarity to a circle |
| Solidity | Ratio of shape area to convex hull area |
| Extent | Ratio of shape area to bounding box area |
| Eccentricity | Measure of shape elongation |
| Hu Moments | Shape descriptors with geometric invariance properties |

## 🛠️ Technology Stack

The planned technology stack includes:

- **Python** — Main programming language
- **OpenCV** — Image processing and contour extraction
- **NumPy** — Numerical computations
- **SciPy** — Scientific computing and distance metrics
- **Matplotlib** — Data visualization
- **pytest** — Unit testing

## 📁 Project Structure

```text
shape-match-2d/
│
├── .github/
│   └── CODEOWNERS
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
│
├── docs/
│
├── src/
|
│
├── tests/
│
├── results/
│
├── requirements.txt
├── .gitignore
├── CONTRIBUTING.md
└── README.md
```

## 🧪 Evaluation

The system will be evaluated using both synthetic and publicly available shape datasets.

Experiments will investigate the impact of:

- Scale variations
- Rotation and translation
- Image noise
- Shape deformations
- Different similarity metrics

Evaluation metrics will include:

- Precision@K
- Recall@K
- Mean Average Precision (mAP)
- Execution Time
- Retrieval Robustness

## 👥 Team

This project is being developed collaboratively by a team of six students as part of a Computer Graphics university course.

Each team member is responsible for a dedicated module, with all components integrated into a unified system through Git and GitHub.

## 🚧 Development Roadmap

- [ ] Image preprocessing module
- [ ] Contour extraction and normalization
- [ ] Geometric feature extraction
- [ ] Hu invariant moments
- [ ] Feature vector construction
- [ ] Similarity and retrieval engine
- [ ] Dataset generation and evaluation
- [ ] Result visualization
- [ ] System integration and testing
- [ ] Documentation and final release


## 📚 Academic Context

This project is developed as a university coursework project in Computer Graphics, with a focus on geometric feature extraction, computer vision, and shape similarity analysis.

---

**ShapeMatch 2D** — Understanding shapes through geometry.