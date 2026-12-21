
import cv2
import numpy as np

from src.features.hu_descriptors import extract_hu_moments


# Create a test L-shaped binary mask
binary_mask = np.zeros((200, 200), dtype=np.uint8)

cv2.rectangle(binary_mask, (40, 40), (80, 160), 255, -1)
cv2.rectangle(binary_mask, (40, 120), (150, 160), 255, -1)


# Extract contour (normally provided by Module 2)
contours, _ = cv2.findContours(
    binary_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    raise ValueError("No contour found")

contour = max(contours, key=cv2.contourArea)

# Assign a sample shape ID
shape_id = "shape_001"

# Extract Hu moments
hu_features = extract_hu_moments(shape_id, contour)


# Display results
print("Hu Moments Results:")
print("Shape ID:", hu_features["shape_id"])

for i in range(1, 8):
    print(
        f"hu_moment_{i}: "
        f"{hu_features[f'hu_moment_{i}']:.10e}"
    )


# Validate output
assert hu_features["shape_id"] == shape_id
assert len(hu_features) == 8

for i in range(1, 8):
    assert np.isfinite(hu_features[f"hu_moment_{i}"])

assert not any(
    key.startswith("hu_log_")
    for key in hu_features
)

print("\nAll Hu feature checks passed!")



# Test multiple shapes with different IDs

shape_id_2 = "shape_002"

hu_features_2 = extract_hu_moments(
    shape_id_2,
    contour
)

assert hu_features["shape_id"] == "shape_001"
assert hu_features_2["shape_id"] == "shape_002"

print("\nMultiple Shape ID Test:")
print(hu_features["shape_id"])
print(hu_features_2["shape_id"])

print("Multiple shape ID test passed!")
