
import cv2
import numpy as np

from hu_descriptors import extract_hu_moments

# Create a black image
binary_mask = np.zeros((200, 200), dtype=np.uint8)

# Draw an L-shaped object
cv2.rectangle(binary_mask, (40, 40), (80, 160), 255, -1)
cv2.rectangle(binary_mask, (40, 120), (150, 160), 255, -1)

# Extract Hu features
hu_features = extract_hu_moments(binary_mask)

# Display results
print("Hu Moments Results:")

for i in range(1, 8):
    print(f"hu_moment_{i}: {hu_features[f'hu_moment_{i}']:.10e}")
    print(f"hu_log_{i}: {hu_features[f'hu_log_{i}']:.10e}")

# Basic validation
assert len(hu_features) == 14
assert all(np.isfinite(v) for v in hu_features.values())

print("\nAll Hu feature checks passed!")
