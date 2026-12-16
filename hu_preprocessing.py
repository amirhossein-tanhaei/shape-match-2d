import numpy as np


def signed_log_hu(values: np.ndarray) -> np.ndarray:
    """Apply the signed logarithmic transform to raw Hu moments."""
    values = np.asarray(values, dtype=np.float64)
    transformed = np.zeros_like(values, dtype=np.float64)
    nonzero = np.abs(values) > 1e-30
    transformed[nonzero] = -np.sign(values[nonzero]) * np.log10(np.abs(values[nonzero]))
    return transformed
