import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def sigmoid_derivation(x: np.ndarray) -> np.ndarray:
    s = sigmoid(x)
    return s * (1 - s)
