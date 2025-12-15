import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))

def sigmoid_derivation(x: np.ndarray) -> np.ndarray:
    s = sigmoid(x)
    return s * (1 - s)

def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)

def softmax_derivation(x: np.ndarray) -> np.ndarray:
    # s = softmax(x)
    # return s * (1 - s)
    return np.ones_like(x)

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)

def relu_derivation(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)

def leaky_relu(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivation(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(x > 0, 1.0, alpha)