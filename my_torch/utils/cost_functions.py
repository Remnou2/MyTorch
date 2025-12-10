import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.sum((y_true - y_pred) ** 2) / len(y_true)

def mse_derivation(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return 2 * (y_pred - y_true) / y_true.size

def cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    epsilon = 1e-12  # to avoid log(0)
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    return -np.sum(y_true * np.log(y_pred)) / len(y_true)

def cross_entropy_derivation(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    epsilon = 1e-12  # to avoid division by zero
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    return - (y_true / y_pred) / y_true.size