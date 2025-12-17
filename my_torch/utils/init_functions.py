import numpy as np


def uniform_xavier_initialization(size_input: int, size_output: int) -> np.ndarray:
    scale: np.ndarray = np.sqrt(6 / (size_input + size_output))
    return np.random.randn(size_output, size_input) * scale

def he_initialization(size_input: int, size_output: int) -> np.ndarray:
    scale: float = np.sqrt(2 / size_input)
    return np.random.randn(size_output, size_input) * scale

def uniform_he_initialization(size_input: int, size_output: int) -> np.ndarray:
    scale: float = np.sqrt(6 / size_input)
    return np.random.randn(size_output, size_input) * scale

def bias_zeros(size: int) -> np.ndarray:
    return np.zeros(size)