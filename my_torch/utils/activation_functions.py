"""Activation functions and their derivatives for neural networks.

This module provides common activation functions used in neural network layers,
along with their derivatives for backpropagation.
"""

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Apply the sigmoid activation function.
    
    The sigmoid function squashes input values to the range (0, 1).
    Formula: σ(x) = 1 / (1 + e^(-x))
    
    Args:
        x: Input array of any shape
        
    Returns:
        Array of same shape as input with values in range (0, 1)
        
    Note:
        Best used for binary classification output layers.
        Can suffer from vanishing gradients for large absolute values.
    """
    return 1 / (1 + np.exp(-x))

def sigmoid_derivation(x: np.ndarray) -> np.ndarray:
    """Compute the derivative of the sigmoid function.
    
    Formula: σ'(x) = σ(x) * (1 - σ(x))
    
    Args:
        x: Input array (pre-activation values)
        
    Returns:
        Gradient array of same shape as input
    """
    s = sigmoid(x)
    return s * (1 - s)

def softmax(x: np.ndarray) -> np.ndarray:
    """Apply the softmax activation function.
    
    Softmax converts a vector of values into a probability distribution.
    The output values sum to 1, making it ideal for multi-class classification.
    
    Args:
        x: Input array. For batches, shape should be (batch_size, num_classes)
        
    Returns:
        Probability distribution of same shape as input
        
    Note:
        Numerically stable implementation using max subtraction to prevent overflow.
        Best used for multi-class classification output layers.
    """
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)

def softmax_derivation(x: np.ndarray) -> np.ndarray:
    """Compute the derivative of the softmax function.
    
    Note: When used with cross-entropy loss, the derivative simplifies.
    This implementation returns ones for computational efficiency when
    combined with cross_entropy_derivation.
    
    Args:
        x: Input array (pre-activation values)
        
    Returns:
        Gradient array of same shape as input
    """
    # s = softmax(x)
    # return s * (1 - s)
    return np.ones_like(x)

def relu(x: np.ndarray) -> np.ndarray:
    """Apply the ReLU (Rectified Linear Unit) activation function.
    
    ReLU sets all negative values to zero and keeps positive values unchanged.
    Formula: f(x) = max(0, x)
    
    Args:
        x: Input array of any shape
        
    Returns:
        Array of same shape with ReLU applied
        
    Note:
        Computationally efficient and helps mitigate vanishing gradients.
        Can suffer from "dying ReLU" problem where neurons output zero for all inputs.
    """
    return np.maximum(0, x)

def relu_derivation(x: np.ndarray) -> np.ndarray:
    """Compute the derivative of the ReLU function.
    
    Formula: f'(x) = 1 if x > 0, else 0
    
    Args:
        x: Input array (pre-activation values)
        
    Returns:
        Gradient array of same shape (0 or 1 at each position)
    """
    return (x > 0).astype(float)

def leaky_relu(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Apply the Leaky ReLU activation function.
    
    Similar to ReLU but allows a small negative slope for negative values,
    helping prevent dying neurons.
    Formula: f(x) = x if x > 0, else alpha * x
    
    Args:
        x: Input array of any shape
        alpha: Slope for negative values (default: 0.01)
        
    Returns:
        Array of same shape with Leaky ReLU applied
        
    Note:
        Addresses the dying ReLU problem by allowing small gradients for negative values.
    """
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivation(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Compute the derivative of the Leaky ReLU function.
    
    Formula: f'(x) = 1 if x > 0, else alpha
    
    Args:
        x: Input array (pre-activation values)
        alpha: Slope for negative values (default: 0.01)
        
    Returns:
        Gradient array of same shape (1 or alpha at each position)
    """
    return np.where(x > 0, 1.0, alpha)