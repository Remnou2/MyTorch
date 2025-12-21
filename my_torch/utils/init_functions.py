"""Weight initialization functions for neural network layers.

This module provides various weight initialization strategies that help
networks converge faster and avoid vanishing/exploding gradients.
"""

import numpy as np


def uniform_xavier_initialization(size_input: int, size_output: int) -> np.ndarray:
    """Initialize weights using Xavier/Glorot uniform initialization.
    
    Xavier initialization helps maintain similar variance of activations across layers.
    Weights are sampled from a uniform distribution scaled by network dimensions.
    
    Formula: scale = sqrt(6 / (size_input + size_output))
             W ~ Normal(0, scale)
    
    Args:
        size_input: Number of input neurons to the layer
        size_output: Number of output neurons from the layer
        
    Returns:
        Weight matrix of shape (size_output, size_input) with dtype float32
        
    Note:
        Best used with sigmoid/tanh activation functions.
        Helps prevent vanishing/exploding gradients in deep networks.
    """
    scale: float = np.sqrt(6 / (size_input + size_output))
    return (np.random.randn(size_output, size_input) * scale).astype(np.float32)

def he_initialization(size_input: int, size_output: int) -> np.ndarray:
    """Initialize weights using He initialization.
    
    He initialization is specifically designed for ReLU activation functions.
    It accounts for the fact that ReLU zeros out half of the activations.
    
    Formula: scale = sqrt(2 / size_input)
             W ~ Normal(0, scale)
    
    Args:
        size_input: Number of input neurons to the layer
        size_output: Number of output neurons from the layer
        
    Returns:
        Weight matrix of shape (size_output, size_input) with dtype float32
        
    Note:
        Best used with ReLU and Leaky ReLU activation functions.
        Provides better performance than Xavier for ReLU networks.
    """
    scale: float = np.sqrt(2 / size_input)
    return (np.random.randn(size_output, size_input) * scale).astype(np.float32)

def uniform_he_initialization(size_input: int, size_output: int) -> np.ndarray:
    """Initialize weights using uniform He initialization.
    
    Variant of He initialization using a different scaling factor.
    
    Formula: scale = sqrt(6 / size_input)
             W ~ Normal(0, scale)
    
    Args:
        size_input: Number of input neurons to the layer
        size_output: Number of output neurons from the layer
        
    Returns:
        Weight matrix of shape (size_output, size_input) with dtype float32
        
    Note:
        Alternative to standard He initialization with different variance.
    """
    scale: float = np.sqrt(6 / size_input)
    return (np.random.randn(size_output, size_input) * scale).astype(np.float32)

def bias_zeros(size: int) -> np.ndarray:
    """Initialize bias vector to zeros.
    
    Standard practice is to initialize biases to zero and let them
    be learned during training.
    
    Args:
        size: Number of neurons (length of bias vector)
        
    Returns:
        Zero-initialized bias vector of shape (size,) with dtype float32
    """
    return np.zeros(size, dtype=np.float32)