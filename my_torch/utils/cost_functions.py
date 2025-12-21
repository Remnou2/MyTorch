"""Loss/cost functions and their derivatives for neural network training.

This module provides loss functions to measure prediction error and their
derivatives for gradient-based optimization during backpropagation.
"""

import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Squared Error loss.
    
    MSE measures the average squared difference between predicted and true values.
    Formula: MSE = (1/n) * Σ(y_true - y_pred)²
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        Scalar MSE loss value
        
    Note:
        Best used for regression problems.
        Sensitive to outliers due to squaring.
    """
    return np.sum((y_true - y_pred) ** 2) / len(y_true)

def mse_derivation(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Compute the derivative of MSE loss.
    
    Formula: ∂MSE/∂y_pred = 2 * (y_pred - y_true) / n
    
    Args:
        y_pred: Predicted values
        y_true: Ground truth values
        
    Returns:
        Gradient array of same shape as predictions
        
    Note:
        Arguments are in reverse order (y_pred, y_true) to match
        the backpropagation call signature used in Layer.error_output().
    """
    return 2 * (y_pred - y_true) / y_true.size

def cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Cross-Entropy loss.
    
    Cross-entropy measures the dissimilarity between predicted probability
    distribution and true distribution.
    Formula: CE = -(1/n) * Σ(y_true * log(y_pred))
    
    Args:
        y_true: Ground truth labels (one-hot encoded for multi-class)
        y_pred: Predicted probabilities (output of softmax/sigmoid)
        
    Returns:
        Scalar cross-entropy loss value
        
    Note:
        Best used for classification problems.
        Predictions are clipped to [1e-12, 1-1e-12] to prevent log(0).
        Commonly paired with softmax activation for multi-class classification.
    """
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    return -np.sum(y_true * np.log(y_pred)) / len(y_true)

def cross_entropy_derivation(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Compute the derivative of cross-entropy loss.
    
    When used with softmax activation, the derivative simplifies to (y_pred - y_true).
    
    Args:
        y_pred: Predicted probabilities
        y_true: Ground truth labels
        
    Returns:
        Gradient array of same shape as predictions
        
    Note:
        Arguments are in reverse order (y_pred, y_true) to match
        the backpropagation call signature used in Layer.error_output().
        Predictions are clipped to prevent numerical instability.
    """
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    return y_pred - y_true