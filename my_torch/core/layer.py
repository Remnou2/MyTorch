"""Neural network layer implementation with forward and backward propagation.

This module provides the Layer class, which represents a single layer in a neural network.
Each layer handles its own weights, biases, activations, and gradient computations.
"""

from typing import Callable, List, Optional
import numpy as np


class Layer:
    """A single layer in a neural network.

    The Layer class encapsulates all operations for a densely connected layer,
    including forward propagation, backward propagation, and weight updates.

    Attributes:
        size_input: Number of input features
        size_output: Number of neurons/outputs in this layer
        weight_matrix: Weight matrix of shape (size_output, size_input)
        bias_vector: Bias vector of shape (size_output,)
        activation_func: Activation function applied to layer output
        derivative_func: Derivative of activation function for backprop
        input: Cached input from forward pass (for backprop)
        output: Cached output after activation
        z: Cached pre-activation output (W*x + b)
        error: Error gradient for this layer
        gradient_weight: Weight gradients
        gradient_bias: Bias gradients
        gradient_clipping: Maximum absolute value for gradients
    """

    def __init__(self, size_input: int, size_output: int):
        """Initialize a new layer.

        Args:
            size_input: Number of input features to this layer
            size_output: Number of neurons in this layer
        """
        self.size_input: int = size_input
        self.size_output: int = size_output
        self.weight_matrix: np.ndarray = np.array([])
        self.bias_vector: np.ndarray = np.array([])
        self.activation_func: Optional[Callable[[np.ndarray], np.ndarray]] = None
        self.derivative_func: Optional[Callable[[np.ndarray], np.ndarray]] = None

        self.input: np.ndarray = np.array([])
        self.output: np.ndarray = np.array([])
        self.z: np.ndarray = np.array([])

        self.gradient_weight: np.ndarray = np.array([])
        self.gradient_bias: np.ndarray = np.array([])

    def fill(
        self,
        activation_func: Callable[[np.ndarray], np.ndarray],
        derivative_func: Callable[[np.ndarray], np.ndarray],
        weight_func: Callable[[int, int], np.ndarray],
        bias_func: Callable[[int], np.ndarray],
        gradient_clipping: float = 10.0,
    ) -> None:
        """Initialize layer weights, biases, and activation functions.

        Args:
            activation_func: Function to apply to layer output (e.g., relu, sigmoid)
            derivative_func: Derivative of activation function
            weight_func: Function to initialize weights (e.g., he_initialization)
            bias_func: Function to initialize biases (e.g., bias_zeros)
            gradient_clipping: Maximum absolute gradient value (default: 10.0)
        """
        self.weight_matrix = weight_func(self.size_input, self.size_output)
        self.bias_vector = bias_func(self.size_output)
        self.activation_func = activation_func
        self.derivative_func = derivative_func
        self.gradient_clipping = gradient_clipping

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """Perform forward propagation through the layer.

        Computes: output = activation(W * input + b)
        Handles both single samples (1D) and batches (2D).

        Args:
            input_data: Input array of shape (size_input,) or (batch_size, size_input)

        Returns:
            Activated output of shape (size_output,) or (batch_size, size_output)
        """
        self.input = input_data

        if input_data.ndim == 1:
            self.z = np.dot(self.weight_matrix, input_data) + self.bias_vector
        else:
            self.z = np.dot(input_data, self.weight_matrix.T) + self.bias_vector

        if self.activation_func:
            self.output = self.activation_func(self.z)
        else:
            self.output = self.z
        return self.output

    def error_output(
        self,
        expected_output: np.ndarray,
        loss_derivation: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """Compute error for output layer.

        Calculates: error = loss'(output, expected) * activation'(z)

        Args:
            expected_output: Ground truth values
            loss_derivation: Derivative of loss function

        Returns:
            Error gradient for this layer
        """
        self.error = loss_derivation(
            self.output, expected_output
        ) * self.derivative_func(self.z)
        return self.error

    def error_hidden(
        self, next_layer_error: np.ndarray, next_layer_weights: np.ndarray
    ) -> np.ndarray:
        """Compute error for hidden layer using backpropagation.

        Calculates: error = (W_next^T * error_next) * activation'(z)
        Handles both single samples (1D) and batches (2D).

        Args:
            next_layer_error: Error from the subsequent layer
            next_layer_weights: Weight matrix from the subsequent layer

        Returns:
            Error gradient for this layer
        """
        if next_layer_error.ndim == 1:
            self.error = np.dot(
                next_layer_weights.T, next_layer_error
            ) * self.derivative_func(self.z)
        else:
            self.error = np.dot(
                next_layer_error, next_layer_weights
            ) * self.derivative_func(self.z)
        return self.error

    def gradient_weights(self) -> None:
        """Compute weight gradients with gradient clipping.

        Calculates: ∂L/∂W = error * input^T
        For batches, averages gradients across the batch.
        Clips gradients to prevent exploding gradients.
        """
        max_grad: float = self.gradient_clipping
        if self.error.ndim == 1:
            self.gradient_weight = np.clip(
                np.outer(self.error, self.input), -max_grad, max_grad
            )
        else:
            batch_size = self.error.shape[0]
            self.gradient_weight = np.clip(
                np.dot(self.error.T, self.input) / batch_size, -max_grad, max_grad
            )
        return

    def gradient_biases(self) -> None:
        """Compute bias gradients with gradient clipping.

        Calculates: ∂L/∂b = error
        For batches, averages gradients across the batch.
        Clips gradients to prevent exploding gradients.
        """
        max_grad: float = self.gradient_clipping
        if self.error.ndim == 1:
            self.gradient_bias = np.clip(self.error, -max_grad, max_grad)
        else:
            self.gradient_bias = np.clip(
                np.mean(self.error, axis=0), -max_grad, max_grad
            )
        return

    def update_layer_weights(self, learning_rate: float) -> None:
        """Update weights and biases using gradient descent.

        Applies: W = W - learning_rate * ∂L/∂W
                 b = b - learning_rate * ∂L/∂b

        Args:
            learning_rate: Step size for gradient descent
        """
        self.weight_matrix -= learning_rate * self.gradient_weight
        self.bias_vector -= learning_rate * self.gradient_bias
        return

    def backward(self, learning_rate: float) -> None:
        """Perform complete backward pass: compute gradients and update weights.

        This is a convenience method that combines gradient computation
        and weight updates in a single call.

        Args:
            learning_rate: Step size for gradient descent
        """
        self.gradient_weights()
        self.gradient_biases()
        self.update_layer_weights(learning_rate)
        return
