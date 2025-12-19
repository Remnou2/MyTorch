from typing import Callable, List
import numpy as np

class Layer:
    def __init__(self, size_input: int, size_output: int):
        self.size_input: int = size_input
        self.size_output: int = size_output
        self.weight_matrix: np.ndarray = np.array([])
        self.bias_vector: np.ndarray = np.array([])
        self.activation_func: Callable[[np.ndarray], np.ndarray] | None = None
        self.derivative_func: Callable[[np.ndarray], np.ndarray] | None = None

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
        self.weight_matrix = weight_func(self.size_input, self.size_output)
        self.bias_vector = bias_func(self.size_output)
        self.activation_func = activation_func
        self.derivative_func = derivative_func
        self.gradient_clipping = gradient_clipping

    def forward(self, input_data: np.ndarray) -> np.ndarray:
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
        self.error = loss_derivation(
            self.output, expected_output
        ) * self.derivative_func(self.z)
        return self.error

    def error_hidden(
        self, next_layer_error: np.ndarray, next_layer_weights: np.ndarray
    ) -> np.ndarray:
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
        max_grad: float = self.gradient_clipping
        if self.error.ndim == 1:
            self.gradient_bias = np.clip(self.error, -max_grad, max_grad)
        else:
            self.gradient_bias = np.clip(
                np.mean(self.error, axis=0), -max_grad, max_grad
            )
        return

    def update_layer_weights(self, learning_rate: float) -> None:
        self.weight_matrix -= learning_rate * self.gradient_weight
        self.bias_vector -= learning_rate * self.gradient_bias
        return

    def backward(self, learning_rate: float) -> None:
        self.gradient_weights()
        self.gradient_biases()
        self.update_layer_weights(learning_rate)
        return
