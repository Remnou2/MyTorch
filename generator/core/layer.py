from typing import Callable, List
import numpy as np

class Layer:
    def __init__(self, name: str, size_input: int, size_output: int):
        self.name: str = name
        self.size_input: int = size_input
        self.size_output: int = size_output
        self.weight_matrix: np.ndarray = np.array([])
        self.bias_vector: np.ndarray = np.array([])
        self.activation_func: Callable[[np.ndarray], np.ndarray] | None = None
        self.activation_derivative: Callable[[np.ndarray], np.ndarray] | None = None
        self.z: np.ndarray = np.array([])
        self.loss_func: Callable[[np.ndarray, np.ndarray], float] | None = None
        self.loss_func_derivative: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None

        self.input: np.ndarray = np.array([])
        self.output: np.ndarray = np.array([])
        self.gradient_weight: np.ndarray = np.array([])
        self.gradient_bias: np.ndarray = np.array([])
        #TODO add error function for output layer

    def fill(self, activation_func: Callable[[np.ndarray], np.ndarray], weight_func: Callable[[int, int], np.ndarray], 
            bias_func: Callable[[int], np.ndarray], activation_derivative: Callable[[np.ndarray], np.ndarray], 
            loss_func: Callable[[np.ndarray, np.ndarray], float], loss_func_derivative: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> None:
        self.weight_matrix = weight_func(self.size_input, self.size_output)
        self.bias_vector = bias_func(self.size_output)
        self.activation_func = activation_func
        self.activation_derivative = activation_derivative
        self.loss_func = loss_func
        self.loss_func_derivative = loss_func_derivative
        return

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.input = input_data

        self.z = np.dot(self.weight_matrix, input_data) + self.bias_vector
        if self.activation_func:
            self.output = self.activation_func(self.z)
        else:
            self.output = self.z
        return self.output

    def error_output(self, expected_output: np.ndarray) -> np.ndarray:
        #TODO understand why derivative of mean squared
        # self.error = np.square(np.subtract(self.output, expected_output)).mean()
        self.error = (self.output - expected_output) * self.activation_derivative(self.z)
        return self.error

    def error_hidden(self, next_layer_error: np.ndarray) -> np.ndarray:
        self.error = np.dot(next_layer_error, self.weight_matrix.T) * self.activation_derivative(self.z)
        return self.error

    def gradient_weights(self) -> None:
        #TODO: Refacto and understand
        # Gradiant clipping
        max_grad: float = 10.0
        self.gradient_weight = np.clip(np.outer(self.error, self.input), -max_grad, max_grad)
        return
    
    def gradient_biases(self) -> None:
        self.gradient_bias = self.error
        return

    def update_layer_weights(self, learning_rate: float) -> None:
        self.weight_matrix -= learning_rate * self.gradient_weight
        self.bias_vector -= learning_rate * self.gradient_bias
        return

    def backward(self):
        #TODO compute gradient and use activation_derivative
        return
