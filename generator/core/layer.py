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

        self.input: np.ndarray = np.array([])
        self.output: np.ndarray = np.array([])
        self.gradient_weight: np.ndarray = np.array([])
        self.gradient_bias: np.ndarray = np.array([])
        #TODO add error function for output layer

    def fill(self, activation_func: Callable[[np.ndarray], np.ndarray], weight_func: Callable[[int, int], np.ndarray], bias_func: Callable[[int], np.ndarray]):
        self.weight_matrix = weight_func(self.size_input, self.size_output)
        self.bias_vector = bias_func(self.size_output)
        self.activation_func = activation_func
        return

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.input = input_data

        self.z = np.dot(self.weight_matrix, input_data) + self.bias_vector
        if self.activation_func:
            self.output = self.activation_func(self.z)
        else:
            self.output = self.z
        return self.output

    def backward(self):
        #TODO compute gradient and use activation_derivative
        return
