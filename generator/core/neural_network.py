from typing import Callable, List
import numpy as np
import pickle
from core.layer import Layer


class NeuralNetworkError(Exception):
    pass


class NeuralNetwork:
    def __init__(self):
        self.size: int = 0
        self.layers: List[Layer] = []
        self.learning_rate: float = 0.01
        #TODO add cost function (MSE, etc) sigma (predicted - expected)^2

    def add_layer(self, size_input: int, size_output: int, name: str) -> None:
        if self.layers:
            last_layer = self.layers[-1]
            if last_layer.size_output != size_input:
                raise NeuralNetworkError("Error: Layer size mismatch.")
        self.layers.append(Layer(name, size_input, size_output))
        self.size += 1

    def fill_layer(
        self,
        name: str,
        activation_func: Callable[[np.ndarray], np.ndarray],
        weight_func: Callable[[int, int], np.ndarray],
        bias_func: Callable[[int], np.ndarray],
    ) -> None:
        layer = None
        for l in self.layers:
            if l.name == name:
                layer = l
                break
        if layer is None:
            raise NeuralNetworkError(f"Error: Invalid layer name: {name}.")
        layer.fill(activation_func, weight_func, bias_func)

    def save_network(self, filename="model.pkl") -> None:
        network = {"network": self}
        with open(filename, "wb") as f:
            pickle.dump(network, f)

    def load_network(self, filename="model.pkl") -> None:
        with open(filename, "rb") as f:
            neuralnetwork = pickle.load(f)
        self.size = neuralnetwork["network"].size
        self.layers = neuralnetwork["network"].layers
        self.learning_rate = neuralnetwork["network"].learning_rate

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        output: np.ndarray = input_data
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward_propagation(self) -> None:
        return
