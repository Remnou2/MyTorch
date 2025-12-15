from typing import Callable, List
import numpy as np
import pickle
from my_torch.core.layer import Layer
from my_torch.utils import activation_functions, cost_functions, init_functions


class NeuralNetworkError(Exception):
    pass


class NeuralNetwork:
    def __init__(
        self,
        learning_rate: float,
        batch_size: int,
        gradient_clipping: float,
        loss_func: Callable[[np.ndarray, np.ndarray], float],
        loss_deriv: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ):
        self.size: int = 0
        self.layers: List[Layer] = []

        self.learning_rate: float = learning_rate
        self.batch_size: int = batch_size
        self.gradient_clipping: float = gradient_clipping

        self.loss_function: Callable[[np.ndarray, np.ndarray], float] = loss_func
        self.loss_derivation: Callable[[np.ndarray, np.ndarray], np.ndarray] = (
            loss_deriv
        )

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
        derivation_func: Callable[[np.ndarray], np.ndarray],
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
        layer.fill(activation_func, derivation_func, weight_func, bias_func)

    def save_network(self, filename="model.pkl") -> None:
        network = {"network": self}
        with open(filename, "wb") as f:
            pickle.dump(network, f)

    @staticmethod
    def load_network(filename="model.pkl") -> "NeuralNetwork":
        with open(filename, "rb") as f:
            neuralnetwork = pickle.load(f)
        return neuralnetwork["network"]

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        output: np.ndarray = input_data
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward_propagation(self, expected: np.ndarray) -> None:
        for i in range(self.size):
            layer = self.layers[self.size - 1 - i]
            if i == 0:
                layer.error_output(expected, self.loss_derivation)
            else:
                next_layer = self.layers[self.size - i]
                layer.error_hidden(next_layer.error, next_layer.weight_matrix)
            layer.backward(self.learning_rate)
        return

    def backward_propagation_batch(self, loss: np.ndarray) -> None:
        for i in range(self.size):
            layer: Layer = self.layers[self.size - 1 - i]
            if i == 0:
                layer.error = loss
            else:
                next_layer: Layer = self.layers[self.size - i]
                layer.error_hidden(next_layer.error, next_layer.weight_matrix)
            layer.backward(self.learning_rate)

    def train(self, input_data: np.ndarray, expected: np.ndarray, epochs: int) -> None:
        size = input_data.shape[0]

        for epoch in range(epochs):
            indices = np.random.permutation(size)
            
            for i in indices:
                output = self.forward(input_data[i])
                self.backward_propagation(expected[i])
            
            if (epoch + 1) % 2 == 0:
                sample_size = min(1000, size)
                sample_indices = np.random.choice(size, sample_size, replace=False)
                total_loss = 0.0
                for j in sample_indices:
                    pred = self.forward(input_data[j])
                    total_loss += self.loss_function(expected[j], pred)
                avg_loss = total_loss / sample_size
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")
            if (epoch + 1) % 500 == 0:
                self.save_network()
        return
    
    def train_batch(self, input_data: np.ndarray, expected: np.ndarray, epochs: int) -> None:
        size = input_data.shape[0]

        for epoch in range(epochs):
            for i in range(0, size, self.batch_size):
                subset = input_data[i : i + self.batch_size]
                expected_subset = expected[i : i + self.batch_size]
                output = self.forward(subset)
                batch_loss = self.layers[self.size - 1].error_output(expected_subset, self.loss_derivation)
                self.backward_propagation_batch(batch_loss)

            if (epoch + 1) % 2 == 0:
                sample_size = min(1000, size)
                sample_indices = np.random.choice(size, sample_size, replace=False)
                total_loss = 0.0
                for j in sample_indices:
                    pred = self.forward(input_data[j])
                    total_loss += self.loss_function(expected[j], pred)
                avg_loss = total_loss / sample_size
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")
            if (epoch + 1) % 10 == 0:
                self.save_network()
        return