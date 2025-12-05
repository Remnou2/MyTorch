from typing import Callable, List
import numpy as np
from numpy import float64, ndarray
import pickle

def sigmoid(x: float64) -> float64:
    return 1 / (1 + np.exp(-x))

def uniform_xavier_initialization(size_input: int, size_output: int) -> ndarray[float64]:
    scale: float64 = np.sqrt(6 / (size_input + size_output))
    return np.random.randn(size_output, size_input) * scale

def bias_zeros(size: int):
    return np.zeros(size)

class Layer:
    def __init__(self, name: str, size_input: int, size_output: int):
        self.size_input: int = size_input
        self.size_output: int = size_output
        self.weight_matrix: ndarray[float64] = []
        self.bias_vector = []
        self.activation_func: Callable[[float64], float64] | None = None
        self.name: str = name
        self.output: ndarray[float64] = np.zeros(size_output)
        #TODO add error function for output layer

    def fill(self, activation_func: Callable[[float64], float64], weight_func: Callable[[int, int], ndarray[float64]], bias_func: Callable[[int], ndarray[float64]]):
        self.weight_matrix = weight_func(self.size_input, self.size_output)
        self.bias_vector = bias_func(self.size_output)
        self.activation_func = activation_func
        return

class NeuralNetwork:
    def __init__(self):
        self.size: int = 0
        self.layers: List[Layer] = []
        self.learning_rate: float64 = 0.01
    
    def add_layer(self, size_input: int, size_output:int, name: str):
        self.layers.append(Layer(name, size_input, size_output))
        self.size += 1
    
    def fill_layer(self, name: str, activation_func: Callable[[float64], float64], weight_func: Callable[[int, int], ndarray[float64]], bias_func: Callable[[int], ndarray[float64]]):
        layer = None
        for l in self.layers:
            if l.name == name:
                layer = l
                break
        if layer is None:
            return #TODO handle error
        layer.fill(activation_func, weight_func, bias_func)

    def save_network(self, filename='model.pkl'):
        network = {
            'network': self
        }
        with open(filename, 'wb') as f:
            pickle.dump(network, f)

    def load_network(self, filename='model.pkl'):
        with open(filename, 'rb') as f:
            neuralnetwork = pickle.load(f)
        self.size = neuralnetwork['network'].size
        self.layers = neuralnetwork['network'].layers
        self.learning_rate = neuralnetwork['network'].learning_rate


# neuralnetwork = NeuralNetwork()
# neuralnetwork.add_layer(16, 8, "layer1")
# neuralnetwork.fill_layer("layer1", sigmoid, uniform_xavier_initialization, bias_zeros)
# neuralnetwork.add_layer(8, 4, "layer2")
# neuralnetwork.fill_layer("layer2", sigmoid, uniform_xavier_initialization, bias_zeros)
# neuralnetwork.save_network('save.pkl')
# neuralnetwork_copy = NeuralNetwork()
# neuralnetwork_copy.load_network('save.pkl')
# print(neuralnetwork_copy.layers[0].name)
# print(neuralnetwork_copy.layers[0].weight_matrix)

neuralnetwork = NeuralNetwork()
neuralnetwork.load_network('save.pkl')
print(neuralnetwork.layers[0].name)
print(neuralnetwork.layers[0].weight_matrix)
print(neuralnetwork.layers[1].name)
print(neuralnetwork.layers[1].weight_matrix)