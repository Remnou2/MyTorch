from typing import Callable, List
import numpy as np
from numpy import float64

def uniform_xavier_initialization(size_input: int, size_output: int) -> np.NDArray[float64]:
    scale: float64 = np.sqrt(6 / (size_input + size_output))
    return np.random.randn(size_output, size_input) * scale

def bias_zeros(size: int):
    return np.zeros(size)

class Layer:
    def __init__(self, name: str, size_input: int, size_output: int):
        self.size_input: int = size_input
        self.size_output: int = size_output
        self.weight_matrix = [] #TODO change to numpy matrix
        self.bias_vector = [] #TODO change to numpy matrix
        self.activation_func: Callable[[float64], float64] | None = None
        self.name: str = name

    def fill_layer

class NeuralNetwork:
    def __init__(self):
        self.size: int = 0
        self.layer_arr: List[Layer] | None = None
    
    def add_layer(self, size_input: int, size_output:int, name: str):
        self.layer_arr.append(Layer(name, size_input, size_output))
        return
    
    def fill_layer(self, name: str, activation_func: Callable[[float64], float64], uniform_xavier_initialization: Callable[[int, int], np.NDArray[float64]]):
        self.layer_arr[name]




neuralnetwork = NeuralNetwork()
neuralnetwork.add_layer()

layer1 = {128, relu, 'layer1_weights.npy'}