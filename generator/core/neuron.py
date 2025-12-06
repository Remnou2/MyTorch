import numpy
from save import save_neuron

class Neuron:
    def __init__(self):
        self.weight = []
        self.bias = 0
        self.learning_rate = 0
        self.value = 0

def sigmoid(value):
    return 1 / (1 + numpy.exp(-value))

def heaviside(value, threshold):
    if value < threshold:
        return 0
    return 1

def create_neuron(amount):
    neuron = Neuron()
    # Xavier/Glorot initialization for sigmoid
    xavier = numpy.sqrt(1.0 / amount)
    for i in range(amount):
        neuron.weight.append(numpy.random.randn() * xavier)
    save_neuron(neuron)
    return neuron

def feed_forward_neuron(neuron, input):
    value = 0
    for i in range(len(neuron.weight)):
        value += neuron.weight[i] * input[i]
    value += neuron.bias
    neuron.value = sigmoid(value)

def backpropagation_neuron_hidden(neuron, learning_rate, error, input):
    derivative = neuron.value * (1 - neuron.value)
    delta = error * derivative
    for i in range(len(neuron.weight)):
        neuron.weight[i] = neuron.weight[i] - learning_rate * delta * input[i]
    neuron.bias = neuron.bias - learning_rate * delta

def backpropagation_neuron(neuron, learning_rate, expected, input):
    error = neuron.value - expected
    derivative = neuron.value * (1 - neuron.value)
    delta = error * derivative
    for i in range(len(neuron.weight)):
        neuron.weight[i] = neuron.weight[i] - learning_rate * delta * input[i]
    neuron.bias = neuron.bias - learning_rate * delta
    return delta

def test_dataset(neuron, dataset):
    for i in range(len(dataset)):
        feed_forward_neuron(neuron, dataset[i])
        print("output = ", neuron.value, " | expected = ", dataset[i][2])

def train_model(neuron, dataset, epoch):
    for j in range(epoch):
        for i in range(len(dataset)):
            feed_forward_neuron(neuron, dataset[i][:2])
            backpropagation_neuron(neuron, 0.5, dataset[i][2], dataset[i][:2])
        save_neuron(neuron)

