import sys
import pickle
import numpy
from save import load_neuron, save_neuron, load_layer, save_layer
from neuron import create_neuron, train_model, test_dataset
from layer import create_layer, test_layer, train_layer


def main():
    dataset_and = [[0, 0, 0],
               [0, 1, 0],
               [1, 0, 0],
               [1, 1, 1]]
    dataset_xor = [[0, 0, 0],
                   [0, 1, 1],
                   [1, 0, 1],
                   [1, 1, 0]]
    neuron = create_neuron(2)
    # neuron = load_neuron()
    # train_model(neuron, dataset_and, 1000)
    # test_dataset(neuron, dataset_and)
    # create_layer(2, 2, 'hidden.pkl')
    # create_layer(1, 2, 'output.pkl')
    train_layer(dataset_and, 1000)
    test_layer(dataset_and)


if __name__ == "__main__":
    main()
