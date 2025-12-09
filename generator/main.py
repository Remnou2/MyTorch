import sys
import numpy as np
import argparse

from generator.core.logger import logger
from generator.core.load_config import load_config
from my_torch.core.neural_network import NeuralNetworkError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="./my_torch_generator",
        usage="./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]",
        add_help=True,
    )
    parser.add_argument(
        "configs",
        nargs="+",
        metavar="config_file nb",
        help="Configuration file and number of networks to generate in pairs.",
    )

    args = parser.parse_args()
    if len(args.configs) % 2 != 0:
        logger.error("Arguments must be in pairs: config_file nb [config_file nb...]")
    return args


def main() -> int:
    try:
        args: argparse.Namespace = parse_args()
        print(args.configs)

        # neuralnetwork = NeuralNetwork()
        # neuralnetwork.add_layer(16, 8, "layer1")
        # neuralnetwork.fill_layer("layer1", sigmoid, uniform_xavier_initialization, bias_zeros, sigmoid_derivative)
        # neuralnetwork.add_layer(8, 4, "layer2")
        # neuralnetwork.fill_layer("layer2", sigmoid, uniform_xavier_initialization, bias_zeros, sigmoid_derivative)
        # neuralnetwork.save_network('save.pkl')
        # neuralnetwork_copy = NeuralNetwork()
        # neuralnetwork_copy.load_network('save.pkl')
        # print(neuralnetwork_copy.layers[0].name)
        # print(neuralnetwork_copy.layers[0].weight_matrix)

        # neuralnetwork = NeuralNetwork()
        # neuralnetwork.load_network("save.pkl")
        # print(neuralnetwork.layers[0].name)
        # print(neuralnetwork.layers[0].weight_matrix)
        # print(neuralnetwork.layers[1].name)
        # print(neuralnetwork.layers[1].weight_matrix)

        load_config(args.configs)

    except NeuralNetworkError as e:
        logger.error("Error occurred:", e)
        return 84
    except Exception as e:
        logger.error("Error occurred:", e)
        return 84
    return 0


if __name__ == "__main__":
    sys.exit(main())
