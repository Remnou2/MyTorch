import sys
import numpy as np
import argparse

from generator.core.logger import logger
from generator.core.load_config import load_config
from my_torch.core.neural_network import NeuralNetworkError
from my_torch.core.neural_network import NeuralNetwork
from my_torch.utils.activation_functions import sigmoid, sigmoid_derivation
from my_torch.utils.init_functions import uniform_xavier_initialization, bias_zeros
from my_torch.utils.cost_functions import mse, mse_derivation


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
        load_config(args.configs)

    except NeuralNetworkError as e:
        logger.error("Error occurred: %s", e)
        return 84
    except Exception as e:
        logger.error("Error occurred: %s", e)
        return 84
    return 0


if __name__ == "__main__":
    sys.exit(main())
