import sys
import pickle
import numpy
import argparse
from core.logger import logger
# from save import load_neuron, save_neuron, load_layer, save_layer
# from neuron import create_neuron, train_model, test_dataset
# from core.layer import create_layer, test_layer, train_layer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="./my_torch_generator",
        add_help=True,
    )
    parser.add_argument(
        "configs",
        nargs="+",
        metavar="config_file nb",
        help="Configuration file and number of networks to generate in pairs."
    )

    args = parser.parse_args()

    if len(args.configs) % 2 != 0:
        logger.error("Arguments must be in pairs: config_file nb [config_file nb...]")
    return args


def main() -> int:
    # dataset_and = [[0, 0, 0],
    #            [0, 1, 0],
    #            [1, 0, 0],
    #            [1, 1, 1]]
    # dataset_xor = [[0, 0, 0],
    #                [0, 1, 1],
    #                [1, 0, 1],
    #                [1, 1, 0]]
    # neuron = create_neuron(2)
    # # neuron = load_neuron()
    # # train_model(neuron, dataset_and, 1000)
    # # test_dataset(neuron, dataset_and)
    # # create_layer(2, 2, 'hidden.pkl')
    # # create_layer(1, 2, 'output.pkl')
    # train_layer(dataset_and, 1000)
    # test_layer(dataset_and)
    try:
        args: argparse.Namespace = parse_args()
        print(args.configs)
    except Exception as e:
        logger.error("Error occurred:", e)
        return 84


if __name__ == "__main__":
    sys.exit(main())
