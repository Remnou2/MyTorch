import sys
import argparse
from analyzer.core.logger import logger
from my_torch.core.neural_network import NeuralNetwork


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="./my_torch_analyzer",
        usage="./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE",
        add_help=True,
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--predict",
        action="store_true",
        help="Launch the neural network in prediction mode. Each chessboard in FILE must contain inputs to send to the neural network in FEN notation, and optionally an expected output.",
    )
    mode_group.add_argument(
        "--train",
        action="store_true",
        help="Launch the neural network in training mode. Each chessboard in FILE must contain inputs to send to the neural network in FEN notation and the expected output separated by space. If specified, the newly trained neural network will be saved in SAVEFILE. Otherwise, it will be saved in the original LOADFILE.",
    )
    parser.add_argument(
        "--save",
        metavar="SAVEFILE",
        type=str,
        help="Save neural network into SAVEFILE. Only works in train mode.",
    )

    parser.add_argument(
        "LOADFILE", type=str, help="File containing an artificial neural network"
    )
    parser.add_argument("CHESSFILE", type=str, help="File containing chessboards")

    args = parser.parse_args()
    if args.save and not args.train:
        logger.error("--save can only be used with --train mode")
    return args


def main() -> int:
    try:
        args: argparse.Namespace = parse_args()
        network: NeuralNetwork = NeuralNetwork.load_network(args.LOADFILE)
        # network.forward()
    except Exception as e:
        logger.error("Error occurred:", e)
        return 84
    return 0


if __name__ == "__main__":
    sys.exit(main())
