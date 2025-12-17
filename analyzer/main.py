import sys
import argparse
import numpy as np
from typing import Tuple
from analyzer.core.logger import logger
from my_torch.core.neural_network import NeuralNetwork
from analyzer.core.convert_chess import load_chess_file_13B, OUTPUTS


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
        neural: NeuralNetwork = NeuralNetwork.load_network(args.LOADFILE)

        inputs: np.ndarray = np.array([])
        outputs: np.ndarray = np.array([])
        inputs, outputs = load_chess_file_13B(args.CHESSFILE)

        if args.train:
            # test_inputs, test_outputs = load_chess_file_13B("dataset_unseen9k")

            print(f"Training dataset: {len(inputs)} samples")
            # print(f"Test dataset: {len(test_inputs)} samples")
            print(f"Learning rate: {neural.learning_rate}")

            # neural.train_batch(inputs, outputs, 100, test_inputs, test_outputs)
            neural.train_batch(inputs, outputs, 100, None, None)
            neural.save_network("training_network.nn")
            print("\nNetwork saved!")

            if args.save:
                neural.save_network(args.save)
                print("\nNetwork saved!")

        if args.predict:
            labels = list(OUTPUTS.keys())

            for i, board_input in enumerate(inputs):
                prediction = neural.forward(board_input)
                predicted_class = np.argmax(prediction)
                predicted_label = labels[predicted_class]
                confidence = prediction[predicted_class] * 100

                if len(outputs) > 0 and i < len(outputs):
                    expected_class = np.argmax(outputs[i])
                    expected_label = labels[expected_class]
                    is_correct = "OK" if predicted_class == expected_class else "KO"
                    print(
                        f"Board {i + 1}: Predicted={predicted_label} ({confidence:.1f}%) -> Expected={expected_label} {is_correct}"
                    )
                else:
                    print(
                        f"Board {i + 1}: Predicted={predicted_label} (confidence: {confidence:.1f}%)"
                    )

            if len(outputs) > 0:
                correct = sum(
                    1
                    for i in range(len(inputs))
                    if np.argmax(neural.forward(inputs[i])) == np.argmax(outputs[i])
                )
                accuracy = (correct / len(inputs)) * 100
                print(f"\nOverall Accuracy: {correct}/{len(inputs)} ({accuracy:.2f}%)")

    except Exception as e:
        logger.error("Error occurred:", e)
        return 84
    return 0


if __name__ == "__main__":
    sys.exit(main())
