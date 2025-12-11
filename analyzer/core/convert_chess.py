import sys
import numpy as np
import argparse
from typing import Dict, List, Tuple

def load_chess_file(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    BLACK_PIECE: Dict[str, float] = {
        "p": 1/7,
        "r": 2/7,
        "n": 3/7,
        "b": 4/7,
        "q": 5/7,
        "k": 6/7
    }
    WHITE_PIECE: Dict[str, float] = {
        "P": 1/7,
        "R": 2/7,
        "N": 3/7,
        "B": 4/7,
        "Q": 5/7,
        "K": 6/7
    }

    OUTPUTS: Dict[str, List[float]] = {
        "Checkmate": [1, 0, 0],
        "Check":     [0, 1, 0],
        "Nothing":   [0, 0, 1],
    }

    inputs: List[np.ndarray] = []
    outputs: List[np.ndarray] = []
    with open(filepath, "r") as file:
        for game in file:
            black_board: List = []
            white_board: List = []
            words = game.split()

            detected_state = "Nothing"
            if "Checkmate" in words:
                detected_state = "Checkmate"
            elif "Check" in words:
                detected_state = "Check"
            outputs.append(OUTPUTS[detected_state])

            board_str: List[str] = words[0].split("/")
            for line in board_str:
                for piece in line:
                    if piece in WHITE_PIECE.keys():
                        white_board.append(WHITE_PIECE[piece])
                        black_board.append(7/7)
                    elif piece in BLACK_PIECE.keys():
                        black_board.append(BLACK_PIECE[piece])
                        white_board.append(7/7)
                    else:
                        white_board.extend([7/7] * int(piece))
                        black_board.extend([7/7] * int(piece))
            black_board.extend(white_board)
            boards: np.ndarray = np.array(black_board)
            inputs.append(boards)
        inputs = np.array(inputs)
        outputs = np.array(outputs)
    return inputs, outputs
