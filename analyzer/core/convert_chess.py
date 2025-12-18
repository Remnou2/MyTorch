import sys
import numpy as np
import argparse
from typing import Dict, List, Tuple

OUTPUTS: Dict[str, List[float]] = {
    "Checkmate": [1, 0, 0],
    "Check": [0, 1, 0],
    "Nothing": [0, 0, 1],
}


def load_chess_file_13B(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    ALL_PIECES: str = "prnbqkPRNBQK"
    CHESS_SIZE: int = 8 * 8
    NUMBER_BOARDS: int = 13

    inputs_list: List[np.ndarray] = []
    outputs_list: List[List[float]] = []
    with open(filepath, "r") as file:
        for game in file:
            words = game.split()

            detected_state = None
            if "Checkmate" in words:
                detected_state = "Checkmate"
            elif "Check" in words:
                detected_state = "Check"
            elif "Nothing" in words:
                detected_state = "Nothing"
            if detected_state is not None:
                outputs_list.append(OUTPUTS[detected_state])

            index: int = 0
            boards_pieces: List[List[float]] = [
                [0.0 for _ in range(CHESS_SIZE)] for _ in range(NUMBER_BOARDS)
            ]
            for piece in words[0]:
                if piece == "/":
                    continue
                if piece in ALL_PIECES:
                    boards_pieces[ALL_PIECES.index(piece)][index] = 1.0
                    index += 1
                else:
                    for i in range(int(piece)):
                        boards_pieces[-1][index] = 1.0
                        index += 1

            for i in range(1, NUMBER_BOARDS):
                boards_pieces[0].extend(boards_pieces[i])
            boards: np.ndarray = np.array(boards_pieces[0], dtype=np.float32)
            inputs_list.append(boards)

    return np.array(inputs_list, dtype=np.float32), np.array(outputs_list, dtype=np.float32)


def load_chess_file_2B(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    BLACK_PIECE: Dict[str, float] = {
        "p": 1 / 7,
        "r": 2 / 7,
        "n": 3 / 7,
        "b": 4 / 7,
        "q": 5 / 7,
        "k": 6 / 7,
    }
    WHITE_PIECE: Dict[str, float] = {
        "P": 1 / 7,
        "R": 2 / 7,
        "N": 3 / 7,
        "B": 4 / 7,
        "Q": 5 / 7,
        "K": 6 / 7,
    }

    inputs_list: List[np.ndarray] = []
    outputs_list: List[List[float]] = []
    with open(filepath, "r") as file:
        for game in file:
            black_board: List[float] = []
            white_board: List[float] = []
            words = game.split()

            detected_state = None
            if "Checkmate" in words:
                detected_state = "Checkmate"
            elif "Check" in words:
                detected_state = "Check"
            elif "Nothing" in words:
                detected_state = "Nothing"
            if detected_state is not None:
                outputs_list.append(OUTPUTS[detected_state])

            board_str: List[str] = words[0].split("/")
            for line in board_str:
                for piece in line:
                    if piece in WHITE_PIECE.keys():
                        white_board.append(WHITE_PIECE[piece])
                        black_board.append(7 / 7)
                    elif piece in BLACK_PIECE.keys():
                        black_board.append(BLACK_PIECE[piece])
                        white_board.append(7 / 7)
                    else:
                        white_board.extend([7 / 7] * int(piece))
                        black_board.extend([7 / 7] * int(piece))
            black_board.extend(white_board)
            boards: np.ndarray = np.array(black_board, dtype=np.float32)
            inputs_list.append(boards)
    return np.array(inputs_list, dtype=np.float32), np.array(outputs_list, dtype=np.float32)
