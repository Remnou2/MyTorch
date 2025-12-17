import sys
import numpy as np
import argparse
import json
from typing import Dict, Any

from generator.core.logger import logger
from generator.core.load_config import load_config
from generator.core.genetics import GeneticManager
from my_torch.core.neural_network import NeuralNetworkError
from my_torch.core.neural_network import NeuralNetwork
from my_torch.utils.activation_functions import *  # noqa: F403
from my_torch.utils.init_functions import *  # noqa: F403
from my_torch.utils.cost_functions import *  # noqa: F403
from analyzer.core.convert_chess import load_chess_file_13B


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="./my_torch_generator",
        usage="./my_torch_generator [--genetics base_config nb_generations] OR [config_file_1 nb_1 ...]",
        add_help=True,
    )
    parser.add_argument(
        "--genetics",
        action="store_true",
        help="Enable genetics generation of hyperparameters",
    )
    parser.add_argument(
        "configs",
        nargs="+",
        metavar="config_file nb",
        help="Configuration file and number (or nb_generations if --genetics is used).",
    )

    args = parser.parse_args()

    if args.genetics:
        if len(args.configs) != 2:
            logger.error(
                "Genetics mode requires exactly 2 arguments: base_config nb_generations"
            )
            sys.exit(84)
    else:
        if len(args.configs) % 2 != 0:
            logger.error(
                "Arguments must be in pairs: config_file nb [config_file nb...]"
            )
            sys.exit(84)

    return args


def load_genetics_config(config_file: str, nb_generations: int) -> None:
    genetic_manager = GeneticManager(max_generations=nb_generations)

    logger.info("="*60)
    logger.info("GENETIC ALGORITHM TRAINING")
    logger.info(f"Generations: {nb_generations}")
    logger.info(f"Population size: {genetic_manager.n_childs}")
    logger.info("="*60)

    generation = genetic_manager.create_new_generation()
    logger.info("Loading dataset...")
    input, output = load_chess_file_13B("./dataset/10kdata.txt")
    logger.info(f"Dataset loaded: {len(input)} samples")

    for gen_idx in range(0, genetic_manager.max_generations):
        logger.info("\n" + "="*60)
        logger.info(f"GENERATION {gen_idx + 1}/{genetic_manager.max_generations}")
        logger.info("="*60)

        genetic_manager.run_generation(generation, input, output)
        generation = genetic_manager.evolute_new_generation()
        
        logger.info("\n" + "-"*60)
        logger.info("GENERATION SUMMARY:")
        logger.info(
            f"Best network: "
            f"lr={generation[0].learning_rate:.4f}, "
            f"batch_size={generation[0].batch_size}, "
            f"gradient_clipping={generation[0].gradient_clipping:.2f}"
        )
        logger.info(f"Best loss: {genetic_manager.past_generation_losses[0]:.6f}")
        logger.info(f"Worst loss: {genetic_manager.past_generation_losses[-1]:.6f}")
        avg_loss = sum(genetic_manager.past_generation_losses) / len(genetic_manager.past_generation_losses)
        logger.info(f"Average loss: {avg_loss:.6f}")
        logger.info("-"*60)

    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE!")
    logger.info(f"Saving best network to: genetics_network_1.nn")
    logger.info("="*60)
    generation[0].save_network("genetics_network_1.nn")


def main() -> int:
    try:
        args: argparse.Namespace = parse_args()

        if args.genetics:
            config_file = args.configs[0]
            nb_generations = int(args.configs[1])
            logger.info(
                f"Running genetics mode: {nb_generations} generations from {config_file}"
            )
            load_genetics_config(config_file, nb_generations)
        else:
            load_config(args.configs)

    except NeuralNetworkError as e:
        logger.error("Error occurred: %s", e)
        return 84
    return 0


if __name__ == "__main__":
    sys.exit(main())
