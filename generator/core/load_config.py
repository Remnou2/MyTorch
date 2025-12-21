import sys
import numpy as np
import json
from typing import Dict, Any, List

from my_torch.core.neural_network import NeuralNetwork
from my_torch.utils.activation_functions import *  # noqa: F403
from my_torch.utils.cost_functions import *  # noqa: F403
from my_torch.utils.init_functions import *  # noqa: F403
from generator.core.logger import logger


def load_config(args: List):
    for config_nb in range(int(len(args) / 2)):
        config_idx = config_nb * 2
        try:
            with open(args[config_idx], "r") as f:
                data: Dict[str, Any] = json.load(f)
        except FileNotFoundError:
            logger.error(f"Config file not found: {args[config_idx]}")
            sys.exit(84)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in config file: {e}")
            sys.exit(84)

        for file_nb in range(int(args[config_idx + 1])):
            try:
                nn_data: Dict[str, Any] = data["neural_network"]

                loss_func_name = nn_data.get("loss_function", "mse")
                loss_func = globals()[loss_func_name]
                loss_deriv = globals()[f"{loss_func_name}_derivation"]

                nn = NeuralNetwork(
                    nn_data.get("learning_rate", 0.1),
                    nn_data.get("lr_decay_type", "step"),
                    nn_data.get("lr_decay_rate", 0.9),
                    nn_data.get("lr_step_size", 20),
                    nn_data.get("batch_size", 32),
                    nn_data.get("gradient_clipping", 10.0),
                    loss_func,
                    loss_deriv,
                )

                weight_init_func = globals()[
                    nn_data.get("weight_initialization_function", "he_initialization")
                ]
                bias_init_func = globals()[
                    nn_data.get("bias_initialization_function", "bias_zeros")
                ]

                layers = nn_data["layers"]

                if "input_size" in layers[0]:
                    first_layer = layers[0]
                    nn.add_input(
                        first_layer["input_size"],
                        first_layer["output_size"],
                        globals()[first_layer["activation_function"]],
                        globals()[f"{first_layer['activation_function']}_derivation"],
                        weight_init_func,
                        bias_init_func,
                    )
                    for layer in layers[1:]:
                        nn.add_layer(
                            layer["output_size"],
                            globals()[layer["activation_function"]],
                            globals()[f"{layer['activation_function']}_derivation"],
                            weight_init_func,
                            bias_init_func,
                        )
                else:
                    if "input_size" not in nn_data:
                        raise KeyError("Missing 'input_size' in neural_network config")

                    first_layer = layers[0]
                    nn.add_input(
                        nn_data["input_size"],
                        first_layer["size"],
                        globals()[first_layer["activation_function"]],
                        globals()[f"{first_layer['activation_function']}_derivation"],
                        weight_init_func,
                        bias_init_func,
                    )
                    for layer in layers[1:]:
                        nn.add_layer(
                            layer["size"],
                            globals()[layer["activation_function"]],
                            globals()[f"{layer['activation_function']}_derivation"],
                            weight_init_func,
                            bias_init_func,
                        )

                logger.info(f"Created network from config: {args[config_idx]}")
                logger.info(f"Network architecture: {nn}")
                nn.save_network(f"basic_network_{file_nb}.nn")
                logger.info(f"Saved network to: basic_network_{file_nb}.nn")

            except KeyError as e:
                logger.error(f"Missing required field in config: {e}")
                sys.exit(84)
            except Exception as e:
                logger.error(f"Error creating network: {e}")
                sys.exit(84)
