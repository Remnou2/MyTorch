import sys
import numpy as np
import json
from typing import Dict, Any, List

from my_torch.core.neural_network import NeuralNetwork
from my_torch.utils.activation_functions import *  # noqa: F403
from my_torch.utils.cost_functions import *  # noqa: F403
from my_torch.utils.init_functions import *  # noqa: F403


def load_config(args: List):
    for config_nb in range(int(len(args) / 2)):
        with open(args[config_nb], "r") as f:
            data: Dict[str, Any] = json.load(f)
        for file_nb in range(int(args[config_nb + 1])):
            nn_data: Dict[str, Any] = data["neural_network"]
            loss_func = globals()[nn_data["loss_function"]]
            loss_deriv = globals()[nn_data[f"{nn_data['loss_function']}_derivation"]]

            nn = NeuralNetwork(
                nn_data["learning_rate"],
                nn_data["lr_decay_type"],
                nn_data["lr_decay_rate"],
                nn_data.get("lr_step_size", 20),
                nn_data["batch_size"],
                nn_data["gradient_clipping"],
                loss_func,
                loss_deriv,
            )

            weight_init_func = globals()[nn_data["weight_initialization_function"]]
            bias_init_func = globals()[nn_data["bias_initialization_function"]]

            nn.add_input(
                nn_data["input_size"],
                nn_data["layers"][0]["size"],
                globals()[nn_data["layers"][0]["activation_function"]],
                globals()[
                    nn_data["layers"][0][
                        f"{nn_data['layers'][0]['activation_function']}_derivation"
                    ]
                ],
                weight_init_func,
                bias_init_func,
            )
            for layer in nn_data["layers"][1:]:
                nn.add_layer(
                    layer["size"],
                    globals()[layer["activation_function"]],
                    globals()[layer[f"{layer['activation_function']}_derivation"]],
                    weight_init_func,
                    bias_init_func,
                )
            nn.save_network(f"basic_network_{file_nb}.nn")
