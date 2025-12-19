from my_torch.utils.activation_functions import softmax_derivation
from my_torch.utils.activation_functions import softmax
from typing import Tuple
from typing import List
from typing import Callable
import numpy as np

from my_torch.core.neural_network import NeuralNetwork
from my_torch.utils.cost_functions import cross_entropy, cross_entropy_derivation
from my_torch.utils.activation_functions import leaky_relu, leaky_relu_derivation
from my_torch.utils.init_functions import he_initialization, bias_zeros
from generator.core.logger import logger

type Generation = list[NeuralNetwork]


class GeneticManager:
    generations: int = 0
    n_childs: int = 40
    max_generations: int
    past_generation: Generation
    past_generation_losses: List[float]
    learning_range: Tuple[float, float]
    batch_range: Tuple[int, int]
    layer_range: Tuple[int, int]
    layer_size_range: Tuple[int, int]

    def __init__(
        self,
        max_generations: int = 0,
        learning_range=(0.001, 0.1),
        lr_decay_type_range=["step", "inverse_time", "exponential"],
        lr_decay_rate_range=(0.00001, 0.001),
        lr_step_size_range=(1, 40),
        batch_range=(1, 64),
        layer_range=(1, 4),
        layer_size_range=(3, 512),
    ):
        self.max_generations = max_generations
        self.learning_range = learning_range
        self.lr_decay_type_range = lr_decay_type_range
        self.lr_decay_rate_range = lr_decay_rate_range
        self.lr_step_size_range = lr_step_size_range
        self.batch_range = batch_range
        self.layer_range = layer_range
        self.layer_size_range = layer_size_range
        self.past_generation = []
        self.past_generation_losses = []

    def generate_learning_rate(self, parent_range: Tuple[int, int] | None) -> float:
        if parent_range is None:
            return float(
                np.random.uniform(self.learning_range[0], self.learning_range[1])
            )
        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]
        min_lr = max(self.learning_range[0], parent.learning_rate - 0.01)
        max_lr = min(self.learning_range[1], parent.learning_rate + 0.01)
        return float(np.random.uniform(min_lr, max_lr))

    def generate_decay_type(self, parent_range: Tuple[int, int] | None) -> str:
        if parent_range is None:
            return self.lr_decay_type_range[np.random.randint(0, 3)]

        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]
        return parent.lr_decay_type

    def generate_decay_rate(self, parent_range: Tuple[int, int] | None) -> float:
        if parent_range is None:
            return float(
                np.random.uniform(self.lr_decay_rate_range[0], self.lr_decay_rate_range[1])
            )
        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]
        min_lr_decay_rate = max(self.lr_decay_rate_range[0], parent.lr_decay_rate - 0.01)
        max_lr_decay_rate = min(self.lr_decay_rate_range[1], parent.lr_decay_rate + 0.01)
        return float(np.random.uniform(min_lr_decay_rate, max_lr_decay_rate))

    def generate_step_size(self, parent_range: Tuple[int, int] | None) -> int:
        if parent_range is None:
            return int(
                np.random.randint(self.lr_step_size_range[0], self.lr_step_size_range[1])
            )
        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]
        min_lr_step_size = max(self.lr_step_size_range[0], parent.lr_step_size - 0.01)
        max_lr_step_size = min(self.lr_step_size_range[1], parent.lr_step_size + 0.01)
        if min_lr_step_size >= max_lr_step_size:
            min_lr_step_size = self.lr_step_size_range[0]
            max_lr_step_size = self.lr_step_size_range[1]
        return int(np.random.randint(min_lr_step_size, max_lr_step_size + 1))

    def generate_batch_size(self, parent_range: Tuple[int, int] | None) -> int:
        if parent_range is None:
            return int(np.random.randint(self.batch_range[0], self.batch_range[1]))
        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]
        min_batch = max(self.batch_range[0], parent.batch_size - 1)
        max_batch = min(self.batch_range[1], parent.batch_size + 1)
        if min_batch >= max_batch:
            min_batch = self.batch_range[0]
            max_batch = self.batch_range[1]
        return int(np.random.randint(min_batch, max_batch + 1))

    def generate_layers(self, parent_range: Tuple[int, int] | None) -> int:
        if parent_range is None:
            return int(np.random.randint(self.layer_range[0], self.layer_range[1] + 1))
        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]
        min_layers = max(self.layer_range[0], len(parent.layers) - 1)
        max_layers = min(self.layer_range[1], len(parent.layers) + 1)
        if min_layers >= max_layers:
            min_layers = self.layer_range[0]
            max_layers = self.layer_range[1]
        return int(np.random.randint(min_layers, max_layers + 1))

    def generate_layers_size(
        self, layer_idx: int, parent_range: Tuple[int, int] | None, previous_size: int | None = None
    ) -> int:
        if parent_range is None:
            max_allowed = self.layer_size_range[1] if previous_size is None else min(self.layer_size_range[1], previous_size)

            if max_allowed <= self.layer_size_range[0]:
                max_allowed = self.layer_size_range[0] + 1
            return int(
                np.random.randint(self.layer_size_range[0], max_allowed)
            )
        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]

        if layer_idx >= len(parent.layers):
            max_allowed = self.layer_size_range[1] if previous_size is None else min(self.layer_size_range[1], previous_size)

            if max_allowed <= self.layer_size_range[0]:
                max_allowed = self.layer_size_range[0] + 1
            return int(
                np.random.randint(self.layer_size_range[0], max_allowed)
            )
        parent_size = parent.layers[layer_idx].size_output
        min_size = max(self.layer_size_range[0], parent_size - 1)
        max_size = min(self.layer_size_range[1], parent_size + 1)

        if previous_size is not None:
            max_size = min(max_size, previous_size)
        if min_size >= max_size:
            min_size = self.layer_size_range[0]
            max_size = self.layer_size_range[1] if previous_size is None else min(self.layer_size_range[1], previous_size)

            if max_size <= min_size:
                max_size = min_size + 1
        return int(np.random.randint(min_size, max_size + 1))

    def create_layers(
        self, nn: NeuralNetwork, parent_range: Tuple[int, int] | None
    ) -> None:
        if parent_range is None:
            num_layers = self.generate_layers(None)
            next_size = self.generate_layers_size(0, None, 832)
            nn.add_input(
                832,
                next_size,
                leaky_relu,
                leaky_relu_derivation,
                he_initialization,
                bias_zeros,
            )
            nn.add_layer(
                next_size,
                leaky_relu,
                leaky_relu_derivation,
                he_initialization,
                bias_zeros,
            )
            previous_size = next_size
            for i in range(1, num_layers):
                layer_size = self.generate_layers_size(i, None, previous_size)
                nn.add_layer(
                    layer_size,
                    leaky_relu,
                    leaky_relu_derivation,
                    he_initialization,
                    bias_zeros,
                )
                previous_size = layer_size

        else:
            next_size = self.generate_layers_size(0, parent_range, 832)
            nn.add_input(
                832,
                next_size,
                leaky_relu,
                leaky_relu_derivation,
                he_initialization,
                bias_zeros,
            )
            nn.add_layer(
                next_size,
                leaky_relu,
                leaky_relu_derivation,
                he_initialization,
                bias_zeros,
            )
            num_layers = self.generate_layers(parent_range)
            previous_size = next_size
            for i in range(1, num_layers):
                layer_size = self.generate_layers_size(i, parent_range, previous_size)
                nn.add_layer(
                    layer_size,
                    leaky_relu,
                    leaky_relu_derivation,
                    he_initialization,
                    bias_zeros,
                )
                previous_size = layer_size
        nn.add_layer(
            3,
            softmax,
            softmax_derivation,
            he_initialization,
            bias_zeros,
        )

    def create_new_generation(self) -> Generation:
        new_generation: Generation = []
        for i in range(0, self.n_childs):
            new = NeuralNetwork(
                self.generate_learning_rate(None),
                self.generate_decay_type(None),
                self.generate_decay_rate(None),
                self.generate_step_size(None),
                self.generate_batch_size(None),
                1.0,
                cross_entropy,
                cross_entropy_derivation,
            )
            self.create_layers(new, None)
            new_generation.append(new)
        return new_generation

    def evolute_new_generation(self) -> Generation:
        new_generation: Generation = []
        for i in range(0, int(self.n_childs / 2)):
            new = NeuralNetwork(
                self.past_generation[i].learning_rate,
                self.past_generation[i].lr_decay_type,
                self.past_generation[i].lr_decay_rate,
                self.past_generation[i].lr_step_size,
                self.past_generation[i].batch_size,
                self.past_generation[i].gradient_clipping,
                self.past_generation[i].loss_function,
                self.past_generation[i].loss_derivation,
            )
            self.create_layers(new, (0, int(self.n_childs / 2)))
            new_generation.append(new)
        for i in range(0, int(self.n_childs / 2)):
            new = NeuralNetwork(
                self.generate_learning_rate((0, int(self.n_childs / 2))),
                self.generate_decay_type((0, int(self.n_childs / 2))),
                self.generate_decay_rate((0, int(self.n_childs / 2))),
                self.generate_step_size((0, int(self.n_childs / 2))),
                self.generate_batch_size((0, int(self.n_childs / 2))),
                self.past_generation[i].gradient_clipping,
                self.past_generation[i].loss_function,
                self.past_generation[i].loss_derivation,
            )
            self.create_layers(new, (0, int(self.n_childs / 2)))
            new_generation.append(new)
        return new_generation

    def run_generation(self, gen: Generation, input_data, expected_data):
        self.past_generation = gen
        self.past_generation_losses = []

        logger.info(f"Training {len(gen)} networks in population...")

        for idx, nn in enumerate(gen):
            logger.info(f"\n  Network {idx + 1}/{len(gen)}:")
            logger.info(f"    - Learning rate: {nn.learning_rate:.4f}")
            logger.info(f"    - Learning rate Decay Type: {nn.lr_decay_type}")
            logger.info(f"    - Learning rate Decay Rate: {nn.lr_decay_rate:.4f}")
            logger.info(f"    - Learning rate Decay Step Size: {nn.lr_step_size}")
            logger.info(f"    - Batch size: {nn.batch_size}")
            logger.info(f"    - Layers: {len(nn.layers)}")
            logger.info(
                f"    - Architecture: {' -> '.join([str(layer.size_output) for layer in nn.layers])}"
            )
            logger.info(f"    Training...")

            loss = nn.train_batch(input_data, expected_data, 2)
            self.past_generation_losses.append(loss)

            logger.info(f"    Final loss: {loss:.6f}")

        # Sort by loss (best first)
        self.past_generation = [
            nn
            for _, nn in sorted(
                zip(self.past_generation_losses, self.past_generation),
                key=lambda x: x[0],
            )
        ]
        self.past_generation_losses.sort()

        logger.info("\n  Ranking networks by performance...")
        for idx, loss in enumerate(self.past_generation_losses):
            logger.info(f"    #{idx + 1}: loss = {loss:.6f}")
