from my_torch.utils.activation_functions import softmax_derivation
from my_torch.utils.activation_functions import softmax
from typing import Tuple
from typing import List
from typing import Callable
import numpy as np

from my_torch.core.neural_network import NeuralNetwork
from my_torch.utils.cost_functions import cross_entropy, cross_entropy_derivation
from my_torch.utils.activation_functions import leaky_relu, leaky_relu_derivation
from my_torch.utils.init_functions import uniform_xavier_initialization, bias_zeros

type Generation = list[NeuralNetwork]


class GeneticManager:
    generations: int = 0
    n_childs: int = 4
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
        batch_range=(1, 64),
        layer_range=(1, 4),
        layer_size_range=(3, 512),
    ):
        self.max_generations = max_generations
        self.learning_range = learning_range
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
        return float(
            np.random.uniform(parent.learning_rate - 0.01, parent.learning_rate + 0.01)
        )

    def generate_batch_size(self, parent_range: Tuple[int, int] | None) -> int:
        if parent_range is None:
            return int(np.random.randint(self.batch_range[0], self.batch_range[1]))
        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]
        return int(np.random.randint(parent.batch_size - 1, parent.batch_size + 1))

    def generate_layers(self, parent_range: Tuple[int, int] | None) -> int:
        if parent_range is None:
            return int(np.random.randint(self.layer_range[0], self.layer_range[1]))
        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]
        return int(np.random.randint(len(parent.layers) - 1, len(parent.layers) + 1))

    def generate_layers_size(
        self, layer_idx: int, parent_range: Tuple[int, int] | None
    ) -> int:
        if parent_range is None:
            return int(
                np.random.randint(self.layer_size_range[0], self.layer_size_range[1])
            )
        parent = self.past_generation[
            np.random.randint(parent_range[0], parent_range[1])
        ]
        # If the parent doesn't have this layer, generate randomly
        if layer_idx >= len(parent.layers):
            return int(
                np.random.randint(self.layer_size_range[0], self.layer_size_range[1])
            )
        parent_size = parent.layers[layer_idx].size_output
        min_size = max(self.layer_size_range[0], parent_size - 1)
        max_size = min(self.layer_size_range[1], parent_size + 1)
        return int(np.random.randint(min_size, max_size + 1))

    def create_layers(
        self, nn: NeuralNetwork, parent_range: Tuple[int, int] | None
    ) -> None:
        if parent_range is None:
            num_layers = self.generate_layers(None)
            next_size = self.generate_layers_size(0, None)
            nn.add_input(
                832,
                next_size,
                leaky_relu,
                leaky_relu_derivation,
                uniform_xavier_initialization,
                bias_zeros,
            )
            nn.add_layer(
                next_size,
                leaky_relu,
                leaky_relu_derivation,
                uniform_xavier_initialization,
                bias_zeros,
            )
            for i in range(1, num_layers):
                nn.add_layer(
                    self.generate_layers_size(i, None),
                    leaky_relu,
                    leaky_relu_derivation,
                    uniform_xavier_initialization,
                    bias_zeros,
                )

        else:
            next_size = self.generate_layers_size(0, parent_range)
            nn.add_input(
                832,
                next_size,
                leaky_relu,
                leaky_relu_derivation,
                uniform_xavier_initialization,
                bias_zeros,
            )
            nn.add_layer(
                next_size,
                leaky_relu,
                leaky_relu_derivation,
                uniform_xavier_initialization,
                bias_zeros,
            )
            num_layers = self.generate_layers(parent_range)
            for i in range(1, num_layers):
                nn.add_layer(
                    self.generate_layers_size(i, parent_range),
                    leaky_relu,
                    leaky_relu_derivation,
                    uniform_xavier_initialization,
                    bias_zeros,
                )
        nn.add_layer(
            3,
            softmax,
            softmax_derivation,
            uniform_xavier_initialization,
            bias_zeros,
        )

    def create_new_generation(self) -> Generation:
        new_generation: Generation = []
        for i in range(0, self.n_childs):
            new = NeuralNetwork(
                self.generate_learning_rate(None),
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
                self.past_generation[i].batch_size,
                self.past_generation[i].gradient_clipping,
                self.past_generation[i].loss_function,
                self.past_generation[i].loss_derivation,
            )
            self.create_layers(new, (0, int(self.n_childs / 2)))
            new_generation.append(new)
        for i in range(0, int(self.n_childs / 2) - 1):
            new = NeuralNetwork(
                self.generate_learning_rate((0, int(self.n_childs / 2))),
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
        for nn in gen:
            loss = nn.train_batch(input_data, expected_data, 2)
            print("loss:", loss)
            self.past_generation_losses.append(loss)
        self.past_generation = [
            nn
            for _, nn in sorted(
                zip(self.past_generation_losses, self.past_generation),
                key=lambda x: x[0],
            )
        ]
