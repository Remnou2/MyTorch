"""Neural network implementation with training, prediction, and persistence.

This module provides a fully-featured neural network with support for:
- Multiple layers with customizable activation functions
- Batch and single-sample training
- Learning rate scheduling (step, exponential, inverse_time decay)
- Early stopping with patience
- Gradient clipping
- Model persistence (save/load)
"""

from typing import Callable, List, Tuple
import numpy as np
import pickle
from my_torch.core.layer import Layer
from my_torch.utils import activation_functions, cost_functions, init_functions


class NeuralNetworkError(Exception):
    """Exception raised for neural network configuration errors."""

    pass


class NeuralNetwork:
    """A fully-connected feedforward neural network.

    The NeuralNetwork class manages multiple layers, handles training with
    various optimization strategies, and provides utilities for model persistence.

    Attributes:
        size: Number of layers in the network
        layers: List of Layer objects
        learning_rate: Current learning rate
        initial_lr: Initial learning rate (for decay calculations)
        lr_decay_type: Type of learning rate decay ('step', 'exponential', 'inverse_time', or None)
        lr_decay_rate: Rate of learning rate decay
        lr_step_size: Steps between learning rate updates (for step decay)
        min_learning_rate: Minimum learning rate threshold
        batch_size: Number of samples per training batch
        gradient_clipping: Maximum absolute gradient value
        loss_function: Loss function for computing error
        loss_derivation: Derivative of loss function
        total_epochs: Total number of training epochs completed
        best_loss: Best loss achieved (for early stopping)
        epochs_without_improvement: Consecutive epochs without improvement

    Example:
        >>> from my_torch.core.neural_network import NeuralNetwork
        >>> from my_torch.utils.activation_functions import relu, relu_derivation, sigmoid, sigmoid_derivation
        >>> from my_torch.utils.cost_functions import mse, mse_derivation
        >>> from my_torch.utils.init_functions import he_initialization, bias_zeros
        >>>
        >>> # Create a network for XOR problem
        >>> nn = NeuralNetwork(
        ...     learning_rate=0.1,
        ...     lr_decay_type="step",
        ...     lr_decay_rate=0.9,
        ...     lr_step_size=100,
        ...     batch_size=4,
        ...     gradient_clipping=10.0,
        ...     loss_func=mse,
        ...     loss_deriv=mse_derivation
        ... )
        >>>
        >>> # Add layers
        >>> nn.add_input(2, 4, relu, relu_derivation, he_initialization, bias_zeros)
        >>> nn.add_layer(1, sigmoid, sigmoid_derivation, he_initialization, bias_zeros)
        >>>
        >>> # Train
        >>> X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        >>> y = np.array([[0], [1], [1], [0]])
        >>> nn.train_batch(X, y, epochs=1000)
    """

    def __init__(
        self,
        learning_rate: float,
        lr_decay_type: str,
        lr_decay_rate: float,
        lr_step_size: int,
        batch_size: int,
        gradient_clipping: float,
        loss_func: Callable[[np.ndarray, np.ndarray], float],
        loss_deriv: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ):
        """Initialize a neural network.

        Args:
            learning_rate: Initial learning rate for gradient descent
            lr_decay_type: Type of learning rate decay ('step', 'exponential', 'inverse_time')
            lr_decay_rate: Decay rate for learning rate scheduling
            lr_step_size: Number of epochs between decay steps (for 'step' decay)
            batch_size: Number of samples per training batch
            gradient_clipping: Maximum absolute gradient value to prevent exploding gradients
            loss_func: Loss function (e.g., mse, cross_entropy)
            loss_deriv: Derivative of loss function for backpropagation
        """
        self.size: int = 0
        self.layers: List[Layer] = []

        self.learning_rate: float = learning_rate
        self.initial_lr: float = learning_rate

        self.lr_decay_type: str = lr_decay_type
        self.lr_decay_rate: float = lr_decay_rate
        self.lr_step_size: int = lr_step_size
        self.min_learning_rate: float = 1e-6

        self.batch_size: int = batch_size
        self.gradient_clipping: float = gradient_clipping

        self.loss_function: Callable[[np.ndarray, np.ndarray], float] = loss_func
        self.loss_derivation: Callable[[np.ndarray, np.ndarray], np.ndarray] = (
            loss_deriv
        )
        self.total_epochs: int = 0
        self.best_loss: float = float("inf")
        self.epochs_without_improvement: int = 0

    def __repr__(self) -> str:
        lines = ["NeuralNetwork("]
        lines.append(f"  learning_rate={self.learning_rate},")
        lines.append(f"  batch_size={self.batch_size},")
        lines.append(f"  gradient_clipping={self.gradient_clipping},")
        lines.append(f"  layers={self.size},")
        lines.append("  architecture=[")
        for i, layer in enumerate(self.layers):
            layer_type = (
                "input" if i == 0 else "hidden" if i < self.size - 1 else "output"
            )
            lines.append(
                f"    Layer {i} ({layer_type}): {layer.size_input} -> {layer.size_output}"
            )
        lines.append("  ]")
        lines.append(")")
        return "\n".join(lines)

    def save_network(self, filename="model.pkl") -> None:
        """Save the neural network to a file using pickle.

        Args:
            filename: Path to save the network (default: 'model.pkl')
        """
        network = {"network": self}
        with open(filename, "wb") as f:
            pickle.dump(network, f)

    def add_input(
        self,
        size_input: int,
        size_neurons: int,
        activation_func: Callable[[np.ndarray], np.ndarray],
        derivation_func: Callable[[np.ndarray], np.ndarray],
        weight_func: Callable[[int, int], np.ndarray],
        bias_func: Callable[[int], np.ndarray],
    ) -> None:
        """Add the input layer to the network.

        This must be called first before adding any other layers.

        Args:
            size_input: Number of input features
            size_neurons: Number of neurons in this layer
            activation_func: Activation function (e.g., relu, sigmoid)
            derivation_func: Derivative of activation function
            weight_func: Weight initialization function (e.g., he_initialization)
            bias_func: Bias initialization function (e.g., bias_zeros)

        Raises:
            NeuralNetworkError: If an input layer already exists
        """
        if self.layers:
            raise NeuralNetworkError("Error: multiple inputs layers.")
        layer = Layer(size_input, size_neurons)
        layer.fill(activation_func, derivation_func, weight_func, bias_func)
        self.layers.append(layer)
        self.size += 1

    def add_layer(
        self,
        size: int,
        activation_func: Callable[[np.ndarray], np.ndarray],
        derivation_func: Callable[[np.ndarray], np.ndarray],
        weight_func: Callable[[int, int], np.ndarray],
        bias_func: Callable[[int], np.ndarray],
    ) -> None:
        """Add a hidden or output layer to the network.

        Layers are added sequentially. The input size is automatically determined
        from the previous layer's output size.

        Args:
            size: Number of neurons in this layer
            activation_func: Activation function (e.g., relu, sigmoid, softmax)
            derivation_func: Derivative of activation function
            weight_func: Weight initialization function (e.g., he_initialization)
            bias_func: Bias initialization function (e.g., bias_zeros)

        Raises:
            NeuralNetworkError: If no input layer exists yet
        """
        if self.layers:
            last_layer = self.layers[-1]
            layer = Layer(last_layer.size_output, size)
            layer.fill(activation_func, derivation_func, weight_func, bias_func)
            self.layers.append(layer)
            self.size += 1
        else:
            raise NeuralNetworkError("Error: no previous layer.")

    @staticmethod
    def load_network(filename="model.pkl") -> "NeuralNetwork":
        """Load a neural network from a file.

        Args:
            filename: Path to the saved network file (default: 'model.pkl')

        Returns:
            Loaded NeuralNetwork instance
        """
        with open(filename, "rb") as f:
            neuralnetwork = pickle.load(f)
        return neuralnetwork["network"]

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """Perform forward propagation through all layers.

        Args:
            input_data: Input array of shape (size_input,) or (batch_size, size_input)

        Returns:
            Network output after passing through all layers
        """
        output: np.ndarray = input_data
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward_propagation(self, expected: np.ndarray) -> None:
        """Perform backward propagation for a single sample.

        Computes gradients layer-by-layer from output to input and updates weights.

        Args:
            expected: Expected output values for the current sample
        """
        for i in range(self.size):
            layer = self.layers[self.size - 1 - i]
            if i == 0:
                layer.error_output(expected, self.loss_derivation)
            else:
                next_layer = self.layers[self.size - i]
                layer.error_hidden(next_layer.error, next_layer.weight_matrix)
            layer.backward(self.learning_rate)
        return

    def backward_propagation_batch(self, loss: np.ndarray) -> None:
        """Perform backward propagation for a batch of samples.

        Similar to backward_propagation but optimized for batch processing.

        Args:
            loss: Pre-computed loss gradients for the batch
        """
        for i in range(self.size):
            layer: Layer = self.layers[self.size - 1 - i]
            if i == 0:
                layer.error = loss
            else:
                next_layer: Layer = self.layers[self.size - i]
                layer.error_hidden(next_layer.error, next_layer.weight_matrix)
            layer.backward(self.learning_rate)

    def early_stop(
        self, current_loss: float, patience: int = 10, name: str = "model"
    ) -> bool:
        """Check if training should stop early based on loss improvement.

        Implements early stopping to prevent overfitting. Saves the best model
        encountered during training.

        Args:
            current_loss: Current epoch's loss value
            patience: Number of epochs to wait for improvement before stopping (default: 10)
            name: Base filename for saving best model (default: 'model')

        Returns:
            True if training should stop, False otherwise

        Note:
            Also stops if loss explodes (>1.2x best loss).
        """
        if current_loss < self.best_loss:
            self.best_loss = current_loss
            self.epochs_without_improvement = 0
            self.save_network(f"{name}_best.nn")
        else:
            self.epochs_without_improvement += 1

        if self.epochs_without_improvement >= patience:
            return True

        if current_loss > self.best_loss * 1.2:
            print(f"Loss exploded: {current_loss:.4f} > {self.best_loss:.4f} * 1.2")
            return True

        return False

    def update_learning_rate(self, epoch: int) -> None:
        """Update learning rate based on decay strategy.

        Supports three decay types:
        - 'step': lr = initial_lr * (decay_rate ^ (total_epochs // step_size))
        - 'exponential': lr = initial_lr * exp(-decay_rate * total_epochs)
        - 'inverse_time': lr = initial_lr / (1 + decay_rate * total_epochs)

        Args:
            epoch: Current epoch number (within current training session)
        """
        total = self.total_epochs + epoch

        if self.lr_decay_type == "step":
            steps: int = total // self.lr_step_size
            self.learning_rate: float = self.initial_lr * (self.lr_decay_rate**steps)
        elif self.lr_decay_type == "exponential":
            self.learning_rate: float = self.initial_lr * np.exp(
                -self.lr_decay_rate * total
            )
        elif self.lr_decay_type == "inverse_time":
            self.learning_rate: float = self.initial_lr / (
                1.0 + self.lr_decay_rate * total
            )

        self.learning_rate: float = max(self.learning_rate, self.min_learning_rate)

        if (epoch + 1) % 5 == 0:
            print(f"Learning rate updated: {self.learning_rate:6f}")

    def train(self, input_data: np.ndarray, expected: np.ndarray, epochs: int) -> float:
        """Train the network using single-sample gradient descent.

        Processes one sample at a time (online learning). Less efficient than
        batch training but can be useful for certain applications.

        Args:
            input_data: Training inputs of shape (n_samples, n_features)
            expected: Expected outputs of shape (n_samples, n_outputs)
            epochs: Number of training epochs

        Returns:
            Average loss from the final epoch

        Note:
            Samples are shuffled each epoch. Loss is computed every 2 epochs
            on a random sample of up to 1000 examples for efficiency.
            Model is saved every 500 epochs.
        """
        size = input_data.shape[0]
        avg_loss = 0.0

        for epoch in range(epochs):
            indices = np.random.permutation(size)

            for i in indices:
                output = self.forward(input_data[i])
                self.backward_propagation(expected[i])

            if (epoch + 1) % 2 == 0:
                sample_size = min(1000, size)
                sample_indices = np.random.choice(size, sample_size, replace=False)
                total_loss = 0.0
                for j in sample_indices:
                    pred = self.forward(input_data[j])
                    total_loss += self.loss_function(expected[j], pred)
                avg_loss = total_loss / sample_size
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")
            if (epoch + 1) % 500 == 0:
                self.save_network()
        return avg_loss

    def train_batch(
        self,
        input_data: np.ndarray,
        expected: np.ndarray,
        epochs: int,
        name: str = "model",
        update_learning_rate: bool = True,
        early_stopping: bool = True,
        patience: int = 5,
    ) -> float:
        """Train the network using mini-batch gradient descent.

        More efficient than single-sample training. Processes data in batches
        for better gradient estimates and computational efficiency.

        Args:
            input_data: Training inputs of shape (n_samples, n_features)
            expected: Expected outputs of shape (n_samples, n_outputs)
            epochs: Number of training epochs
            name: Base filename for saving models (default: 'model')
            update_learning_rate: Whether to apply learning rate decay (default: True)
            early_stopping: Whether to use early stopping (default: True)
            patience: Epochs to wait for improvement before stopping (default: 5)

        Returns:
            Average loss from the final epoch

        Note:
            - Data is shuffled each epoch
            - Loss is printed every 2 epochs
            - Checkpoints saved every 10 epochs as '{name}_checkpoint{epoch}.nn'
            - Best model saved as '{name}_best.nn' when early_stopping=True
            - Training stops early if loss doesn't improve for {patience} epochs
        """
        size = input_data.shape[0]
        self.best_loss = float("inf")
        self.epochs_without_improvement = 0

        for epoch in range(epochs):
            self.total_epochs += 1
            indices = np.random.permutation(size)
            shuffled_inputs = input_data[indices]
            shuffled_outputs = expected[indices]

            epoch_loss: float = 0.0
            num_batches = 0

            for i in range(0, size, self.batch_size):
                subset = shuffled_inputs[i : i + self.batch_size]
                expected_subset = shuffled_outputs[i : i + self.batch_size]
                output = self.forward(subset)
                batch_loss = self.layers[self.size - 1].error_output(
                    expected_subset, self.loss_derivation
                )
                self.backward_propagation_batch(batch_loss)
                epoch_loss += np.mean(np.abs(batch_loss))
                num_batches += 1

            if update_learning_rate:
                self.update_learning_rate(epoch)
            if (epoch + 1) % 2 == 0:
                avg_loss = epoch_loss / num_batches
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")

                if early_stopping and self.early_stop(avg_loss, patience, name):
                    print("Early stopping triggered.")
                    print(
                        f"Best model saved to {name}_best.nn with loss {self.best_loss:.6f}"
                    )
                    break
            if (epoch + 1) % 10 == 0:
                self.save_network(f"{name}_checkpoint{epoch + 1}.nn")

        return avg_loss
