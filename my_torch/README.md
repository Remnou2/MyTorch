# my_torch

A lightweight, NumPy-based neural network framework for building and training feedforward neural networks.

## Overview

`my_torch` is a custom deep learning library that provides:

- **Flexible Architecture**: Build networks with arbitrary layers and activation functions
- **Multiple Activation Functions**: Sigmoid, ReLU, Leaky ReLU, Softmax
- **Loss Functions**: MSE (regression) and Cross-Entropy (classification)
- **Advanced Training Features**:
  - Mini-batch gradient descent
  - Learning rate scheduling (step, exponential, inverse time decay)
  - Gradient clipping to prevent exploding gradients
  - Early stopping with patience
- **Model Persistence**: Save and load trained models
- **Smart Weight Initialization**: Xavier and He initialization

## Installation

```bash
pip install numpy
```

## Quick Start

### Basic XOR Problem

```python
import numpy as np
from my_torch.core.neural_network import NeuralNetwork
from my_torch.utils.activation_functions import sigmoid, sigmoid_derivation
from my_torch.utils.cost_functions import mse, mse_derivation
from my_torch.utils.init_functions import he_initialization, bias_zeros

# Create network
nn = NeuralNetwork(
    learning_rate=0.5,
    lr_decay_type="step",
    lr_decay_rate=0.9,
    lr_step_size=100,
    batch_size=4,
    gradient_clipping=10.0,
    loss_func=mse,
    loss_deriv=mse_derivation
)

# Add layers: 2 inputs -> 4 hidden -> 1 output
nn.add_input(2, 4, sigmoid, sigmoid_derivation, he_initialization, bias_zeros)
nn.add_layer(1, sigmoid, sigmoid_derivation, he_initialization, bias_zeros)

# Training data (XOR problem)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# Train
nn.train_batch(X, y, epochs=1000)

# Predict
for i in range(len(X)):
    prediction = nn.forward(X[i])
    print(f"Input: {X[i]} -> Output: {prediction[0]:.4f} (Expected: {y[i][0]})")
```

### Multi-Class Classification

```python
from my_torch.utils.activation_functions import leaky_relu, leaky_relu_derivation, softmax, softmax_derivation
from my_torch.utils.cost_functions import cross_entropy, cross_entropy_derivation

# Create network for 3-class classification
nn = NeuralNetwork(
    learning_rate=0.01,
    lr_decay_type="inverse_time",
    lr_decay_rate=0.001,
    lr_step_size=10,
    batch_size=32,
    gradient_clipping=5.0,
    loss_func=cross_entropy,
    loss_deriv=cross_entropy_derivation
)

# Architecture: 10 features -> 64 -> 32 -> 3 classes
nn.add_input(10, 64, leaky_relu, leaky_relu_derivation, he_initialization, bias_zeros)
nn.add_layer(32, leaky_relu, leaky_relu_derivation, he_initialization, bias_zeros)
nn.add_layer(3, softmax, softmax_derivation, he_initialization, bias_zeros)

# Train with early stopping
nn.train_batch(X_train, y_train, epochs=100, patience=10, name="my_model")
```

## API Reference

### Core Classes

#### `NeuralNetwork`

Main class for building and training neural networks.

**Constructor Parameters:**
- `learning_rate`: Initial learning rate for gradient descent
- `lr_decay_type`: `"step"`, `"exponential"`, `"inverse_time"`, or `None`
- `lr_decay_rate`: Decay rate for learning rate scheduling
- `lr_step_size`: Steps between decay updates (for step decay)
- `batch_size`: Number of samples per training batch
- `gradient_clipping`: Maximum absolute gradient value
- `loss_func`: Loss function (e.g., `mse`, `cross_entropy`)
- `loss_deriv`: Derivative of loss function

**Key Methods:**
- `add_input(size_input, size_neurons, activation_func, derivation_func, weight_func, bias_func)`: Add input layer
- `add_layer(size, activation_func, derivation_func, weight_func, bias_func)`: Add hidden/output layer
- `forward(input_data)`: Make predictions
- `train_batch(input_data, expected, epochs, ...)`: Train with mini-batches
- `save_network(filename)`: Save model to file
- `load_network(filename)`: Load model from file (static method)

#### `Layer`

Represents a single layer in the network. Handles forward/backward propagation.

### Activation Functions (`utils/activation_functions.py`)

| Function | Use Case | Derivative |
|----------|----------|------------|
| `sigmoid` | Binary classification | `sigmoid_derivation` |
| `relu` | Hidden layers (fast) | `relu_derivation` |
| `leaky_relu` | Hidden layers (prevents dying neurons) | `leaky_relu_derivation` |
| `softmax` | Multi-class classification | `softmax_derivation` |

### Loss Functions (`utils/cost_functions.py`)

| Function | Use Case | Derivative |
|----------|----------|------------|
| `mse` | Regression | `mse_derivation` |
| `cross_entropy` | Classification | `cross_entropy_derivation` |

### Weight Initialization (`utils/init_functions.py`)

| Function | Best For |
|----------|----------|
| `he_initialization` | ReLU/Leaky ReLU activations |
| `uniform_xavier_initialization` | Sigmoid/Tanh activations |
| `bias_zeros` | Bias initialization (standard) |

## Training Features

### Learning Rate Scheduling

**Step Decay:**
```python
lr_decay_type="step"  # lr *= decay_rate every step_size epochs
```

**Exponential Decay:**
```python
lr_decay_type="exponential"  # lr = initial_lr * exp(-decay_rate * epoch)
```

**Inverse Time Decay:**
```python
lr_decay_type="inverse_time"  # lr = initial_lr / (1 + decay_rate * epoch)
```

### Early Stopping

Automatically stops training when loss stops improving:

```python
nn.train_batch(X, y, epochs=1000, early_stopping=True, patience=10)
```

- Saves best model as `{name}_best.nn`
- Stops if no improvement for `patience` epochs
- Also stops if loss explodes (>1.2x best loss)

### Model Persistence

```python
# Save
nn.save_network("my_model.pkl")

# Load
nn = NeuralNetwork.load_network("my_model.pkl")
```

## Architecture

```
my_torch/
├── core/
│   ├── neural_network.py    # Main NeuralNetwork class
│   └── layer.py              # Layer implementation
└── utils/
    ├── activation_functions.py
    ├── cost_functions.py
    └── init_functions.py
```

## Design Philosophy

- **Simplicity**: Clear, readable code for educational purposes
- **NumPy-based**: Minimal dependencies, runs anywhere
- **Modular**: Easy to extend with new activation functions or optimizers
- **Developer-friendly**: Comprehensive docstrings and type hints

## Limitations

- CPU-only (no GPU support)
- Feedforward networks only (no CNN/RNN)
- No built-in optimizers beyond SGD
- Not optimized for production use

For production deep learning, consider PyTorch or TensorFlow.
