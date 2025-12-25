"""Regression model definitions using TensorFlow/Keras."""

from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_regression_model(
    input_shape: Tuple[int, ...],
    hidden_units: Tuple[int, ...] = (128, 64),
    activation: str = "relu",
    output_activation: str = None,
) -> keras.Model:
    """
    Build a simple feedforward neural network for regression.

    Args:
        input_shape: Shape of input features (e.g., (10,) for 10 features).
        hidden_units: Tuple of hidden layer sizes (default: (128, 64)).
        activation: Activation function for hidden layers (default: "relu").
        output_activation: Activation for output layer (None = linear, default).

    Returns:
        Compiled Keras Sequential model for regression.
    """
    model = keras.Sequential()

    # Input layer
    model.add(layers.Input(shape=input_shape))

    # Hidden layers
    for units in hidden_units:
        model.add(layers.Dense(units, activation=activation))

    # Output layer (single neuron for regression)
    model.add(layers.Dense(1, activation=output_activation))

    return model

