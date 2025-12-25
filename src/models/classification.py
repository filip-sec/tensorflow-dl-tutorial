"""Classification model definitions using TensorFlow/Keras."""

from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_binary_classifier(
    input_shape: Tuple[int, ...],
    hidden_units: Tuple[int, ...] = (128, 64),
    activation: str = "relu",
) -> keras.Model:
    """
    Build a binary classification model (sigmoid output).

    Args:
        input_shape: Shape of input features (e.g., (10,) for 10 features).
        hidden_units: Tuple of hidden layer sizes (default: (128, 64)).
        activation: Activation function for hidden layers (default: "relu").

    Returns:
        Compiled Keras Sequential model for binary classification.
    """
    model = keras.Sequential()

    # Input layer
    model.add(layers.Input(shape=input_shape))

    # Hidden layers
    for units in hidden_units:
        model.add(layers.Dense(units, activation=activation))

    # Output layer: single neuron with sigmoid activation for binary classification
    model.add(layers.Dense(1, activation="sigmoid"))

    return model


def build_multiclass_classifier(
    input_shape: Tuple[int, ...],
    num_classes: int,
    hidden_units: Tuple[int, ...] = (128, 64),
    activation: str = "relu",
) -> keras.Model:
    """
    Build a multi-class classification model (softmax output).

    Args:
        input_shape: Shape of input features (e.g., (10,) for 10 features).
        num_classes: Number of output classes.
        hidden_units: Tuple of hidden layer sizes (default: (128, 64)).
        activation: Activation function for hidden layers (default: "relu").

    Returns:
        Compiled Keras Sequential model for multi-class classification.
    """
    model = keras.Sequential()

    # Input layer
    model.add(layers.Input(shape=input_shape))

    # Hidden layers
    for units in hidden_units:
        model.add(layers.Dense(units, activation=activation))

    # Output layer: num_classes neurons with softmax activation
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model

