"""Training, evaluation, and plotting utilities."""

from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split


def compile_model(
    model: keras.Model,
    loss: str,
    optimizer: str = "adam",
    metrics: Optional[list] = None,
) -> keras.Model:
    """
    Compile a Keras model with specified loss, optimizer, and metrics.

    Args:
        model: Keras model to compile.
        loss: Loss function (e.g., "mse", "mae", "binary_crossentropy", "sparse_categorical_crossentropy").
        optimizer: Optimizer name or instance (default: "adam").
        metrics: List of metric names (default: None, will use loss metric).

    Returns:
        Compiled model.
    """
    if metrics is None:
        metrics = [loss] if isinstance(loss, str) else []

    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model


def train_model(
    model: keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    validation_split: float = 0.2,
    epochs: int = 100,
    batch_size: int = 32,
    verbose: int = 1,
    **kwargs,
) -> keras.callbacks.History:
    """
    Train a Keras model with train/validation split.

    Args:
        model: Compiled Keras model.
        X: Training features.
        y: Training targets.
        validation_split: Fraction of data to use for validation (default: 0.2).
        epochs: Number of training epochs (default: 100).
        batch_size: Batch size (default: 32).
        verbose: Verbosity mode (0=silent, 1=progress, 2=one line per epoch).
        **kwargs: Additional arguments passed to model.fit().

    Returns:
        Training history object.
    """
    history = model.fit(
        X,
        y,
        validation_split=validation_split,
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
        **kwargs,
    )
    return history


def evaluate_model(
    model: keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    verbose: int = 1,
) -> Dict[str, float]:
    """
    Evaluate a trained model on test data.

    Args:
        model: Trained Keras model.
        X: Test features.
        y: Test targets.
        verbose: Verbosity mode (0=silent, 1=progress).

    Returns:
        Dictionary of metric names and values.
    """
    results = model.evaluate(X, y, verbose=verbose, return_dict=True)
    return results


def plot_training_history(
    history: keras.callbacks.History,
    metrics: Optional[list] = None,
    figsize: Tuple[int, int] = (12, 4),
) -> None:
    """
    Plot training history (loss and metrics over epochs).

    Args:
        history: History object returned from model.fit().
        metrics: List of metric names to plot (default: None, plots all metrics).
        figsize: Figure size (width, height).
    """
    if metrics is None:
        # Extract all metrics from history
        metrics = [key for key in history.history.keys() if not key.startswith("val_")]
        # Remove loss from metrics list (we'll plot it separately)
        if "loss" in metrics:
            metrics.remove("loss")

    n_plots = 1 + len(metrics)  # 1 for loss, plus one per metric
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]

    epochs = range(1, len(history.history["loss"]) + 1)

    # Plot loss
    axes[0].plot(epochs, history.history["loss"], label="Training Loss", marker="o")
    if "val_loss" in history.history:
        axes[0].plot(
            epochs, history.history["val_loss"], label="Validation Loss", marker="s"
        )
    axes[0].set_title("Model Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot metrics
    for idx, metric in enumerate(metrics, start=1):
        axes[idx].plot(
            epochs, history.history[metric], label=f"Training {metric}", marker="o"
        )
        val_metric = f"val_{metric}"
        if val_metric in history.history:
            axes[idx].plot(
                epochs,
                history.history[val_metric],
                label=f"Validation {metric}",
                marker="s",
            )
        axes[idx].set_title(f"Model {metric}")
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel(metric)
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

