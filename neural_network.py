"""CPU-only binary classifier for small numeric datasets."""

import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def _features(values, width=None):
    matrix = np.asarray(values, dtype=np.float32)
    if (matrix.ndim != 2 or 0 in matrix.shape
            or (width is not None and matrix.shape[1] != width)
            or not np.isfinite(matrix).all()):
        raise ValueError("Expected a nonempty matrix of finite numeric features")
    return matrix


def _dataset(features, labels, width=None):
    matrix = _features(features, width)
    labels = np.asarray(labels)
    if labels.shape != (len(matrix),) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected one binary label per feature row")
    return matrix, labels.astype(np.float32).reshape(-1, 1)


def _logits(matrix, weights):
    w1, b1, w2, b2 = weights
    hidden = np.tanh(matrix @ w1 + b1)
    return hidden, hidden @ w2 + b2


def _probability(logits):
    return np.exp(-np.logaddexp(0, -logits))


def _save(path, payload):
    """Commit a complete checkpoint, including on local Linux filesystems."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


def _load(path):
    with np.load(path, allow_pickle=False) as data:
        if int(data["version"]) != 1:
            raise ValueError("Unsupported checkpoint format")
        return dict(data)


class BinaryClassifier:
    """Inference object built from the best validation epoch in a checkpoint."""

    def __init__(self, state):
        self._mean = state["mean"]
        self._scale = state["scale"]
        self._weights = tuple(state[f"best_{index}"] for index in range(4))

    @classmethod
    def load(cls, checkpoint):
        return cls(_load(checkpoint))

    def predict_proba(self, features):
        """Return one score for class 1 per input row."""
        matrix = _features(features, self._mean.size)
        with np.errstate(over="raise", invalid="raise"):
            _, logits = _logits((matrix - self._mean) / self._scale, self._weights)
        return _probability(logits).ravel()


def train(features, labels, validation_features, validation_labels, checkpoint, *,
          epochs=100, hidden=16, batch_size=32, learning_rate=0.05,
          patience=15, seed=42):
    """Train to a total epoch budget and return JSON-serializable metrics.

    Reuse the checkpoint path with the same data and settings to resume.
    An interrupted epoch is replayed from its start using the saved RNG state.
    """
    if any(type(value) is not int or value < 1
           for value in (epochs, hidden, batch_size, patience)):
        raise ValueError("Epochs, hidden width, batch size and patience must be positive integers")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    x, y = _dataset(features, labels)
    val_x, val_y = _dataset(validation_features, validation_labels, x.shape[1])
    if np.unique(y).size != 2:
        raise ValueError("Training requires examples from both classes")
    fingerprint = hashlib.sha256()
    for array in (x, y, val_x, val_y):
        fingerprint.update(str(array.shape).encode())
        fingerprint.update(array.tobytes())
    signature = json.dumps([fingerprint.hexdigest(), hidden, batch_size,
                            learning_rate, patience, seed])

    path = Path(checkpoint).resolve()
    with path.with_name(path.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Training already holds the checkpoint lock: {path}") from error
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _train(x, y, val_x, val_y, path, signature, epochs, hidden,
                          batch_size, learning_rate, patience, seed)


def _train(x, y, val_x, val_y, path, signature, epochs, hidden,
           batch_size, learning_rate, patience, seed):
    rng = np.random.default_rng(seed)
    if path.exists():
        state = _load(path)
        if str(state["signature"]) != signature:
            raise ValueError("Checkpoint requires identical data and training settings")
        weights = [state[f"weight_{index}"] for index in range(4)]
        rng.bit_generator.state = json.loads(str(state["rng"]))
    else:
        width = x.shape[1]
        weights = [
            rng.normal(0, width ** -0.5, (width, hidden)).astype(np.float32),
            np.zeros(hidden, dtype=np.float32),
            rng.normal(0, hidden ** -0.5, (hidden, 1)).astype(np.float32),
            np.zeros(1, dtype=np.float32),
        ]
        state = dict(version=1, signature=signature, epoch=0, best_epoch=0,
                     best_loss=float("inf"), mean=x.mean(axis=0),
                     scale=np.maximum(x.std(axis=0), np.float32(1e-6)))

    x = (x - state["mean"]) / state["scale"]
    val_x = (val_x - state["mean"]) / state["scale"]
    for epoch in range(int(state["epoch"]) + 1, epochs + 1):
        if int(state["epoch"]) - int(state["best_epoch"]) >= patience:
            break
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            indices = order[start:start + batch_size]
            batch = x[indices]
            activation, logits = _logits(batch, weights)
            output_gradient = (_probability(logits) - y[indices]) / len(indices)
            hidden_gradient = (output_gradient @ weights[2].T) * (1 - activation ** 2)
            gradients = (batch.T @ hidden_gradient, hidden_gradient.sum(axis=0),
                         activation.T @ output_gradient, output_gradient.sum(axis=0))
            for weight, gradient in zip(weights, gradients):
                weight -= learning_rate * gradient

        _, logits = _logits(val_x, weights)
        signed_logits = logits * (1 - 2 * val_y)
        loss = float(np.logaddexp(0, signed_logits).mean())
        if loss < float(state["best_loss"]):
            state.update(best_epoch=epoch, best_loss=loss)
            state.update({f"best_{i}": weight.copy() for i, weight in enumerate(weights)})
        state.update(epoch=epoch, rng=json.dumps(rng.bit_generator.state))
        state.update({f"weight_{i}": weight for i, weight in enumerate(weights)})
        _save(path, state)

    return {
        "epoch": int(state["epoch"]),
        "best_epoch": int(state["best_epoch"]),
        "best_validation_loss": float(state["best_loss"]),
        "early_stopped": int(state["epoch"]) - int(state["best_epoch"]) >= patience,
    }
