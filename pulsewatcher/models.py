"""CPU reconstruction for training, evaluation and serving."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from src.cnn_autoencoder import CNNAutoencoder
from src.model import LSTMAutoencoder
from src.patch_lstm import PatchLSTM

Reconstruct = Callable[[np.ndarray], np.ndarray]
MODEL_NAMES = {"patch": "Patch LSTM", "lstm": "LSTM autoencoder", "cnn": "1D CNN autoencoder",
               "pca": "PCA reconstruction"}


def network(key: str) -> torch.nn.Module:
    return {"lstm": LSTMAutoencoder, "cnn": CNNAutoencoder, "patch": PatchLSTM}[key]()


def reconstructor(key: str, path: Path) -> Reconstruct:
    if key == "pca":
        with np.load(path, allow_pickle=False) as data:
            mean, components = data["mean"], data["components"]

        def reconstruct(x: np.ndarray) -> np.ndarray:
            return (x - mean) @ components.T @ components + mean

        return reconstruct

    model = network(key)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()

    @torch.inference_mode()
    def reconstruct(x: np.ndarray) -> np.ndarray:
        return model(torch.from_numpy(x[:, :, None])).numpy()[:, :, 0]

    return reconstruct
