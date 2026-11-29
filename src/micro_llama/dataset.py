# src/micro_llama/dataset.py

import os

import torch

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_DATA_PATH = os.path.join(DATA_DIR, "data.txt")


def load_text(path=DEFAULT_DATA_PATH):
    """Lê o corpus de texto puro (UTF-8)."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def split_train_val(data, val_fraction=0.1):
    """Divide o tensor de tokens em treino e validação (final do texto)."""
    n_val = int(len(data) * val_fraction)
    if n_val == 0:
        return data, data[:0]
    return data[:-n_val], data[-n_val:]


def get_batch(data, batch_size, seq_length, device="cpu", generator=None):
    """Amostra ``batch_size`` janelas aleatórias de ``seq_length`` tokens.

    Returns:
        tuple: ``(x, y)`` com y deslocado um token à frente de x.
    """
    if len(data) <= seq_length:
        raise ValueError(
            f"Dados insuficientes: {len(data)} tokens para seq_length={seq_length}"
        )
    idx = torch.randint(len(data) - seq_length, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + seq_length] for i in idx])
    y = torch.stack([data[i + 1 : i + seq_length + 1] for i in idx])
    return x.to(device), y.to(device)
