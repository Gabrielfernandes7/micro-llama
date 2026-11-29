# src/micro_llama/checkpoint.py

import torch

from micro_llama.config import ModelConfig
from micro_llama.model import MicroLlama
from micro_llama.tokenizer import Tokenizer


def get_device():
    """MPS (Apple Silicon) se disponível, senão CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def save_checkpoint(path, model, tokenizer, train_config=None, optimizer=None,
                    epoch=None, metrics=None):
    """Salva tudo que é preciso para reproduzir e usar o modelo.

    O arquivo contém só tensores e tipos primitivos, então pode ser lido com
    ``torch.load(..., weights_only=True)``.
    """
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model.config.to_dict(),
            "vocab": tokenizer.to_list(),
            "train_config": train_config.to_dict() if train_config else None,
            "optimizer_state": optimizer.state_dict() if optimizer else None,
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path, device=None, block_cls=None):
    """Reconstrói modelo e tokenizer a partir de um checkpoint.

    Args:
        path (str): Caminho do arquivo.
        device: Dispositivo de destino.
        block_cls (type): Bloco usado ao treinar, se não for o TransformerBlock.

    Returns:
        tuple: ``(model, tokenizer, checkpoint_dict)``
    """
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(ckpt["model_config"])
    model = MicroLlama(config, **({"block_cls": block_cls} if block_cls else {}))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, Tokenizer.from_list(ckpt["vocab"]), ckpt
