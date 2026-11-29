# src/micro_llama/train.py

import argparse
import math
import os

import torch
import torch.nn as nn
import torch.optim as optim

from micro_llama.checkpoint import get_device, save_checkpoint
from micro_llama.config import ModelConfig, TrainConfig
from micro_llama.dataset import DEFAULT_DATA_PATH, get_batch, load_text, split_train_val
from micro_llama.model import MicroLlama
from micro_llama.tokenizer import Tokenizer


@torch.no_grad()
def evaluate(model, data, loss_fn, batch_size, seq_length, device, n_batches=20):
    """Loss média e perplexidade em dados que o modelo não treinou."""
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        x, y = get_batch(data, batch_size, seq_length, device)
        logits = model(x)
        total += loss_fn(logits.view(-1, logits.size(-1)), y.view(-1)).item()
    loss = total / n_batches
    return loss, math.exp(loss)


def train(data_path=DEFAULT_DATA_PATH, save_path=None, model_config=None,
          train_config=None, block_cls=None, verbose=True):
    """Pipeline de treinamento da MicroLlama.

    1. Lê o corpus, cria o tokenizer e divide em treino/validação.
    2. Treina com batches aleatórios (``steps_per_epoch`` passos por época).
    3. A cada época reporta loss média de treino, loss e perplexidade de validação.
    4. Salva um checkpoint completo (pesos, config, vocabulário, otimizador).

    Args:
        data_path (str): Arquivo .txt do corpus.
        save_path (str): Onde salvar o checkpoint (padrão: ``./model.pt``).
        model_config (ModelConfig): Arquitetura; ``vocab_size`` é preenchido
            automaticamente se omitido.
        train_config (TrainConfig): Hiperparâmetros de treino.
        block_cls (type): Bloco alternativo (MoE, Mamba, ...).

    Returns:
        dict: Métricas finais (``train_loss``, ``val_loss``, ``val_ppl``).
    """
    train_config = train_config or TrainConfig()
    torch.manual_seed(train_config.seed)

    try:
        text = load_text(data_path)
    except FileNotFoundError:
        print(f"Erro: arquivo não encontrado: {data_path}")
        return None

    tokenizer = Tokenizer(text)
    data = torch.tensor(tokenizer.encode(text))
    train_data, val_data = split_train_val(data, train_config.val_fraction)

    if model_config is None:
        model_config = ModelConfig(vocab_size=tokenizer.vocab_size)
    model_config.vocab_size = tokenizer.vocab_size
    if train_config.seq_length > model_config.max_length:
        raise ValueError("seq_length não pode exceder max_length do modelo")

    device = get_device()
    if verbose:
        print(f"🚀 device={device} | tokens treino={len(train_data)} val={len(val_data)} "
              f"| vocab={tokenizer.vocab_size}")

    model = MicroLlama(model_config, **({"block_cls": block_cls} if block_cls else {}))
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=train_config.learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    metrics = {}
    for epoch in range(train_config.epochs):
        model.train()
        epoch_loss = 0.0
        for _ in range(train_config.steps_per_epoch):
            x, y = get_batch(train_data, train_config.batch_size,
                             train_config.seq_length, device)
            logits = model(x)
            loss = loss_fn(logits.view(-1, model_config.vocab_size), y.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        metrics = {"train_loss": epoch_loss / train_config.steps_per_epoch}
        msg = f"Epoch {epoch} | train loss {metrics['train_loss']:.4f}"
        if len(val_data) > train_config.seq_length:
            val_loss, val_ppl = evaluate(model, val_data, loss_fn,
                                         train_config.batch_size,
                                         train_config.seq_length, device)
            metrics.update(val_loss=val_loss, val_ppl=val_ppl)
            msg += f" | val loss {val_loss:.4f} | val ppl {val_ppl:.2f}"
        if verbose:
            print(msg)

    save_path = save_path or os.path.join(os.getcwd(), "model.pt")
    save_checkpoint(save_path, model, tokenizer, train_config, optimizer,
                    epoch=train_config.epochs, metrics=metrics)
    if verbose:
        print(f"✅ Treinamento concluído. Checkpoint salvo em: {save_path}")
    return metrics


def main():
    p = argparse.ArgumentParser(description="Treina a MicroLlama do zero.")
    p.add_argument("--data", default=DEFAULT_DATA_PATH, help="arquivo .txt do corpus")
    p.add_argument("--out", default=None, help="caminho do checkpoint (padrão ./model.pt)")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--steps-per-epoch", type=int, default=TrainConfig.steps_per_epoch)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--seq-length", type=int, default=TrainConfig.seq_length)
    p.add_argument("--lr", type=float, default=TrainConfig.learning_rate)
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    a = p.parse_args()
    train(
        data_path=a.data,
        save_path=a.out,
        train_config=TrainConfig(
            seq_length=a.seq_length, batch_size=a.batch_size, epochs=a.epochs,
            steps_per_epoch=a.steps_per_epoch, learning_rate=a.lr, seed=a.seed,
        ),
    )


if __name__ == "__main__":
    main()
