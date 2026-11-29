# src/micro_llama/config.py

from dataclasses import dataclass, asdict


@dataclass
class ModelConfig:
    """Hiperparâmetros da arquitetura.

    Toda arquitetura nova (MoE, Mamba, ...) deve receber este objeto no
    construtor. Ele é salvo dentro do checkpoint, então o modelo pode ser
    reconstruído sem nenhum outro arquivo.

    Attributes:
        vocab_size (int): Tamanho do vocabulário.
        embed_size (int): Dimensão interna do modelo.
        num_layers (int): Quantidade de blocos empilhados.
        heads (int): Cabeças de atenção.
        forward_expansion (int): Fator de expansão do feed forward.
        max_length (int): Maior sequência aceita (tamanho da tabela de posições).
    """

    vocab_size: int
    embed_size: int = 128
    num_layers: int = 2
    heads: int = 4
    forward_expansion: int = 4
    max_length: int = 100

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass
class TrainConfig:
    """Hiperparâmetros do treinamento (independentes da arquitetura)."""

    seq_length: int = 32
    batch_size: int = 32
    epochs: int = 10
    steps_per_epoch: int = 100
    learning_rate: float = 3e-4
    val_fraction: float = 0.1
    seed: int = 1337

    def to_dict(self):
        return asdict(self)
