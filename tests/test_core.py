import pytest
import torch

from micro_llama.checkpoint import load_checkpoint, save_checkpoint
from micro_llama.config import ModelConfig, TrainConfig
from micro_llama.dataset import get_batch, split_train_val
from micro_llama.generate import generate, sample_next_token
from micro_llama.model import MicroLlama, SelfAttention, TransformerBlock
from micro_llama.tokenizer import Tokenizer
from micro_llama.train import train

TEXT = "o gato subiu no telhado. o cachorro dormiu no tapete. " * 40

def small_config(vocab):
    return ModelConfig(vocab_size=vocab, embed_size=32, num_layers=2, heads=2,
                       max_length=16)


def test_tokenizer_roundtrip_and_unknown():
    tok = Tokenizer("abc")
    assert tok.decode(tok.encode("abcab")) == "abcab"
    assert tok.encode("axb") == tok.encode("ab")  # desconhecido é ignorado
    with pytest.raises(ValueError):
        tok.encode("axb", strict=True)
    assert Tokenizer.from_list(tok.to_list()).vocab == tok.vocab


def test_attention_is_causal():
    torch.manual_seed(0)
    attn = SelfAttention(32, 4).eval()
    x = torch.randn(1, 8, 32)
    y1 = attn(x)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, 32)  # muda só o futuro
    y2 = attn(x2)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-6)


def test_model_shapes_and_pluggable_block():
    cfg = small_config(10)
    x = torch.randint(0, 10, (3, 12))
    assert MicroLlama(cfg)(x).shape == (3, 12, 10)

    class Identity(torch.nn.Module):  # qualquer bloco que siga o contrato
        def __init__(self, config):
            super().__init__()
            self.p = torch.nn.Linear(config.embed_size, config.embed_size)

        def forward(self, x):
            return x + self.p(x)

    assert MicroLlama(cfg, block_cls=Identity)(x).shape == (3, 12, 10)


def test_get_batch_target_is_shifted():
    data = torch.arange(100)
    x, y = get_batch(data, 4, 8)
    assert torch.equal(y, x + 1)
    tr, va = split_train_val(data, 0.1)
    assert len(tr) == 90 and len(va) == 10


def test_sampling_validation():
    logits = torch.randn(10)
    with pytest.raises(ValueError):
        sample_next_token(logits, temperature=-1)
    with pytest.raises(ValueError):
        sample_next_token(logits, top_k=0)
    with pytest.raises(ValueError):
        sample_next_token(logits, top_p=1.5)
    assert sample_next_token(logits, temperature=0) == int(logits.argmax())
    assert sample_next_token(logits, top_k=1) == int(logits.argmax())


def test_train_reduces_loss_and_checkpoint_is_self_contained(tmp_path):
    data = tmp_path / "d.txt"
    data.write_text(TEXT, encoding="utf-8")
    ckpt = str(tmp_path / "m.pt")
    cfg = TrainConfig(seq_length=16, batch_size=16, epochs=4, steps_per_epoch=40,
                      learning_rate=3e-3)
    tok = Tokenizer(TEXT)
    metrics = train(str(data), ckpt, small_config(tok.vocab_size), cfg, verbose=False)
    assert metrics["val_loss"] < 2.0  # chute aleatório seria ln(vocab) ~ 2.9

    model, tok2, saved = load_checkpoint(ckpt, "cpu")
    assert tok2.vocab == tok.vocab
    assert saved["optimizer_state"] is not None
    out = generate("o gato", max_new_tokens=20, temperature=0.8, top_k=5,
                   top_p=0.9, model_path=ckpt)
    assert out.startswith("o gato") and len(out) == len("o gato") + 20
