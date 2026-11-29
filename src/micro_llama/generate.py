import os
import torch
import torch.nn.functional as F

from micro_llama.checkpoint import get_device, load_checkpoint

DEFAULT_MODEL_PATH = os.path.join(os.getcwd(), "model.pt")


def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None):
    """Escolhe o próximo token a partir dos logits (temperature, top-k, top-p).

    ``temperature == 0`` equivale a greedy (argmax).
    """
    if temperature < 0:
        raise ValueError("temperature deve ser >= 0")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k deve ser >= 1")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p deve estar em (0, 1]")

    if temperature == 0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature

    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[-1], float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()  # mantém o token que cruza o limiar
        remove[0] = False                 # nunca remove o mais provável
        logits[sorted_indices[remove]] = float("-inf")

    probs = F.softmax(logits, dim=0)
    return int(torch.multinomial(probs, num_samples=1).item())


def generate(
        prompt,
        max_new_tokens=100,
        temperature=1.0,
        top_k=None,
        top_p=None,
        model_path=DEFAULT_MODEL_PATH,
    ):
    """Gera texto a partir de um prompt usando um checkpoint treinado.

    O checkpoint é autossuficiente (pesos, config e vocabulário), então não é
    preciso ter o corpus original.

    Args:
        prompt (str): Texto inicial. Caracteres fora do vocabulário são ignorados.
        max_new_tokens (int): Quantos caracteres novos gerar.
        temperature (float): Aleatoriedade (0 = greedy).
        top_k (int, optional): Mantém só os K tokens mais prováveis.
        top_p (float, optional): Nucleus sampling, em (0, 1].
        model_path (str): Caminho do checkpoint.

    Returns:
        str: Prompt + texto gerado.
    """
    device = get_device()
    try:
        model, tokenizer, ckpt = load_checkpoint(model_path, device)
    except FileNotFoundError:
        return f"Erro: checkpoint não encontrado em {model_path}. Treine o modelo primeiro."

    # Janela = tamanho usado no treino (posições além disso nunca foram vistas)
    window = (ckpt.get("train_config") or {}).get("seq_length", model.config.max_length)
    window = min(window, model.config.max_length)

    tokens = tokenizer.encode(prompt)
    if not tokens:
        raise ValueError("Prompt vazio ou sem nenhum caractere do vocabulário")

    for _ in range(max_new_tokens):
        x = torch.tensor(tokens[-window:]).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
        tokens.append(sample_next_token(logits[0, -1], temperature, top_k, top_p))

    return tokenizer.decode(tokens)


if __name__ == "__main__":
    print("\n Gerando texto \n")
    print(generate("I believe", max_new_tokens=150,
                   temperature=0.8, top_k=40, top_p=0.9))
