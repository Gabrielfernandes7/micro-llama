"""Baixa um corpus pequeno para treinar o Micro-Llama (só biblioteca padrão).

Uso:
    python3 scripts/download_data.py tiny_shakespeare
    python3 scripts/download_data.py tinystories --max-mb 20
    python3 -m micro_llama.train --data src/micro_llama/data/datasets/<nome>.txt
"""

import argparse
import os
import urllib.request

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "src", "micro_llama",
                       "data", "datasets")

DATASETS = {
    "tiny_shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "tinystories": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
}


def download(name, max_mb=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.abspath(os.path.join(OUT_DIR, f"{name}.txt"))
    limit = int(max_mb * 1024 * 1024) if max_mb else None
    with urllib.request.urlopen(DATASETS[name], timeout=60) as r:
        raw = r.read(limit) if limit else r.read()
    # Corte limpo: descarta um possível caractere UTF-8 truncado no final
    text = raw.decode("utf-8", errors="ignore")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"✅ {name}: {len(text)} caracteres em {out}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=sorted(DATASETS))
    p.add_argument("--max-mb", type=float, default=None,
                   help="baixa só os primeiros N MB")
    a = p.parse_args()
    download(a.name, a.max_mb)
