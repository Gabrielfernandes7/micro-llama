# Micro-Llama 🦙

Uma implementação educacional de uma LLM (Large Language Model) mínima, construída do zero em PyTorch, baseada na arquitetura **Transformer Decoder-only**.

> Objetivo: ensinar como uma LLM funciona internamente — da tokenização à geração de texto.

---

## 📌 Visão Geral

O `Micro-Llama` é um projeto didático focado em explicar, de forma simples e prática, como modelos generativos de texto (como GPT) funcionam.

O modelo é treinado **do zero (training from scratch)** utilizando um corpus textual (ex: obras de Machado de Assis).

Você irá aprender:

- Como texto vira números (tokenização)
- Como o modelo aprende padrões (treinamento)
- Como funciona o mecanismo de atenção (self-attention)
- Como o modelo gera texto (inferência)

---

## Arquitetura

O modelo segue o padrão **autoregressivo (decoder-only)**:

```

Texto → Tokenização → Embeddings → Transformer → Linear → Softmax → Próximo token

```

O coração do modelo é o **Transformer**, que usa o mecanismo de **Self-Attention** para entender as relações entre palavras.

## Como o algoritmo funciona

### Ciclo de vida do token

1. **Tokenização**
   - Texto é convertido em unidades menores (caracteres)
   - Exemplo: `"gato"` → `['g','a','t','o']`

2. **Embeddings**
   - Cada token vira um vetor numérico (ex: 128 dimensões)

3. **Positional Encoding**
   - Adiciona informação de ordem (posição da palavra na frase)

4. **Self-Attention (Q, K, V)**
   - O modelo aprende relações entre tokens

   Analogia:
   - Query (Q): o que estou procurando
   - Key (K): onde procurar
   - Value (V): informação encontrada

5. **Causal Masking**
   - Impede o modelo de ver o futuro
   - Implementado com `torch.tril`

6. **Next-Token Prediction**
   - O modelo aprende a prever o próximo token

---

## Exemplo de Treinamento

Entrada:
```

o gato subiu no

```

Alvo:
```

gato subiu no telhado

```

O modelo aprende a prever:

```

telhado

```

---

## Geração de Texto

Após o treino:

1. Recebe um prompt
2. Prediz o próximo token
3. Adiciona ao contexto
4. Repete

Estratégias:
- Greedy
- Temperature
- Top-k / Top-p

---

## Estrutura do Projeto

```

micro-llama/
├── scripts/download_data.py
├── src/micro_llama/
│   ├── config.py       # ModelConfig, TrainConfig
│   ├── tokenizer.py
│   ├── dataset.py      # leitura, split treino/val, batches
│   ├── model.py        # atenção, bloco, MicroLlama
│   ├── train.py
│   ├── checkpoint.py   # salvar/carregar checkpoint completo
│   ├── generate.py
│   └── data/data.txt
├── tests/
├── docs/
└── README.md

```

---

## Como usar

### 0. Instalar

```bash
pip install -e ".[dev]"      # torch + pytest
# ou, sem instalar: export PYTHONPATH=$PYTHONPATH:$(pwd)/src
```

### 1. Preparar os dados

O corpus é um `.txt` simples. O padrão é `src/micro_llama/data/data.txt`.
Para baixar um corpus pronto (só biblioteca padrão):

```bash
python3 scripts/download_data.py tiny_shakespeare
python3 scripts/download_data.py tinystories --max-mb 20
```

Dica: um único livro só faz o modelo decorar o livro. Misture várias fontes.

### 2. Treinar o modelo

```bash
python3 -m micro_llama.train
python3 -m micro_llama.train --data src/micro_llama/data/datasets/tiny_shakespeare.txt --epochs 10
```

O treino usa batches aleatórios, separa 10% para validação e mostra loss e
perplexidade por época. Gera `model.pt`, um checkpoint **autossuficiente**
(pesos, configuração do modelo, vocabulário e estado do otimizador).

### 3. Gerar texto

```bash
python3 -m micro_llama.generate
```

```python
from micro_llama.generate import generate
generate("Era uma vez ", max_new_tokens=200, temperature=0.8, top_k=40, top_p=0.9)
```

### 4. Testes

```bash
pytest
```

---

## Estendendo o core (MoE, Mamba, ...)

O projeto é um **núcleo**: tokenizer, dados, treino, checkpoint e geração não
dependem do tipo de bloco. Para testar outra arquitetura, escreva um bloco que
siga o contrato do `TransformerBlock` e passe-o ao modelo:

```python
class MeuBloco(nn.Module):
    def __init__(self, config: ModelConfig): ...
    def forward(self, x):  # (N, seq_len, embed_size) -> mesmo shape
        ...

model = MicroLlama(config, block_cls=MeuBloco)
train(block_cls=MeuBloco)
```

> Nota: apesar do nome, esta é uma implementação **educacional decoder-only no
> estilo GPT** (LayerNorm, ReLU, posição absoluta). RMSNorm, RoPE, SwiGLU e KV
> cache da Llama original são evoluções planejadas.

---

## Roadmap de Aprendizado

### Fase 1 — Fundamentos
- [ ] Tokenização (caractere)
- [ ] Embeddings

### Fase 2 — Núcleo
- [ ] Self-Attention (Q, K, V)
- [ ] Transformer Block

### Fase 3 — Treinamento
- [ ] Pipeline de treino
- [ ] Loss (Cross-Entropy)
- [ ] Otimizador (Adam)

### Fase 4 — Inferência
- [ ] Geração de texto
- [ ] Sampling

### Fase 5 — Evolução
- [ ] Multi-head attention
- [ ] Tokenização BPE
- [ ] Dataset maior

---

## Limitações

Este projeto é educacional:

- Modelo pequeno
- Treinado com poucos dados
- Baixa generalização
- Não representa LLMs comerciais

---

## Referências

- Attention Is All You Need — https://arxiv.org/abs/1706.03762

- Language Models are Few-Shot Learners — https://arxiv.org/abs/2005.14165

- GPT-4 Technical Report — https://arxiv.org/abs/2303.08774

---

## Objetivo final

Ao concluir este projeto, você será capaz de:

- Entender como uma LLM funciona internamente
- Implementar uma versão simplificada do zero
- Explicar os principais conceitos de modelos modernos

---

## Contribuição

Projeto aberto para aprendizado coletivo.

---

## Autor

Gabriel Fernandes

