# RAG Local com Ollama

Demonstração simples e autocontida de um pipeline **RAG (Retrieval-Augmented Generation)** a correr 100% localmente, usando [Ollama](https://ollama.com) para embeddings e geração de texto.

Sem APIs na nuvem, sem chaves de API, sem os teus dados a saírem da máquina.

## O que é um RAG?

RAG combina dois passos:

1. **Retrieval (recuperação)** — dada uma pergunta, procura-se nos documentos disponíveis os trechos mais relevantes semanticamente.
2. **Generation (geração)** — esses trechos são passados como contexto a um LLM, que gera a resposta final com base neles, em vez de depender apenas do que "decorou" durante o treino.

Isto permite que o modelo responda com informação atualizada, específica ou privada, que nunca fez parte dos seus dados de treino.

## Como funciona este script

```
Documentos → chunks → embeddings → base vetorial em memória
                                          │
Pergunta → embedding ──── similaridade ──┘
                             de cosseno
                                │
                      top-k trechos relevantes
                                │
                    prompt com contexto + pergunta
                                │
                         modelo Gemma (Ollama)
                                │
                            Resposta final
```

- **Embeddings**: gerados com o modelo `nomic-embed-text`.
- **Geração**: feita com o modelo `gemma4` (ajustável).
- **Similaridade**: implementada à mão (similaridade de cosseno), sem dependências externas de álgebra linear, para manter o exemplo fácil de ler.
- **Base vetorial**: uma simples lista em memória — não há base de dados vetorial externa, propositadamente, para focar na lógica do RAG.

## Requisitos

- [Ollama](https://ollama.com) instalado e em execução
- Python 3.9+
- Os modelos:

  ```bash
  ollama pull nomic-embed-text
  ollama pull gemma4
  ```

  > Confirma o nome exato do teu modelo de geração com `ollama list` — se necessário, ajusta a variável `GEN_MODEL` no topo do script (ex.: `gemma4:9b`).

## Instalação

```bash
git clone https://github.com/rsilva1977/rag-ollama-local
cd <nome-da-pasta>
pip install -r requirements.txt
```

## Utilização

```bash
python rag_ollama_demo.py
```

O script corre automaticamente três perguntas de exemplo contra uma pequena base de documentos incluída no próprio ficheiro. No final há um modo interativo comentado — basta descomentar as últimas linhas para fazeres as tuas próprias perguntas.

## Estrutura do projeto

```
.
├── rag_ollama_demo.py   # script principal
├── requirements.txt     # dependências Python
└── README.md
```

## Adaptar para os teus próprios documentos

Substitui a lista `DOCUMENTOS` no script pelos teus textos (podes carregá-los de ficheiros `.txt`, PDFs extraídos, etc.). Para bases de conhecimento maiores, considera:

- Dividir documentos longos em chunks mais pequenos (ex.: por parágrafo ou por número de tokens).
- Usar uma base de dados vetorial persistente (ex.: ChromaDB, Qdrant, FAISS) em vez da lista em memória.
- Guardar os embeddings em disco para não teres de os recalcular a cada execução.

## Licença

MIT — usa livremente para aprender, adaptar ou construir em cima disto.
