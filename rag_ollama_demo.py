"""
Demonstração de um sistema RAG (Retrieval-Augmented Generation) 100% local
usando Ollama.

Como funciona um RAG, em resumo:
  1. INDEXAÇÃO: os documentos são divididos em pedaços (chunks) e cada
     pedaço é convertido num vetor numérico (embedding) que representa
     o seu significado semântico.
  2. RECUPERAÇÃO (retrieval): quando o utilizador faz uma pergunta, essa
     pergunta também é convertida num embedding, e comparamos esse vetor
     com os vetores dos chunks guardados (via similaridade de cosseno)
     para encontrar os pedaços de texto mais relevantes.
  3. GERAÇÃO (generation): os pedaços mais relevantes são inseridos no
     prompt como "contexto", e o LLM (neste caso o Gemma) gera a resposta
     final com base nesse contexto — em vez de responder só com o que
     "decorou" durante o treino.

Requisitos:
  - Ollama instalado e em execução (https://ollama.com)
  - Modelo de embeddings:   ollama pull nomic-embed-text
  - Modelo de geração:      ollama pull gemma4   (ajuste GEN_MODEL abaixo
                             se o nome exato do teu modelo for diferente,
                             ex.: "gemma4:9b" — confirma com `ollama list`)
  - Biblioteca Python:      pip install ollama
"""

import ollama

# --------------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------------

EMBED_MODEL = "nomic-embed-text"  # modelo dedicado a gerar embeddings
GEN_MODEL = "gemma4"              # modelo de geração de texto (o teu Gemma)
TOP_K = 3                         # quantos chunks recuperar por pergunta


# --------------------------------------------------------------------------
# "Base de conhecimento" de exemplo
# Numa aplicação real, isto viria de PDFs, páginas web, bases de dados, etc.
# --------------------------------------------------------------------------

DOCUMENTOS = [
    "O Ollama é uma ferramenta que permite correr modelos de linguagem "
    "(LLMs) localmente no teu computador, sem depender de APIs na nuvem.",

    "RAG significa Retrieval-Augmented Generation. É uma técnica que "
    "combina um sistema de recuperação de informação com um modelo "
    "generativo, permitindo que o LLM responda com base em documentos "
    "externos em vez de depender apenas do que aprendeu no treino.",

    "Os embeddings são representações numéricas (vetores) de texto, "
    "criadas de forma que textos com significados parecidos fiquem "
    "próximos no espaço vetorial.",

    "A similaridade de cosseno é uma métrica que mede o ângulo entre "
    "dois vetores. Quanto mais próximo de 1, mais parecidos são os "
    "vetores em termos de direção, o que na prática indica maior "
    "semelhança semântica entre os textos.",

    "O modelo Gemma foi desenvolvido pela Google DeepMind e está "
    "disponível em várias versões, sendo possível correr localmente "
    "através do Ollama.",

    "Uma das vantagens de correr um RAG localmente é a privacidade: "
    "os dados nunca saem da tua máquina, o que é importante para "
    "documentos sensíveis ou confidenciais.",
]


# --------------------------------------------------------------------------
# Passo 1: Indexação — gerar embeddings para todos os documentos
# --------------------------------------------------------------------------

def gerar_embedding(texto: str) -> list[float]:
    """Chama o modelo de embeddings do Ollama e devolve o vetor resultante."""
    resposta = ollama.embed(model=EMBED_MODEL, input=texto)
    return resposta["embeddings"][0]


def indexar_documentos(documentos: list[str]) -> list[dict]:
    """Cria a 'base vetorial' em memória: cada entrada tem o texto original
    e o respetivo embedding."""
    print(f"A indexar {len(documentos)} documentos com o modelo "
          f"'{EMBED_MODEL}'...\n")
    base_vetorial = []
    for i, doc in enumerate(documentos, start=1):
        vetor = gerar_embedding(doc)
        base_vetorial.append({"id": i, "texto": doc, "embedding": vetor})
        print(f"  [{i}/{len(documentos)}] indexado ({len(vetor)} dimensões)")
    print()
    return base_vetorial


# --------------------------------------------------------------------------
# Passo 2: Recuperação — encontrar os documentos mais relevantes
# --------------------------------------------------------------------------

def similaridade_cosseno(v1: list[float], v2: list[float]) -> float:
    """Calcula a similaridade de cosseno entre dois vetores, sem depender
    de numpy, só para manter o exemplo simples e autocontido."""
    produto_escalar = sum(a * b for a, b in zip(v1, v2))
    norma1 = sum(a * a for a in v1) ** 0.5
    norma2 = sum(b * b for b in v2) ** 0.5
    if norma1 == 0 or norma2 == 0:
        return 0.0
    return produto_escalar / (norma1 * norma2)


def recuperar_contexto(pergunta: str, base_vetorial: list[dict],
                        top_k: int = TOP_K) -> list[dict]:
    """Converte a pergunta num embedding e devolve os top_k documentos
    mais semelhantes da base vetorial."""
    vetor_pergunta = gerar_embedding(pergunta)

    resultados = []
    for item in base_vetorial:
        score = similaridade_cosseno(vetor_pergunta, item["embedding"])
        resultados.append({**item, "score": score})

    resultados.sort(key=lambda x: x["score"], reverse=True)
    return resultados[:top_k]


# --------------------------------------------------------------------------
# Passo 3: Geração — construir o prompt com o contexto e chamar o Gemma
# --------------------------------------------------------------------------

def construir_prompt(pergunta: str, chunks_relevantes: list[dict]) -> str:
    contexto = "\n\n".join(
        f"[Trecho {c['id']}] {c['texto']}" for c in chunks_relevantes
    )
    return f"""Responde à pergunta do utilizador usando APENAS a informação
fornecida no contexto abaixo. Se o contexto não tiver a resposta, diz
claramente que não sabes com base nos documentos disponíveis.

Contexto:
{contexto}

Pergunta: {pergunta}

Resposta:"""


def gerar_resposta(pergunta: str, base_vetorial: list[dict]) -> None:
    chunks_relevantes = recuperar_contexto(pergunta, base_vetorial)

    print(f"Pergunta: {pergunta}\n")
    print("Trechos recuperados (por relevância):")
    for c in chunks_relevantes:
        print(f"  - (score={c['score']:.3f}) {c['texto'][:80]}...")
    print()

    prompt = construir_prompt(pergunta, chunks_relevantes)

    print(f"A gerar resposta com o modelo '{GEN_MODEL}'...\n")
    resposta = ollama.chat(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    print("Resposta do modelo:")
    print(resposta["message"]["content"])
    print("\n" + "=" * 80 + "\n")


# --------------------------------------------------------------------------
# Demonstração
# --------------------------------------------------------------------------

if __name__ == "__main__":
    base_vetorial = indexar_documentos(DOCUMENTOS)

    perguntas_exemplo = [
        "O que é RAG e para que serve?",
        "Porque é que correr modelos localmente ajuda na privacidade?",
        "Como é medida a semelhança entre dois embeddings?",
    ]

    for pergunta in perguntas_exemplo:
        gerar_resposta(pergunta, base_vetorial)

    # Modo interativo: descomenta as linhas abaixo para fazeres as tuas
    # próprias perguntas depois de correr o script.
    #
    # while True:
    #     pergunta = input("A tua pergunta (ou 'sair'): ")
    #     if pergunta.lower() == "sair":
    #         break
    #     gerar_resposta(pergunta, base_vetorial)
