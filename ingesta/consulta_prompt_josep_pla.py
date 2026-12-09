#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
consulta_prompt_josep_pla.py

1. Recupera els chunks més rellevants de la col·lecció per a una pregunta.
2. Construeix el prompt amb context (system + user) per enviar-lo a un LLM.

Sense memòria: cada pregunta és independent.

Ús:
    python consulta_prompt_josep_pla.py
    python consulta_prompt_josep_pla.py "Una altra pregunta" --top 8
    python consulta_prompt_josep_pla.py "Pregunta" --sortida prompt.json
"""

# ---------------------------------------------------------------------------
# CONFIGURACIÓ
# ---------------------------------------------------------------------------
COLLECTION_NAME = "josep_pla"

QDRANT_URL = "http://localhost:6333"
QDRANT_API_KEY = None

EMBEDDING_MODEL = "BAAI/bge-m3"  # el MATEIX model que a la ingesta
QUERY_PREFIX = ""                # "query: " si fas servir multilingual-e5-large

PREGUNTA_PER_DEFECTE = "Quines relacions podem establir entre Josep Pla i Bob Dylan?"
TOP_K = 5

# Construcció del prompt
SCORE_MINIM = None          # p. ex. 0.45: descarta chunks poc rellevants (None = no filtra)
MAX_CHARS_CONTEXT = 12000   # ~3.000 tokens; ha de cabre al num_ctx del model d'Ollama

SYSTEM_PROMPT = """Ets un assistent expert en l'obra de Josep Pla.
Respon la pregunta de l'usuari basant-te ÚNICAMENT en els fragments de context proporcionats.

Normes:
1. Respon sempre en català.
2. No inventis informació que no aparegui al context. Si el context no és suficient per respondre, digues-ho clarament: "No he trobat aquesta informació en els textos disponibles."
3. Quan facis servir informació d'un fragment, cita'l amb el seu número entre claudàtors, per exemple [1] o [2][3].
4. Si cites literalment Pla, posa la cita entre cometes i indica'n la font.
5. Sigues precís i concís; no repeteixis el context sencer."""

USER_TEMPLATE = """Context (fragments de l'obra de Josep Pla i textos sobre ell):

{context}

---

Pregunta: {pregunta}

Resposta:"""
# ---------------------------------------------------------------------------

import argparse
import json

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# 1. RETRIEVAL
# ---------------------------------------------------------------------------
def recupera_chunks(pregunta, top_k):
    model = SentenceTransformer(EMBEDDING_MODEL)
    vector = model.encode(QUERY_PREFIX + pregunta, normalize_embeddings=True)

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    return client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector.tolist(),
        limit=top_k,
        with_payload=True,
    ).points


# ---------------------------------------------------------------------------
# 2. SELECCIÓ DELS CHUNKS QUE ENTREN AL PROMPT
# ---------------------------------------------------------------------------
def selecciona_chunks(resultats):
    """Filtra per score, elimina duplicats i respecta el límit de caràcters.
    Qdrant ja els retorna ordenats per score descendent."""
    seleccionats = []
    vistos = set()
    total_chars = 0

    for punt in resultats:
        p = punt.payload or {}
        text = (p.get("text") or "").strip()
        if not text:
            continue
        if SCORE_MINIM is not None and punt.score < SCORE_MINIM:
            continue

        clau = " ".join(text.lower().split())
        if clau in vistos:
            continue
        vistos.add(clau)

        if total_chars + len(text) > MAX_CHARS_CONTEXT:
            restant = MAX_CHARS_CONTEXT - total_chars
            if restant > 300:  # només trunquem si en queda un tros útil
                text = text[:restant].rsplit(" ", 1)[0] + " […]"
                seleccionats.append((punt, text))
            break

        seleccionats.append((punt, text))
        total_chars += len(text)

    return seleccionats


# ---------------------------------------------------------------------------
# 3. CONSTRUCCIÓ DEL PROMPT
# ---------------------------------------------------------------------------
def capcalera_chunk(i, payload):
    parts = [f"Font: {payload.get('title', '?')}"]
    if payload.get("section"):
        parts.append(f"Secció: {payload['section']}")
    return f"[{i}] (" + " | ".join(parts) + ")"


def construeix_context(seleccionats):
    if not seleccionats:
        return "(No s'ha trobat cap fragment rellevant.)"
    blocs = []
    for i, (punt, text) in enumerate(seleccionats, start=1):
        blocs.append(capcalera_chunk(i, punt.payload or {}) + "\n" + text)
    return "\n\n".join(blocs)


def construeix_prompt(pregunta, seleccionats):
    user = USER_TEMPLATE.format(
        context=construeix_context(seleccionats),
        pregunta=pregunta.strip(),
    )
    # Format directe per a ollama.chat(model=..., messages=missatges)
    missatges = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    return missatges


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Retrieval + construcció del prompt.")
    parser.add_argument("pregunta", nargs="?", default=PREGUNTA_PER_DEFECTE)
    parser.add_argument("--top", type=int, default=TOP_K, help="Nombre de chunks")
    parser.add_argument("--sortida", help="Desa el prompt i les fonts en un fitxer JSON")
    args = parser.parse_args()

    resultats = recupera_chunks(args.pregunta, args.top)
    seleccionats = selecciona_chunks(resultats)
    missatges = construeix_prompt(args.pregunta, seleccionats)

    # Resum del retrieval
    print(f"\nPregunta: {args.pregunta}")
    print(f"Chunks recuperats: {len(resultats)}  |  al prompt: {len(seleccionats)}\n")
    for i, (punt, _) in enumerate(seleccionats, start=1):
        p = punt.payload or {}
        print(f"  [{i}] score={punt.score:.4f}  {p.get('title', '?')}  "
              f"({p.get('doc_id', '?')}, chunk {p.get('chunk_index', '?')}/{p.get('n_chunks', '?')})")

    # Prompt final
    print("\n" + "=" * 80)
    print("SYSTEM")
    print("=" * 80)
    print(missatges[0]["content"])
    print("\n" + "=" * 80)
    print("USER")
    print("=" * 80)
    print(missatges[1]["content"])
    print("=" * 80)
    n_chars = sum(len(m["content"]) for m in missatges)
    print(f"Mida del prompt: {n_chars} caràcters (~{n_chars // 4} tokens)")

    if args.sortida:
        fonts = [
            {
                "n": i,
                "score": punt.score,
                "title": (punt.payload or {}).get("title"),
                "doc_id": (punt.payload or {}).get("doc_id"),
                "section": (punt.payload or {}).get("section"),
                "chunk_index": (punt.payload or {}).get("chunk_index"),
                "url": (punt.payload or {}).get("url"),
            }
            for i, (punt, _) in enumerate(seleccionats, start=1)
        ]
        with open(args.sortida, "w", encoding="utf-8") as f:
            json.dump({"pregunta": args.pregunta, "messages": missatges, "fonts": fonts},
                      f, ensure_ascii=False, indent=2)
        print(f"Desat a {args.sortida}")


if __name__ == "__main__":
    main()
