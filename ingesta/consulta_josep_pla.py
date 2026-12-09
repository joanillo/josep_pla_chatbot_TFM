#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
consulta_josep_pla.py

Recupera els chunks més rellevants de la col·lecció per a una pregunta.

Ús:
    python consulta_josep_pla.py
    python consulta_josep_pla.py "Una altra pregunta" --top 8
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
# ---------------------------------------------------------------------------

import argparse

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


def main():
    parser = argparse.ArgumentParser(description="Consulta semàntica a Qdrant.")
    parser.add_argument("pregunta", nargs="?", default=PREGUNTA_PER_DEFECTE)
    parser.add_argument("--top", type=int, default=TOP_K, help="Nombre de chunks")
    args = parser.parse_args()

    model = SentenceTransformer(EMBEDDING_MODEL)
    vector = model.encode(QUERY_PREFIX + args.pregunta, normalize_embeddings=True)

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    resultats = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector.tolist(),
        limit=args.top,
        with_payload=True,
    ).points

    print(f"\nPregunta: {args.pregunta}\n")
    if not resultats:
        print("Cap resultat.")
        return

    for i, punt in enumerate(resultats, start=1):
        p = punt.payload or {}
        print("=" * 80)
        print(f"#{i}  score={punt.score:.4f}")
        print(f"Font:    {p.get('title', '?')}  ({p.get('doc_id', '?')})")
        if p.get("section"):
            print(f"Secció:  {p['section']}")
        print(f"Chunk:   {p.get('chunk_index', '?')}/{p.get('n_chunks', '?')}")
        if p.get("url"):
            print(f"URL:     {p['url']}")
        print("-" * 80)
        print(p.get("text", ""))
    print("=" * 80)


if __name__ == "__main__":
    main()
