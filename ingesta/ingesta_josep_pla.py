#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ingesta_josep_pla.py

Fa la ingesta d'un fitxer de chunks (.jsonl) a la col·lecció de Qdrant.

Ús:
    python ingesta_josep_pla.py ruta/al/fitxer.chunks.jsonl

Cada línia del JSONL ha de tenir:
    {"id": "<uuid>", "text": "...", "metadata": {...}}

La col·lecció ha d'existir prèviament (creada amb curl, 1024 dimensions, Cosine).
Com que els id dels chunks són UUID deterministes, tornar a executar l'script
amb el mateix fitxer no duplica punts: els sobreescriu (upsert).
"""

# ---------------------------------------------------------------------------
# CONFIGURACIÓ
# ---------------------------------------------------------------------------
COLLECTION_NAME = "josep_pla"

QDRANT_URL = "http://localhost:6333"
QDRANT_API_KEY = None            # posa-hi la clau si el Qdrant en té

EMBEDDING_MODEL = "BAAI/bge-m3"  # ha de ser el MATEIX model que faràs servir per consultar
VECTOR_SIZE = 1024
# Prefix per als documents. bge-m3 no en necessita ("").
# Si fas servir intfloat/multilingual-e5-large, posa "passage: "
# (i a la consulta, "query: ").
PASSAGE_PREFIX = ""

BATCH_SIZE = 32                  # chunks per lot (embeddings + upsert)
# ---------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer


def llegeix_chunks(ruta: Path):
    """Llegeix el JSONL i retorna la llista de chunks vàlids."""
    chunks = []
    with ruta.open("r", encoding="utf-8") as f:
        for n_linia, linia in enumerate(f, start=1):
            linia = linia.strip()
            if not linia:
                continue
            try:
                chunk = json.loads(linia)
            except json.JSONDecodeError as e:
                print(f"  ⚠ Línia {n_linia}: JSON invàlid ({e}). S'omet.")
                continue
            if not chunk.get("id") or not chunk.get("text", "").strip():
                print(f"  ⚠ Línia {n_linia}: sense 'id' o 'text'. S'omet.")
                continue
            chunks.append(chunk)
    return chunks


def comprova_colleccio(client: QdrantClient):
    """Comprova que la col·lecció existeix i que la mida del vector quadra."""
    if not client.collection_exists(COLLECTION_NAME):
        sys.exit(
            f"✖ La col·lecció '{COLLECTION_NAME}' no existeix. "
            f"Crea-la primer amb la comanda curl."
        )
    info = client.get_collection(COLLECTION_NAME)
    vectors = info.config.params.vectors
    mida = getattr(vectors, "size", None)
    if mida is None:
        sys.exit(
            "✖ La col·lecció té vectors amb nom; aquest script espera "
            "un vector sense nom (Default)."
        )
    if mida != VECTOR_SIZE:
        sys.exit(
            f"✖ La col·lecció espera vectors de {mida} dimensions, "
            f"però l'script està configurat per a {VECTOR_SIZE}."
        )


def main():
    parser = argparse.ArgumentParser(
        description=f"Ingesta de chunks a la col·lecció Qdrant '{COLLECTION_NAME}'."
    )
    parser.add_argument("fitxer", type=Path, help="Ruta al fitxer .jsonl de chunks")
    args = parser.parse_args()

    if not args.fitxer.is_file():
        sys.exit(f"✖ No trobo el fitxer: {args.fitxer}")

    # 1. Connexió i comprovació de la col·lecció
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    comprova_colleccio(client)

    # 2. Lectura dels chunks
    print(f"→ Llegint {args.fitxer} ...")
    chunks = llegeix_chunks(args.fitxer)
    if not chunks:
        sys.exit("✖ No hi ha cap chunk vàlid al fitxer.")
    print(f"  {len(chunks)} chunks llegits.")

    # 3. Model d'embeddings
    print(f"→ Carregant el model {EMBEDDING_MODEL} ...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    dim_model = model.get_sentence_embedding_dimension()
    if dim_model != VECTOR_SIZE:
        sys.exit(
            f"✖ El model genera vectors de {dim_model} dimensions, "
            f"però la col·lecció n'espera {VECTOR_SIZE}."
        )

    # 4. Embeddings + upsert per lots
    total = len(chunks)
    pujats = 0
    for inici in range(0, total, BATCH_SIZE):
        lot = chunks[inici:inici + BATCH_SIZE]
        textos = [PASSAGE_PREFIX + c["text"] for c in lot]

        vectors = model.encode(
            textos,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        punts = []
        for chunk, vector in zip(lot, vectors):
            # Payload: el text + totes les metadades al primer nivell,
            # així es poden fer filtres directes (p. ex. per doc_id o year).
            payload = {"text": chunk["text"], **chunk.get("metadata", {})}
            punts.append(
                PointStruct(id=chunk["id"], vector=vector.tolist(), payload=payload)
            )

        client.upsert(collection_name=COLLECTION_NAME, points=punts, wait=True)
        pujats += len(punts)
        print(f"  {pujats}/{total} chunks pujats")

    # 5. Resum
    n_punts = client.count(COLLECTION_NAME, exact=True).count
    print(f"✔ Ingesta acabada: {pujats} chunks de {args.fitxer.name}.")
    print(f"  La col·lecció '{COLLECTION_NAME}' té ara {n_punts} punts en total.")


if __name__ == "__main__":
    main()
