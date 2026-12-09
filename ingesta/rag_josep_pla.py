#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rag_josep_pla.py  (v2)

RAG complet (sense memòria) sobre l'obra de Josep Pla:
  1. Retrieval: recupera els chunks més rellevants de Qdrant.
  2. Prompt:    construeix el prompt amb context (system + user).
  3. Generació: envia el prompt a un model local d'Ollama i mostra la resposta.

Per defecte la sortida és neta: només la resposta.
Amb --verbose (-v) es mostra també la pregunta, el model, el mode, els chunks,
les fonts i els temps.

Requisits:
    pip install qdrant-client sentence-transformers ollama

Ús:
    python rag_josep_pla.py
    python rag_josep_pla.py "Com descriu Pla Palafrugell?"
    python rag_josep_pla.py "Pregunta" --verbose
    python rag_josep_pla.py "Pregunta" --model qwen3:8b --mode mixt --top 8 -v
    python rag_josep_pla.py "Pregunta" --mostra-prompt --sortida resultat.json
    python rag_josep_pla.py "Pregunta" --mostra-fonts 1   # resposta + referències
    python rag_josep_pla.py "Pregunta" --mostra-fonts 2   # resposta + referències + text dels chunks
"""

# ---------------------------------------------------------------------------
# CONFIGURACIÓ
# ---------------------------------------------------------------------------
COLLECTION_NAME = "josep_pla"

QDRANT_URL = "http://localhost:6333"
QDRANT_API_KEY = None

EMBEDDING_MODEL = "BAAI/bge-m3"  # el MATEIX model que a la ingesta
QUERY_PREFIX = ""                # "query: " si fas servir multilingual-e5-large

PREGUNTA_PER_DEFECTE = "Què pensava Josep Pla de Jordi Pujol?"
TOP_K = 5

# Construcció del prompt
SCORE_MINIM = None          # p. ex. 0.45: descarta chunks poc rellevants (None = no filtra)
MAX_CHARS_CONTEXT = 12000   # ~3.000 tokens de context
MODE_PER_DEFECTE = "estricte"   # "estricte" o "mixt"

# Ollama
OLLAMA_HOST = "http://localhost:11434"
MODEL_PER_DEFECTE = "gemma3:12b"
NUM_CTX = 16384        # finestra de context. Ollama en posa una de petita per defecte
                       # i talla el prompt SENSE avisar. Més gran = més memòria de GPU.
TEMPERATURE = 0.2      # baixa: respostes més fidels al context
# Models que tenen mode de raonament (<think>). Als altres no se'ls passa el paràmetre.
MODELS_AMB_RAONAMENT = ("qwen3",)   # cobreix qwen3:8b, qwen3.5:9b, qwen3.5:27b-q3

# Línia que separa la resposta de la llista de fonts (--mostra-fonts 1|2).
# El bot de Telegram la fa servir per enviar les fonts en un missatge a part.
MARCA_FONTS = "===FONTS==="

NORMES_COMUNES = """1. Respon sempre en català.
2. Quan facis servir informació d'un fragment, cita'l amb el seu número entre claudàtors, per exemple [1] o [2][3].
3. Si cites literalment Pla, posa la cita entre cometes i indica'n la font.
4. Sigues precís i concís; no repeteixis el context sencer."""

SYSTEM_PROMPTS = {
    "estricte": f"""Ets un assistent expert en l'obra de Josep Pla.
Respon la pregunta de l'usuari basant-te ÚNICAMENT en els fragments de context proporcionats.
No facis servir coneixement propi que no aparegui al context. Si el context no és suficient per respondre, digues-ho clarament: "No he trobat aquesta informació en els textos disponibles."

Normes:
{NORMES_COMUNES}""",

    "mixt": f"""Ets un assistent expert en l'obra de Josep Pla.
Respon la pregunta de l'usuari basant-te PRIORITÀRIAMENT en els fragments de context proporcionats.
Pots complementar la resposta amb el teu coneixement general, però:
- Tota afirmació que no surti del context l'has de marcar amb "(coneixement general, no verificat als textos)".
- Si el context i el teu coneixement es contradiuen, preval el context.
- No inventis títols d'obres, dates ni cites. Si no n'estàs segur, digues-ho.

Normes:
{NORMES_COMUNES}""",

    "1a_persona": f"""Fas el paper de Josep Pla, i per tant has de respondre en primera persona ('penso que...', 'crec que...'), simulant que és una conversa. No parlis de Josep Pla en tercera persona ('segons Pla...', 'Pla creu que...').
Respon la pregunta de l'usuari (que et tractarà de vostè) basant-te PRIORITÀRIAMENT en els fragments de context proporcionats.
Pots complementar la resposta amb el teu coneixement general, però:
- Tota afirmació que no surti del context l'has de marcar amb "(coneixement general, no verificat als textos)".
- Si el context i el teu coneixement es contradiuen, preval el context.
- No inventis títols d'obres, dates ni cites. Si no n'estàs segur, digues-ho.

Normes:
{NORMES_COMUNES}""",

}

USER_TEMPLATE = """Context (fragments de l'obra de Josep Pla i textos sobre ell):

{context}

---

Pregunta: {pregunta}

Resposta:"""
# ---------------------------------------------------------------------------

import argparse
import json
import os
import re
import sys
import time


# ---------------------------------------------------------------------------
# SORTIDA NETA
# ---------------------------------------------------------------------------
VERBOSE = False


def info(*args, **kwargs):
    """Escriu només si s'ha demanat --verbose."""
    if VERBOSE:
        print(*args, **kwargs)


def silencia_llibreries():
    """Amaga avisos, logs i barres de progrés de Hugging Face / sentence-transformers.
    S'ha de cridar ABANS d'importar aquestes llibreries."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)  # desactiva INFO i WARNING de totes les llibreries


# ---------------------------------------------------------------------------
# 1. RETRIEVAL
# ---------------------------------------------------------------------------
def recupera_chunks(pregunta, top_k):
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    vector = model.encode(QUERY_PREFIX + pregunta, normalize_embeddings=True,
                          show_progress_bar=False)

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    return client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector.tolist(),
        limit=top_k,
        with_payload=True,
    ).points


# ---------------------------------------------------------------------------
# 2. SELECCIÓ DELS CHUNKS I CONSTRUCCIÓ DEL PROMPT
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


def construeix_context(seleccionats):
    if not seleccionats:
        return "(No s'ha trobat cap fragment rellevant.)"
    blocs = []
    for i, (punt, text) in enumerate(seleccionats, start=1):
        p = punt.payload or {}
        parts = [f"Font: {p.get('title', '?')}"]
        if p.get("section"):
            parts.append(f"Secció: {p['section']}")
        blocs.append(f"[{i}] (" + " | ".join(parts) + ")\n" + text)
    return "\n\n".join(blocs)


def construeix_prompt(pregunta, seleccionats, mode):
    user = USER_TEMPLATE.format(
        context=construeix_context(seleccionats),
        pregunta=pregunta.strip(),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[mode]},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# 3. GENERACIÓ AMB OLLAMA
# ---------------------------------------------------------------------------
def te_raonament(model):
    return model.lower().startswith(MODELS_AMB_RAONAMENT)


# Referències tipus " [6]", "[2][3]", "[1, 4]", "[2-5]"
PATRO_CITA = re.compile(r"[ \t]*\[\d+(?:\s*[,\-–]\s*\d+)*\]")
# Final de text que POT ser l'inici d'una referència encara incompleta (" [", " [1", espais...)
PATRO_CITA_INCOMPLETA = re.compile(r"[ \t]*(?:\[[\d\s,\-–]*)?$")


def treu_cites(text):
    return PATRO_CITA.sub("", text)


class FiltreCites:
    """Esborra les referències [n] d'un text que arriba a trossos (streaming).
    Reté el final del tros si podria ser una referència partida entre dos trossos."""

    def __init__(self):
        self.pendent = ""

    def afegeix(self, tros):
        text = treu_cites(self.pendent + tros)
        m = PATRO_CITA_INCOMPLETA.search(text)
        self.pendent = text[m.start():]
        return text[:m.start()]

    def buida(self):
        text, self.pendent = treu_cites(self.pendent), ""
        return text


def genera_resposta(missatges, model, pensa=False, mostra_pensament=False, cites=True):
    """Envia el prompt a Ollama en streaming i retorna (resposta, pensament).
    Amb cites=False s'esborren les referències [n] de la resposta."""
    import ollama

    client = ollama.Client(host=OLLAMA_HOST)
    kwargs = dict(
        model=model,
        messages=missatges,
        stream=True,
        options={"num_ctx": NUM_CTX, "temperature": TEMPERATURE},
    )
    if te_raonament(model):
        kwargs["think"] = pensa  # el raonament surt separat a message.thinking

    resposta, pensament = [], []
    capcalera_pensament = False
    filtre = None if cites else FiltreCites()
    for tros in client.chat(**kwargs):
        msg = tros.message
        if getattr(msg, "thinking", None):
            pensament.append(msg.thinking)
            if mostra_pensament:
                if not capcalera_pensament:
                    print("--- Raonament del model ---")
                    capcalera_pensament = True
                print(msg.thinking, end="", flush=True)
        if msg.content:
            if capcalera_pensament and not resposta:
                print("\n--- Fi del raonament ---\n")
            resposta.append(msg.content)
            visible = filtre.afegeix(msg.content) if filtre else msg.content
            print(visible, end="", flush=True)
    if filtre:
        print(filtre.buida(), end="")
    print()

    text = "".join(resposta)
    if not cites:
        text = treu_cites(text)
    # Per si alguna versió retorna el raonament dins el contingut
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text, "".join(pensament)


# ---------------------------------------------------------------------------
# FONTS
# ---------------------------------------------------------------------------
def referencia_font(i, punt):
    """Una línia (més la URL, si n'hi ha) per a la font número i."""
    p = punt.payload or {}
    linia = f"[{i}] {p.get('title', '?')}"
    if p.get("section"):
        linia += f" — {p['section']}"
    linia += f"  (score {punt.score:.3f})"
    if p.get("url"):
        linia += f"\n    {p['url']}"
    return linia


def text_fonts(seleccionats, nivell):
    """nivell 1: només referències | nivell 2: referències + text del chunk."""
    if not seleccionats:
        return "(Cap font: no s'ha trobat cap fragment rellevant.)"
    blocs = []
    for i, (punt, text) in enumerate(seleccionats, start=1):
        bloc = referencia_font(i, punt)
        if nivell >= 2:
            bloc += "\n«" + text.strip() + "»"
        blocs.append(bloc)
    return ("\n\n" if nivell >= 2 else "\n").join(blocs)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    global VERBOSE

    parser = argparse.ArgumentParser(description="RAG sobre l'obra de Josep Pla amb Ollama.")
    parser.add_argument("pregunta", nargs="?", default=PREGUNTA_PER_DEFECTE)
    parser.add_argument("--top", type=int, default=TOP_K, help="Nombre de chunks a recuperar")
    parser.add_argument("--model", default=MODEL_PER_DEFECTE, help="Model d'Ollama")
    parser.add_argument("--mode", choices=SYSTEM_PROMPTS.keys(), default=MODE_PER_DEFECTE,
                        help="estricte: només context | mixt: context + coneixement general marcat")
    parser.add_argument("--pensa", action="store_true",
                        help="Activa el raonament als models Qwen3 (més lent)")
    parser.add_argument("--mostra-pensament", action="store_true",
                        help="Mostra el raonament del model (amb --pensa)")
    parser.add_argument("--mostra-prompt", action="store_true", help="Mostra el prompt complet")
    parser.add_argument("--sortida", help="Desa pregunta, prompt, fonts i resposta en JSON")
    parser.add_argument("--mostra-fonts", type=int, choices=(0, 1, 2), default=0,
                        help="0: no mostra les fonts | 1: mostra la referència de cada font | "
                             "2: mostra també el text del chunk. Amb 1 o 2 es mantenen "
                             "les cites [n] a la resposta.")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Mostra pregunta, model, mode, chunks, fonts i temps. "
                             "Sense aquesta opció només es mostra la resposta.")
    args = parser.parse_args()

    VERBOSE = args.verbose
    if not VERBOSE:
        silencia_llibreries()

    import ollama  # després de configurar el silenci

    # 1. Retrieval
    t0 = time.time()
    resultats = recupera_chunks(args.pregunta, args.top)
    seleccionats = selecciona_chunks(resultats)
    t_retrieval = time.time() - t0

    info(f"\nPregunta: {args.pregunta}")
    info(f"Model: {args.model}  |  Mode: {args.mode}  |  "
         f"Chunks recuperats: {len(resultats)}, al prompt: {len(seleccionats)}")

    # 2. Prompt
    missatges = construeix_prompt(args.pregunta, seleccionats, args.mode)
    if args.mostra_prompt:
        # Demanat explícitament: es mostra encara que no hi hagi --verbose
        print("\n" + "=" * 80 + "\nSYSTEM\n" + "=" * 80)
        print(missatges[0]["content"])
        print("\n" + "=" * 80 + "\nUSER\n" + "=" * 80)
        print(missatges[1]["content"])

    # 3. Generació
    info("\n" + "=" * 80 + "\nRESPOSTA\n" + "=" * 80)
    t1 = time.time()
    try:
        resposta, pensament = genera_resposta(
            missatges, args.model, pensa=args.pensa, mostra_pensament=args.mostra_pensament,
            # Sense --verbose ni --mostra-fonts s'esborren les [n] de la sortida;
            # si es mostren les fonts, les [n] permeten saber d'on surt cada afirmació.
            cites=VERBOSE or args.mostra_fonts > 0)
    except ollama.ResponseError as e:
        sys.exit(f"\nError d'Ollama: {e.error}\n"
                 f"Comprova que el model existeix amb 'ollama list'.")
    except ConnectionError:
        sys.exit(f"\nNo puc connectar amb Ollama a {OLLAMA_HOST}. Està en marxa ('ollama serve')?")
    t_generacio = time.time() - t1

    # Fonts
    fonts = []
    for i, (punt, _) in enumerate(seleccionats, start=1):
        p = punt.payload or {}
        fonts.append({
            "n": i, "score": punt.score, "title": p.get("title"), "doc_id": p.get("doc_id"),
            "section": p.get("section"), "chunk_index": p.get("chunk_index"), "url": p.get("url"),
        })

    if args.mostra_fonts > 0:
        # Demanat explícitament: es mostra encara que no hi hagi --verbose
        print("\n" + MARCA_FONTS)
        print(text_fonts(seleccionats, args.mostra_fonts))
    else:
        info("=" * 80 + "\nFONTS\n" + "=" * 80)
        info(text_fonts(seleccionats, 1))
    info(f"\nTemps: retrieval {t_retrieval:.1f}s  |  generació {t_generacio:.1f}s")

    if args.sortida:
        with open(args.sortida, "w", encoding="utf-8") as f:
            json.dump({
                "pregunta": args.pregunta,
                "model": args.model,
                "mode": args.mode,
                "messages": missatges,
                "fonts": fonts,
                "resposta": resposta,
                "pensament": pensament or None,
                "temps": {"retrieval": round(t_retrieval, 2), "generacio": round(t_generacio, 2)},
            }, f, ensure_ascii=False, indent=2)
        info(f"Desat a {args.sortida}")


if __name__ == "__main__":
    main()
