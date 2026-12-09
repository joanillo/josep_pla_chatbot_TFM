#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rag_josep_pla.py  (v4)

Novetat v4 (compatible amb la v3): respon() i genera() accepten en_text=funció,
que rep la resposta a trossos, a mesura que arriba, SENSE les referències [n].
La fa servir conversa.py per anar enviant frases a la síntesi de veu.

RAG complet (sense memòria) sobre l'obra de Josep Pla:
  1. Retrieval: recupera els chunks més rellevants de Qdrant.
  2. Prompt:    construeix el prompt amb context (system + user).
  3. Generació: envia el prompt a un model local d'Ollama i mostra la resposta.

Per defecte la sortida és neta: només la resposta.
Amb --verbose (-v) es mostra també la pregunta, el model, el mode, els chunks,
les fonts i els temps.

Es pot fer servir de dues maneres:
  - Des de la línia d'ordres (com fins ara).
  - Com a mòdul, des d'un altre script (p. ex. conversa.py). Els models es
    carreguen UN SOL COP i cada pregunta només paga la cerca i la generació:

        from rag_josep_pla import RagPla
        rag = RagPla(model="qwen3:8b", mode="1a_persona", top_k=8)
        rag.escalfa()                  # opcional: carrega-ho tot ara
        res = rag.respon("Què pensava de Palafrugell?")
        res["resposta"]

Requisits:
    pip install qdrant-client sentence-transformers ollama

Ús:
    python rag_josep_pla.py
    python rag_josep_pla.py "Com descriu Pla Palafrugell?"
    python rag_josep_pla.py "Pregunta" --verbose
    python rag_josep_pla.py "Pregunta" --model qwen3:8b --mode mixt --top 8 -v
    python rag_josep_pla.py "Pregunta" --mostra-prompt --sortida resultat.json
"""

# ---------------------------------------------------------------------------
# CONFIGURACIÓ
# ---------------------------------------------------------------------------
COLLECTION_NAME = "josep_pla"

QDRANT_URL = "http://localhost:6333"
QDRANT_API_KEY = None

EMBEDDING_MODEL = "BAAI/bge-m3"  # el MATEIX model que a la ingesta
QUERY_PREFIX = ""                # "query: " si fas servir multilingual-e5-large
EMBEDDING_DEVICE = None          # None = automàtic (GPU si n'hi ha); "cpu" per estalviar GPU
EMBEDDING_FP16 = False           # True: bge-m3 a mitja precisió a la GPU (la meitat de memòria)

PREGUNTA_PER_DEFECTE = "Què pensava Josep Pla de Jordi Pujol?"
TOP_K = 5

# Construcció del prompt
SCORE_MINIM = None          # p. ex. 0.45: descarta chunks poc rellevants (None = no filtra)
MAX_CHARS_CONTEXT = 12000   # ~3.000 tokens de context
MODE_PER_DEFECTE = "estricte"   # "estricte", "mixt", "1a_persona"

# Ollama
OLLAMA_HOST = "http://localhost:11434"
MODEL_PER_DEFECTE = "gemma3:12b"
NUM_CTX = 16384        # finestra de context. Ollama en posa una de petita per defecte
                       # i talla el prompt SENSE avisar. Més gran = més memòria de GPU.
TEMPERATURE = 0.2      # baixa: respostes més fidels al context
KEEP_ALIVE = -1        # quant temps es queda el model a la memòria d'Ollama després de
                       # respondre. -1 = indefinidament; "30m" = 30 minuts. Per defecte
                       # Ollama el descarrega als 5 minuts i la pregunta següent el recarrega.
# Models que tenen mode de raonament (<think>). Als altres no se'ls passa el paràmetre.
MODELS_AMB_RAONAMENT = ("qwen3",)   # cobreix qwen3:8b, qwen3.5:9b, qwen3.5:27b-q3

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


def te_raonament(model):
    return model.lower().startswith(MODELS_AMB_RAONAMENT)


# ---------------------------------------------------------------------------
# RAG PERSISTENT: es carrega un cop i respon moltes preguntes
# ---------------------------------------------------------------------------
class RagPla:
    """Manté carregats el model d'embeddings, el client de Qdrant i el d'Ollama.

    verbose=False: només s'escriu la resposta, sense les referències [n].
    verbose=True:  pregunta, model, mode, chunks, RESPOSTA amb [n], FONTS i temps.
    """

    def __init__(self, model=MODEL_PER_DEFECTE, mode=MODE_PER_DEFECTE, top_k=TOP_K,
                 verbose=False, pensa=False, mostra_pensament=False):
        if mode not in SYSTEM_PROMPTS:
            raise ValueError(f"Mode desconegut: {mode}. Opcions: {', '.join(SYSTEM_PROMPTS)}")
        self.model = model
        self.mode = mode
        self.top_k = top_k
        self.verbose = verbose
        self.pensa = pensa
        self.mostra_pensament = mostra_pensament
        self._embedder = None
        self._qdrant = None
        self._ollama = None

    def info(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    # --- Càrrega (només el primer cop) -------------------------------------
    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(EMBEDDING_MODEL, device=EMBEDDING_DEVICE)
            if EMBEDDING_FP16 and self._embedder.device.type == "cuda":
                self._embedder.half()
        return self._embedder

    @property
    def qdrant(self):
        if self._qdrant is None:
            from qdrant_client import QdrantClient
            self._qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        return self._qdrant

    @property
    def ollama(self):
        if self._ollama is None:
            import ollama
            self._ollama = ollama.Client(host=OLLAMA_HOST)
        return self._ollama

    def _opcions_ollama(self):
        # IMPORTANT: sempre les mateixes. Si num_ctx canvia, Ollama recarrega el model.
        return {"num_ctx": NUM_CTX, "temperature": TEMPERATURE}

    def escalfa(self):
        """Carrega ara tot el que la primera pregunta hauria de carregar:
        bge-m3 a la GPU, la connexió amb Qdrant i el model d'Ollama a la memòria."""
        self.embedder.encode(QUERY_PREFIX + "escalfament", normalize_embeddings=True,
                             show_progress_bar=False)
        self.qdrant.get_collection(COLLECTION_NAME)
        # Una petició sense missatges fa que Ollama carregui el model sense generar res
        self.ollama.chat(model=self.model, messages=[], options=self._opcions_ollama(),
                         keep_alive=KEEP_ALIVE)

    def allibera(self):
        """Descarrega el model d'Ollama de la memòria (per quan s'acaba la conversa)."""
        if self._ollama is not None:
            try:
                self._ollama.chat(model=self.model, messages=[], keep_alive=0)
            except Exception:
                pass

    # --- Una pregunta ------------------------------------------------------
    def recupera(self, pregunta):
        vector = self.embedder.encode(QUERY_PREFIX + pregunta, normalize_embeddings=True,
                                      show_progress_bar=False)
        return self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=vector.tolist(),
            limit=self.top_k,
            with_payload=True,
        ).points

    def genera(self, missatges, en_text=None):
        """Envia el prompt a Ollama en streaming, l'escriu i retorna (resposta, pensament).
        en_text: funció opcional que rep cada tros de resposta sense les referències [n]."""
        kwargs = dict(
            model=self.model,
            messages=missatges,
            stream=True,
            options=self._opcions_ollama(),
            keep_alive=KEEP_ALIVE,
        )
        if te_raonament(self.model):
            kwargs["think"] = self.pensa  # el raonament surt separat a message.thinking

        cites = self.verbose  # sense --verbose s'esborren les [n] de la sortida
        resposta, pensament = [], []
        capcalera_pensament = False
        filtre = None if cites else FiltreCites()
        filtre_veu = FiltreCites() if en_text else None  # la veu mai llegeix les [n]
        for tros in self.ollama.chat(**kwargs):
            msg = tros.message
            if getattr(msg, "thinking", None):
                pensament.append(msg.thinking)
                if self.mostra_pensament:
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
                if filtre_veu:
                    en_text(filtre_veu.afegeix(msg.content))
        if filtre:
            print(filtre.buida(), end="")
        if filtre_veu:
            en_text(filtre_veu.buida())
        print(flush=True)

        text = "".join(resposta)
        if not cites:
            text = treu_cites(text)
        # Per si alguna versió retorna el raonament dins el contingut
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return text, "".join(pensament)

    def respon(self, pregunta, mostra_prompt=False, en_text=None):
        """Fa tot el RAG per a una pregunta. Escriu la resposta en streaming i
        retorna un diccionari amb la resposta, les fonts, el prompt i els temps.
        en_text: funció opcional que rep la resposta a trossos, sense [n]."""
        # 1. Retrieval
        t0 = time.time()
        resultats = self.recupera(pregunta)
        seleccionats = selecciona_chunks(resultats)
        t_retrieval = time.time() - t0

        self.info(f"\nPregunta: {pregunta}")
        self.info(f"Model: {self.model}  |  Mode: {self.mode}  |  "
                  f"Chunks recuperats: {len(resultats)}, al prompt: {len(seleccionats)}")

        # 2. Prompt
        missatges = construeix_prompt(pregunta, seleccionats, self.mode)
        if mostra_prompt:
            print("\n" + "=" * 80 + "\nSYSTEM\n" + "=" * 80)
            print(missatges[0]["content"])
            print("\n" + "=" * 80 + "\nUSER\n" + "=" * 80)
            print(missatges[1]["content"])

        # 3. Generació
        self.info("\n" + "=" * 80 + "\nRESPOSTA\n" + "=" * 80)
        t1 = time.time()
        resposta, pensament = self.genera(missatges, en_text=en_text)
        t_generacio = time.time() - t1

        # Fonts
        self.info("=" * 80 + "\nFONTS\n" + "=" * 80)
        fonts = []
        for i, (punt, _) in enumerate(seleccionats, start=1):
            p = punt.payload or {}
            fonts.append({
                "n": i, "score": punt.score, "title": p.get("title"), "doc_id": p.get("doc_id"),
                "section": p.get("section"), "chunk_index": p.get("chunk_index"), "url": p.get("url"),
            })
            linia = f"[{i}] {p.get('title', '?')}"
            if p.get("section"):
                linia += f" — {p['section']}"
            linia += f"  (score {punt.score:.3f})"
            if p.get("url"):
                linia += f"\n    {p['url']}"
            self.info(linia)
        self.info(f"\nTemps: retrieval {t_retrieval:.1f}s  |  generació {t_generacio:.1f}s")

        return {
            "pregunta": pregunta,
            "model": self.model,
            "mode": self.mode,
            "messages": missatges,
            "fonts": fonts,
            "resposta": resposta,
            "pensament": pensament or None,
            "temps": {"retrieval": round(t_retrieval, 2), "generacio": round(t_generacio, 2)},
        }


def missatge_error(e):
    """Text entenedor per als errors habituals d'Ollama. None si no és d'Ollama."""
    import ollama
    if isinstance(e, ollama.ResponseError):
        return (f"Error d'Ollama: {e.error}\n"
                f"Comprova que el model existeix amb 'ollama list'.")
    if isinstance(e, ConnectionError):
        return f"No puc connectar amb Ollama a {OLLAMA_HOST}. Està en marxa ('ollama serve')?"
    return None


# ---------------------------------------------------------------------------
# MAIN (línia d'ordres)
# ---------------------------------------------------------------------------
def main():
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
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Mostra pregunta, model, mode, chunks, fonts i temps. "
                             "Sense aquesta opció només es mostra la resposta.")
    args = parser.parse_args()

    if not args.verbose:
        silencia_llibreries()

    rag = RagPla(model=args.model, mode=args.mode, top_k=args.top, verbose=args.verbose,
                 pensa=args.pensa, mostra_pensament=args.mostra_pensament)
    try:
        resultat = rag.respon(args.pregunta, mostra_prompt=args.mostra_prompt)
    except Exception as e:
        msg = missatge_error(e)
        if msg is None:
            raise
        sys.exit("\n" + msg)

    if args.sortida:
        with open(args.sortida, "w", encoding="utf-8") as f:
            json.dump(resultat, f, ensure_ascii=False, indent=2)
        rag.info(f"Desat a {args.sortida}")


if __name__ == "__main__":
    main()
