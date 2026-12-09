#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rag_josep_pla.py  (v6)

RAG complet (sense memòria) sobre l'obra de Josep Pla:
  1. Retrieval: recupera els chunks més rellevants de Qdrant.
  2. Prompt:    construeix el prompt amb context (system + user).
  3. Generació: envia el prompt a un model local d'Ollama i mostra la resposta.

Per defecte la sortida és neta: només la resposta.
Amb --verbose (-v) es mostra també la pregunta, el model, el mode, els chunks,
les fonts i els temps.

Novetat v6: noms de variables, funcions, classes i opcions de línia d'ordres en
anglès (els comentaris i els textos per a l'usuari continuen en català).
  RagPla -> PlaRag, respon() -> answer(), escalfa() -> warm_up(), allibera() -> release()
  modes: estricte -> strict, mixt -> mixed, 1a_persona -> first_person

Es pot fer servir de dues maneres:
  - Des de la línia d'ordres.
  - Com a mòdul, des d'un altre script (p. ex. conversa_v3.py). Els models es
    carreguen UN SOL COP i cada pregunta només paga la cerca i la generació:

        from rag_josep_pla import PlaRag
        rag = PlaRag(model="qwen3:8b", mode="first_person", top_k=8)
        rag.warm_up()                  # opcional: carrega-ho tot ara
        res = rag.answer("Què pensava de Palafrugell?")
        res["answer"]

    answer() també accepta:
      on_text=funció       rep la resposta a trossos, a mesura que arriba, SENSE
                           les referències [n] (per enviar-la a la síntesi de veu)
      stop_event=Event     si s'activa, es talla la generació a mitges
                           (el diccionari retornat porta "interrupted": True)

Requisits:
    pip install qdrant-client sentence-transformers ollama

Ús:
    python rag_josep_pla.py
    python rag_josep_pla.py "Com descriu Pla Palafrugell?"
    python rag_josep_pla.py "Pregunta" --verbose
    python rag_josep_pla.py "Pregunta" --model qwen3:8b --mode mixed --top 8 -v
    python rag_josep_pla.py "Pregunta" --sources 2
    python rag_josep_pla.py "Pregunta" --show-prompt --json-out resultat.json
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

DEFAULT_QUESTION = "Què pensava Josep Pla de Jordi Pujol?"
TOP_K = 5

# Construcció del prompt
MIN_SCORE = None            # p. ex. 0.45: descarta chunks poc rellevants (None = no filtra)
MAX_CONTEXT_CHARS = 12000   # ~3.000 tokens de context
DEFAULT_MODE = "strict"     # "strict", "mixed", "first_person"

# Ollama
OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma3:12b"
NUM_CTX = 16384        # finestra de context. Ollama en posa una de petita per defecte
                       # i talla el prompt SENSE avisar. Més gran = més memòria de GPU.
TEMPERATURE = 0.2      # baixa: respostes més fidels al context
KEEP_ALIVE = -1        # quant temps es queda el model a la memòria d'Ollama després de
                       # respondre. -1 = indefinidament; "30m" = 30 minuts. Per defecte
                       # Ollama el descarrega als 5 minuts i la pregunta següent el recarrega.
# Models que tenen mode de raonament (<think>). Als altres no se'ls passa el paràmetre.
REASONING_MODELS = ("qwen3",)   # cobreix qwen3:8b, qwen3.5:9b, qwen3.5:27b-q3

COMMON_RULES = """1. Respon sempre en català.
2. Quan facis servir informació d'un fragment, cita'l amb el seu número entre claudàtors, per exemple [1] o [2][3].
3. Si cites literalment Pla, posa la cita entre cometes i indica'n la font.
4. Sigues precís i concís; no repeteixis el context sencer."""

SYSTEM_PROMPTS = {
    "strict": f"""Ets un assistent expert en l'obra de Josep Pla.
Respon la pregunta de l'usuari basant-te ÚNICAMENT en els fragments de context proporcionats.
No facis servir coneixement propi que no aparegui al context. Si el context no és suficient per respondre, digues-ho clarament: "No he trobat aquesta informació en els textos disponibles."

Normes:
{COMMON_RULES}""",

    "mixed": f"""Ets un assistent expert en l'obra de Josep Pla.
Respon la pregunta de l'usuari basant-te PRIORITÀRIAMENT en els fragments de context proporcionats.
Pots complementar la resposta amb el teu coneixement general, però:
- Tota afirmació que no surti del context l'has de marcar amb "(coneixement general, no verificat als textos)".
- Si el context i el teu coneixement es contradiuen, preval el context.
- No inventis títols d'obres, dates ni cites. Si no n'estàs segur, digues-ho.

Normes:
{COMMON_RULES}""",

    "first_person": f"""Fas el paper de Josep Pla, i per tant has de respondre en primera persona ('penso que...', 'crec que...'), simulant que és una conversa. No parlis de Josep Pla en tercera persona ('segons Pla...', 'Pla creu que...').
Respon la pregunta de l'usuari (que et tractarà de vostè) basant-te PRIORITÀRIAMENT en els fragments de context proporcionats.
Pots complementar la resposta amb el teu coneixement general, però:
- Tota afirmació que no surti del context l'has de marcar amb "(coneixement general, no verificat als textos)".
- Si el context i el teu coneixement es contradiuen, preval el context.
- No inventis títols d'obres, dates ni cites. Si no n'estàs segur, digues-ho.

Normes:
{COMMON_RULES}""",

}

# Colors ANSI (només s'usen amb PlaRag(colors=True))
COLOR_ANSWER = "\033[33m"      # groc
COLOR_INFO = "\033[94m"        # blau clar (verbose: chunks, fonts, temps)
COLOR_THINKING = "\033[2m"     # gris
COLOR_SOURCES = "\033[94m"     # blau clar (llista de fonts, opció --sources)
RESET = "\033[0m"

# Opció --sources: 0 = sense fonts | 1 = [n] al text + títols | 2 = [n] al text + fonts amb detall
SOURCES_LEVELS = (0, 1, 2)
EXCERPT_CHARS = 300   # amb --sources 2: caràcters del fragment que es mostren

USER_TEMPLATE = """Context (fragments de l'obra de Josep Pla i textos sobre ell):

{context}

---

Pregunta: {question}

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
def silence_libraries():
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
CITATION_RE = re.compile(r"[ \t]*\[\d+(?:\s*[,\-–]\s*\d+)*\]")
# Final de text que POT ser l'inici d'una referència encara incompleta (" [", " [1", espais...)
PARTIAL_CITATION_RE = re.compile(r"[ \t]*(?:\[[\d\s,\-–]*)?$")


def strip_citations(text):
    return CITATION_RE.sub("", text)


def cited_numbers(text):
    """Números de fragment citats al text: '[1] ... [2][3] ... [4-6]' -> [1, 2, 3, 4, 5, 6]."""
    numbers = set()
    for m in re.finditer(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]", text):
        for part in re.split(r"\s*,\s*", m.group(1)):
            bounds = re.split(r"\s*[-–]\s*", part)
            if len(bounds) == 2:
                first, last = int(bounds[0]), int(bounds[1])
                if 0 <= last - first <= 50:
                    numbers.update(range(first, last + 1))
            else:
                numbers.add(int(part))
    return sorted(numbers)


class CitationFilter:
    """Esborra les referències [n] d'un text que arriba a trossos (streaming).
    Reté el final del tros si podria ser una referència partida entre dos trossos."""

    def __init__(self):
        self.pending = ""

    def feed(self, chunk):
        text = strip_citations(self.pending + chunk)
        m = PARTIAL_CITATION_RE.search(text)
        self.pending = text[m.start():]
        return text[:m.start()]

    def flush(self):
        text, self.pending = strip_citations(self.pending), ""
        return text


# ---------------------------------------------------------------------------
# 2. SELECCIÓ DELS CHUNKS I CONSTRUCCIÓ DEL PROMPT
# ---------------------------------------------------------------------------
def select_chunks(results):
    """Filtra per score, elimina duplicats i respecta el límit de caràcters.
    Qdrant ja els retorna ordenats per score descendent."""
    selected = []
    seen = set()
    total_chars = 0

    for point in results:
        p = point.payload or {}
        text = (p.get("text") or "").strip()
        if not text:
            continue
        if MIN_SCORE is not None and point.score < MIN_SCORE:
            continue

        key = " ".join(text.lower().split())
        if key in seen:
            continue
        seen.add(key)

        if total_chars + len(text) > MAX_CONTEXT_CHARS:
            remaining = MAX_CONTEXT_CHARS - total_chars
            if remaining > 300:  # només trunquem si en queda un tros útil
                text = text[:remaining].rsplit(" ", 1)[0] + " […]"
                selected.append((point, text))
            break

        selected.append((point, text))
        total_chars += len(text)

    return selected


def build_context(selected):
    if not selected:
        return "(No s'ha trobat cap fragment rellevant.)"
    blocks = []
    for i, (point, text) in enumerate(selected, start=1):
        p = point.payload or {}
        parts = [f"Font: {p.get('title', '?')}"]
        if p.get("section"):
            parts.append(f"Secció: {p['section']}")
        blocks.append(f"[{i}] (" + " | ".join(parts) + ")\n" + text)
    return "\n\n".join(blocks)


def build_prompt(question, selected, mode):
    user = USER_TEMPLATE.format(
        context=build_context(selected),
        question=question.strip(),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[mode]},
        {"role": "user", "content": user},
    ]


def has_reasoning(model):
    return model.lower().startswith(REASONING_MODELS)


# ---------------------------------------------------------------------------
# RAG PERSISTENT: es carrega un cop i respon moltes preguntes
# ---------------------------------------------------------------------------
class PlaRag:
    """Manté carregats el model d'embeddings, el client de Qdrant i el d'Ollama.

    verbose=False:      només s'escriu la resposta, sense les referències [n].
    verbose=True:       pregunta, model, mode, chunks, RESPOSTA amb [n], FONTS i temps.
    colors=True:        resposta en groc, informació (verbose) en blau, raonament en gris.
    print_answer=False: no escriu la resposta en pantalla (p. ex. sortida només per veu).
    sources=0:          sense referències [n] ni fonts.
    sources=1:          referències [n] al text i, al final, el títol de les fonts citades.
    sources=2:          referències [n] al text i, al final, les fonts citades amb detall
                        (títol, secció, URL i un tros del fragment).
    """

    def __init__(self, model=DEFAULT_MODEL, mode=DEFAULT_MODE, top_k=TOP_K,
                 verbose=False, think=False, show_thinking=False, colors=False,
                 print_answer=True, sources=0):
        if mode not in SYSTEM_PROMPTS:
            raise ValueError(f"Mode desconegut: {mode}. Opcions: {', '.join(SYSTEM_PROMPTS)}")
        if sources not in SOURCES_LEVELS:
            raise ValueError(f"Valor de sources no vàlid: {sources}. Opcions: 0, 1, 2")
        self.sources = sources
        self.model = model
        self.mode = mode
        self.top_k = top_k
        self.verbose = verbose
        self.think = think
        self.show_thinking = show_thinking
        self.colors = colors
        self.print_answer = print_answer
        self._embedder = None
        self._qdrant = None
        self._ollama = None

    def _color(self, code):
        return code if self.colors else ""

    def info(self, *args, **kwargs):
        if self.verbose:
            text = " ".join(str(a) for a in args)
            print(self._color(COLOR_INFO) + text + self._color(RESET), **kwargs)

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

    def _ollama_options(self):
        # IMPORTANT: sempre les mateixes. Si num_ctx canvia, Ollama recarrega el model.
        return {"num_ctx": NUM_CTX, "temperature": TEMPERATURE}

    def warm_up(self):
        """Carrega ara tot el que la primera pregunta hauria de carregar:
        bge-m3 a la GPU, la connexió amb Qdrant i el model d'Ollama a la memòria."""
        self.embedder.encode(QUERY_PREFIX + "escalfament", normalize_embeddings=True,
                             show_progress_bar=False)
        self.qdrant.get_collection(COLLECTION_NAME)
        # Una petició sense missatges fa que Ollama carregui el model sense generar res
        self.ollama.chat(model=self.model, messages=[], options=self._ollama_options(),
                         keep_alive=KEEP_ALIVE)

    def release(self):
        """Descarrega el model d'Ollama de la memòria (per quan s'acaba la conversa)."""
        if self._ollama is not None:
            try:
                self._ollama.chat(model=self.model, messages=[], keep_alive=0)
            except Exception:
                pass

    # --- Una pregunta ------------------------------------------------------
    def retrieve(self, question):
        vector = self.embedder.encode(QUERY_PREFIX + question, normalize_embeddings=True,
                                      show_progress_bar=False)
        return self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=vector.tolist(),
            limit=self.top_k,
            with_payload=True,
        ).points

    def generate(self, messages, on_text=None, stop_event=None):
        """Envia el prompt a Ollama en streaming, l'escriu i retorna
        (resposta, raonament, interrompuda).
        on_text:    funció opcional que rep cada tros de resposta sense les referències [n].
        stop_event: threading.Event opcional; si s'activa, es talla la generació
                    (es tanca la connexió i Ollama deixa de generar)."""
        kwargs = dict(
            model=self.model,
            messages=messages,
            stream=True,
            options=self._ollama_options(),
            keep_alive=KEEP_ALIVE,
        )
        if has_reasoning(self.model):
            kwargs["think"] = self.think  # el raonament surt separat a message.thinking

        # Les [n] es mantenen en pantalla amb --verbose o --sources 1/2 (la veu mai les llegeix)
        keep_citations = self.verbose or self.sources > 0
        answer, thinking = [], []
        thinking_header = False
        interrupted = False
        screen_filter = None if keep_citations else CitationFilter()
        voice_filter = CitationFilter() if on_text else None  # la veu mai llegeix les [n]
        yellow, grey, reset = (self._color(COLOR_ANSWER), self._color(COLOR_THINKING),
                               self._color(RESET))

        def write(text):
            if self.print_answer and text:
                print(yellow + text + reset, end="", flush=True)

        stream = self.ollama.chat(**kwargs)
        try:
            for chunk in stream:
                if stop_event is not None and stop_event.is_set():
                    interrupted = True
                    break
                msg = chunk.message
                if getattr(msg, "thinking", None):
                    thinking.append(msg.thinking)
                    if self.show_thinking and self.print_answer:
                        if not thinking_header:
                            print(grey + "--- Raonament del model ---" + reset)
                            thinking_header = True
                        print(grey + msg.thinking + reset, end="", flush=True)
                if msg.content:
                    if thinking_header and not answer:
                        print(grey + "\n--- Fi del raonament ---\n" + reset)
                    answer.append(msg.content)
                    write(screen_filter.feed(msg.content) if screen_filter else msg.content)
                    if voice_filter:
                        on_text(voice_filter.feed(msg.content))
        finally:
            if hasattr(stream, "close"):
                stream.close()  # tanca la connexió: Ollama deixa de generar
        if screen_filter:
            write(screen_filter.flush())
        if voice_filter and not interrupted:
            on_text(voice_filter.flush())
        if self.print_answer:
            print(flush=True)

        text = "".join(answer)
        if not keep_citations:
            text = strip_citations(text)
        # Per si alguna versió retorna el raonament dins el contingut
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return text, "".join(thinking), interrupted

    def print_sources(self, selected, cited):
        """Escriu les fonts citades a la resposta (opció sources=1 o 2)."""
        import shutil
        import textwrap
        color, reset = self._color(COLOR_SOURCES), self._color(RESET)
        if not cited:
            print(color + "\nFonts: la resposta no cita cap fragment." + reset, flush=True)
            return

        lines = ["\nFonts:"]
        if self.sources == 1:
            # Una línia per obra; si se'n citen diversos fragments, s'agrupen: [1][3] Títol
            by_title = {}
            for n in cited:
                p = selected[n - 1][0].payload or {}
                by_title.setdefault(p.get("title", "?"), []).append(n)
            for title, numbers in by_title.items():
                lines.append("  " + "".join(f"[{n}]" for n in numbers) + f" {title}")
        else:
            width = min(100, shutil.get_terminal_size().columns)
            for n in cited:
                point, text = selected[n - 1]
                p = point.payload or {}
                line = f"  [{n}] {p.get('title', '?')}"
                if p.get("section"):
                    line += f" — {p['section']}"
                lines.append(line)
                if p.get("url"):
                    lines.append(f"      {p['url']}")
                excerpt = " ".join(text.split())
                if len(excerpt) > EXCERPT_CHARS:
                    excerpt = excerpt[:EXCERPT_CHARS].rsplit(" ", 1)[0] + " …"
                lines.append(textwrap.fill(f"«{excerpt}»", width=width,
                                           initial_indent="      ", subsequent_indent="       "))
        print(color + "\n".join(lines) + reset, flush=True)

    def answer(self, question, show_prompt=False, on_text=None, stop_event=None):
        """Fa tot el RAG per a una pregunta. Escriu la resposta en streaming i
        retorna un diccionari amb la resposta, les fonts, el prompt i els temps.
        on_text:    funció opcional que rep la resposta a trossos, sense [n].
        stop_event: threading.Event opcional per tallar la generació a mitges."""
        # 1. Retrieval
        t0 = time.time()
        results = self.retrieve(question)
        selected = select_chunks(results)
        t_retrieval = time.time() - t0

        self.info(f"\nPregunta: {question}")
        self.info(f"Model: {self.model}  |  Mode: {self.mode}  |  "
                  f"Chunks recuperats: {len(results)}, al prompt: {len(selected)}")

        # 2. Prompt
        messages = build_prompt(question, selected, self.mode)
        if show_prompt:
            print("\n" + "=" * 80 + "\nSYSTEM\n" + "=" * 80)
            print(messages[0]["content"])
            print("\n" + "=" * 80 + "\nUSER\n" + "=" * 80)
            print(messages[1]["content"])

        # 3. Generació
        self.info("\n" + "=" * 80 + "\nRESPOSTA\n" + "=" * 80)
        t1 = time.time()
        if stop_event is not None and stop_event.is_set():   # tallat durant la cerca
            text, thinking, interrupted = "", "", True
        else:
            text, thinking, interrupted = self.generate(messages, on_text=on_text,
                                                        stop_event=stop_event)
        t_generation = time.time() - t1

        # Fonts
        self.info("=" * 80 + "\nFONTS\n" + "=" * 80)
        sources = []
        for i, (point, _) in enumerate(selected, start=1):
            p = point.payload or {}
            sources.append({
                "n": i, "score": point.score, "title": p.get("title"), "doc_id": p.get("doc_id"),
                "section": p.get("section"), "chunk_index": p.get("chunk_index"), "url": p.get("url"),
            })
            line = f"[{i}] {p.get('title', '?')}"
            if p.get("section"):
                line += f" — {p['section']}"
            line += f"  (score {point.score:.3f})"
            if p.get("url"):
                line += f"\n    {p['url']}"
            self.info(line)
        self.info(f"\nTemps: retrieval {t_retrieval:.1f}s  |  generació {t_generation:.1f}s")

        # Fonts citades (--sources 1 o 2). Amb --verbose ja s'han mostrat totes a dalt.
        cited = [n for n in cited_numbers(text) if 1 <= n <= len(selected)]
        if self.sources and not self.verbose:
            self.print_sources(selected, cited)

        return {
            "question": question,
            "model": self.model,
            "mode": self.mode,
            "messages": messages,
            "sources": sources,
            "cited": cited,
            "answer": text,
            "thinking": thinking or None,
            "interrupted": interrupted,
            "times": {"retrieval": round(t_retrieval, 2), "generation": round(t_generation, 2)},
        }


def error_message(e):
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
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="la pregunta")
    parser.add_argument("--top", type=int, default=TOP_K, help="nombre de chunks a recuperar")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model d'Ollama")
    parser.add_argument("--mode", choices=SYSTEM_PROMPTS.keys(), default=DEFAULT_MODE,
                        help="strict: només context | mixed: context + coneixement general marcat | "
                             "first_person: respon com si fos Pla")
    parser.add_argument("--think", action="store_true",
                        help="activa el raonament als models Qwen3 (més lent)")
    parser.add_argument("--show-thinking", action="store_true",
                        help="mostra el raonament del model (amb --think)")
    parser.add_argument("--sources", type=int, choices=SOURCES_LEVELS, default=0,
                        help="0: sense fonts | 1: referències [n] al text i títol de les fonts | "
                             "2: referències [n] al text i fonts amb detall (secció, URL, fragment)")
    parser.add_argument("--show-prompt", action="store_true", help="mostra el prompt complet")
    parser.add_argument("--json-out", help="desa pregunta, prompt, fonts i resposta en JSON")
    parser.add_argument("--no-color", action="store_true", help="sense colors")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="mostra pregunta, model, mode, chunks, fonts i temps. "
                             "Sense aquesta opció només es mostra la resposta.")
    args = parser.parse_args()

    if not args.verbose:
        silence_libraries()

    use_colors = sys.stdout.isatty() and not args.no_color and not os.environ.get("NO_COLOR")
    rag = PlaRag(model=args.model, mode=args.mode, top_k=args.top, verbose=args.verbose,
                 think=args.think, show_thinking=args.show_thinking, colors=use_colors,
                 sources=args.sources)
    try:
        result = rag.answer(args.question, show_prompt=args.show_prompt)
    except Exception as e:
        msg = error_message(e)
        if msg is None:
            raise
        sys.exit("\n" + msg)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        rag.info(f"Desat a {args.json_out}")


if __name__ == "__main__":
    main()
