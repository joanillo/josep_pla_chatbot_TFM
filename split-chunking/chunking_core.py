"""
chunking_core.py — Criteri de chunking comú per al RAG sobre l'obra de Josep Pla.

Aquest mòdul és compartit per `chunk_text.py` (.txt/.md) i `chunk_pdf.py` (PDF),
de manera que tots dos formats es troceen EXACTAMENT amb el mateix criteri.

Flux general
------------
  lector específic (txt/md/pdf)  ->  llista de Block (paràgrafs i títols)
  build_chunks(blocks, ...)      ->  llista de chunks (dict) llestos per a JSONL

Criteri de chunking (jeràrquic, "recursiu"):
  1. Mai es barregen seccions (capítols / títols) en un mateix chunk.
  2. Unitat preferida: el paràgraf sencer.
  3. Si un paràgraf no hi cap, es parteix per frases (segmentador adaptat al català:
     abreviatures, inicials, diàlegs amb guió llarg, cometes «»).
  4. Si una frase sola supera la mida màxima, es parteix per ; : , i, en últim
     terme, per paraules. Mai es talla una paraula.
  5. Solapament: el chunk següent comença repetint les últimes FRASES senceres del
     chunk anterior (fins a `overlap` de mida), mai fragments de frase.
  6. Un chunk final massa petit s'annexa a l'anterior si no supera el màxim tolerat.

La mida dels chunks es mesura en caràcters.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Callable, Optional

# --------------------------------------------------------------------------------------
# Configuració
# --------------------------------------------------------------------------------------


@dataclass
class ChunkConfig:
    chunk_size: int = 1200        # mida màxima del chunk (caràcters)
    overlap: int = 200            # solapament màxim (caràcters)
    min_size: int = 300           # per sota d'això, el darrer chunk s'intenta fusionar
    max_overflow: float = 1.25    # tolerància per a fusions (chunk_size * max_overflow)
    paragraph_break_ratio: float = 0.55  # si el chunk ja està ple a ≥55%, tanca'l abans
    # d'un paràgraf que no hi cap sencer (prioritza tallar entre paràgrafs)
    respect_sections: bool = True

    # Funció que mesura la mida d'un text (caràcters)
    length_fn: Callable[[str], int] = field(default=len, repr=False)

    def setup(self) -> "ChunkConfig":
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap ha de ser més petit que chunk_size")
        if self.min_size >= self.chunk_size:
            raise ValueError("min_size ha de ser més petit que chunk_size")
        return self


# --------------------------------------------------------------------------------------
# Blocs: representació comuna que produeixen tots els lectors
# --------------------------------------------------------------------------------------


@dataclass
class Block:
    text: str
    kind: str = "para"            # "para" | "heading"
    level: int = 0                # nivell del títol (1 = capítol...)
    page_start: Optional[int] = None  # només PDF (1-indexat)
    page_end: Optional[int] = None


# --------------------------------------------------------------------------------------
# Normalització de text (comuna)
# --------------------------------------------------------------------------------------

# Pronoms febles que poden anar darrere un guionet (anar-hi, dir-ho, dóna-li...)
_PRONOMS_FEBLES = {
    "hi", "ho", "li", "la", "les", "lo", "los", "me", "te", "se", "ne", "nos", "vos",
    "us", "m'", "t'", "s'", "n'", "l'", "els", "en", "em", "et", "es",
}

_RE_HYPHEN_EOL = re.compile(r"(\w+)-[ \t]*\n[ \t]*(\w+'?)")
_RE_MIDDOT_EOL = re.compile(r"(\w)·[ \t]*\n[ \t]*(\w)")


def _fix_geminada(text: str) -> str:
    # ŀ (U+0140) / Ŀ (U+013F) -> l· / L·
    text = text.replace("ŀ", "l·").replace("Ŀ", "L·")
    # l.l, l•l, l∙l, l⋅l -> l·l (només entre lletres, p. ex. "col.lecció")
    text = re.sub(r"(?<=\w)([lL])[.•∙⋅・‧]([lL])(?=\w)", r"\1·\2", text)
    return text


def _dehyphenate(text: str) -> str:
    """Uneix paraules partides a final de línia respectant els guionets reals
    del català (pronoms enclítics: 'dir-\\nho' -> 'dir-ho', 'ca-\\nsa' -> 'casa')."""

    def repl(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if right.lower() in _PRONOMS_FEBLES:
            return f"{left}-{right}"
        return f"{left}{right}"

    text = _RE_HYPHEN_EOL.sub(repl, text)
    text = _RE_MIDDOT_EOL.sub(r"\1·\2", text)  # col·\nlecció -> col·lecció
    text = re.sub(r"(\w)-[ \t]*\n[ \t]*·(\w)", r"\1·\2", text)  # col-\n·lecció
    return text


def normalize_text(text: str, normalize_quotes: bool = True) -> str:
    """Normalització comuna per a tots els formats (abans de segmentar)."""
    text = text.replace("﻿", "")                      # BOM
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = text.replace("­", "")                      # guionet tou (soft hyphen)
    text = text.replace(" ", " ").replace(" ", " ")  # espais durs
    text = re.sub(r"[​‌‍⁠]", "", text)    # amplada zero
    text = _fix_geminada(text)
    if normalize_quotes:
        # Apòstrof tipogràfic -> recte (coherència per a l'embedding i la cerca BM25)
        text = text.replace("’", "'").replace("ʼ", "'")
    text = _dehyphenate(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Línies que comencen un nou "paràgraf lògic" encara que no hi hagi línia en blanc
_RE_LINE_STARTS_NEW = re.compile(r"^(—|–|-\s|\*\s|\d+[.)]\s|«)")


def unwrap_lines(paragraph: str) -> str:
    """Desfà els salts de línia 'durs' dins d'un paràgraf (text ajustat a ~70 col.),
    però conserva els salts que inicien un diàleg (—) o una llista."""
    lines = [ln.strip() for ln in paragraph.split("\n") if ln.strip()]
    if not lines:
        return ""
    out = [lines[0]]
    for ln in lines[1:]:
        if _RE_LINE_STARTS_NEW.match(ln):
            out.append("\n" + ln)
        else:
            out.append(" " + ln)
    return "".join(out)


# --------------------------------------------------------------------------------------
# Detecció heurística de títols en text pla (txt i pdf)
# --------------------------------------------------------------------------------------

_ROMAN = r"(?=[MDCLXVI])M{0,3}(C[MD]|D?C{0,3})(X[CL]|L?X{0,3})(I[XV]|V?I{0,3})"
_RE_HEADING_KW = re.compile(
    rf"^(cap[ií]tol|part|llibre|primera part|segona part|tercera part|ep[ií]leg|"
    rf"pr[oò]leg|introducci[oó]|ap[eè]ndix|nota|quadern)\b.*$|^{_ROMAN}\.?$|^\d{{1,3}}\.?$",
    re.IGNORECASE,
)


def looks_like_heading(par: str) -> bool:
    p = par.strip()
    if not p or "\n" in p or len(p) > 80:
        return False
    if p[-1] in ".,;:" and not re.fullmatch(_ROMAN + r"\.", p):
        return False
    if _RE_HEADING_KW.match(p):
        return True
    letters = [c for c in p if c.isalpha()]
    # Línia curta tota en majúscules (p. ex. "EL QUADERN GRIS")
    return len(letters) >= 3 and all(c.isupper() for c in letters) and len(p.split()) <= 10


def paragraphs_to_blocks(text: str, detect_headings: bool = True) -> list[Block]:
    """Text ja normalitzat -> blocs. Paràgrafs separats per línia en blanc.

    Si el fitxer no té línies en blanc però les línies són llargues
    (format 'una línia = un paràgraf'), cada línia es tracta com a paràgraf."""
    lines = text.split("\n")
    n_blank = sum(1 for ln in lines if not ln.strip())
    avg_len = sum(len(ln) for ln in lines) / max(1, len(lines))
    if n_blank < 0.02 * len(lines) and avg_len > 120:
        raw_pars = lines
    else:
        raw_pars = re.split(r"\n\s*\n", text)

    blocks: list[Block] = []
    for raw in raw_pars:
        par = unwrap_lines(raw)
        if not par:
            continue
        if detect_headings and looks_like_heading(par):
            blocks.append(Block(par, kind="heading", level=1))
        else:
            blocks.append(Block(par))
    return blocks


# --------------------------------------------------------------------------------------
# Segmentació en frases (català)
# --------------------------------------------------------------------------------------

_ABBREVIATIONS = {
    # tractaments i títols
    # (no hi posem paraules que poden tancar frase: "cap", "set", "en", "na"...)
    "sr", "sra", "srta", "sres", "srs", "dr", "dra", "drs", "mn", "mns", "fra",
    "st", "sta", "sto", "excm", "excma", "il·lm", "il·lma", "rvd", "rvda", "dna",
    # bibliogràfiques
    "p", "pp", "pàg", "pàgs", "vol", "vols", "caps", "núm", "ed", "eds", "cf",
    "cfr", "op", "cit", "ibid", "ib", "vg", "vid", "trad", "fig", "obs",
    # generals
    "etc", "aprox", "ca", "segl", "km", "kg", "pta", "ptes", "tel", "av", "pl",
    "pg", "ctra", "dept", "esp", "gral", "sig", "ss", "vs", "a.c", "d.c", "aC", "dC",
    # mesos
    "gen", "febr", "abr", "jul", "oct", "nov",
}

# Final de frase: . ! ? … (repetits) + cometes/parèntesis de tancament opcionals,
# seguit d'espai i d'un inici de frase plausible.
_RE_SENT_END = re.compile(
    r"([.!?…]+[»”\"')\]]*)(\s+)(?=[«“\"'(¿¡—–\-]?\s?[A-ZÀÈÉÍÏÒÓÚÜÇ0-9])"
)


def _is_abbreviation(text_before: str) -> bool:
    m = re.search(r"([\w·]+(?:\.[\w·]+)*)\.?$", text_before)
    if not m:
        return False
    word = m.group(1)
    if len(word) == 1 and word.isupper():  # inicial: "J. Pla"
        return True
    return word.lower() in _ABBREVIATIONS or word in _ABBREVIATIONS


def split_sentences_spans(par: str) -> list[tuple[int, int]]:
    """Retorna les frases com a spans (inici, final) dins del paràgraf.
    També talla als salts de línia interns (línies de diàleg)."""
    spans: list[tuple[int, int]] = []
    # 1) primer per línies internes (diàlegs "—" preservats per unwrap_lines)
    line_spans = []
    pos = 0
    for ln in par.split("\n"):
        line_spans.append((pos, pos + len(ln)))
        pos += len(ln) + 1
    # 2) dins de cada línia, per puntuació final
    for ls, le in line_spans:
        line = par[ls:le]
        start = 0
        for m in _RE_SENT_END.finditer(line):
            end_punct = m.end(1)
            if line[m.start(1)] == "." and len(m.group(1)) == 1 and _is_abbreviation(
                line[start:m.start(1)]
            ):
                continue
            if end_punct - start > 0:
                spans.append((ls + start, ls + end_punct))
            start = m.end(2)
        if start < len(line):
            spans.append((ls + start, le))
    return [(s, e) for s, e in spans if par[s:e].strip()]


def _split_long_span(text: str, start: int, end: int, max_len: int,
                     length_fn: Callable[[str], int]) -> list[tuple[int, int]]:
    """Parteix un span massa llarg: primer per ; : , i després per paraules.
    Mai talla dins d'una paraula."""
    if length_fn(text[start:end]) <= max_len:
        return [(start, end)]
    for pattern in (r"[;:]\s+", r",\s+", r"\s+"):
        cuts = [m.end() for m in re.finditer(pattern, text[start:end])]
        if not cuts:
            continue
        pieces, cur = [], start
        last_ok = None
        for c in cuts:
            cand_end = start + c
            if length_fn(text[cur:cand_end].rstrip()) <= max_len:
                last_ok = cand_end
            else:
                if last_ok is not None and last_ok > cur:
                    pieces.append((cur, last_ok))
                    cur = last_ok
                    last_ok = cand_end if length_fn(text[cur:cand_end]) <= max_len else None
        pieces.append((cur, end))
        # recursió per si algun tros segueix sent massa llarg amb aquest separador
        result = []
        for s, e in pieces:
            s2 = s
            while s2 < e and text[s2].isspace():
                s2 += 1
            e2 = e
            while e2 > s2 and text[e2 - 1].isspace():
                e2 -= 1
            if s2 < e2:
                if length_fn(text[s2:e2]) > max_len and pattern != r"\s+":
                    result.extend(_split_long_span(text, s2, e2, max_len, length_fn))
                else:
                    result.append((s2, e2))
        if len(result) > 1:
            return result
    return [(start, end)]  # una sola "paraula" gegant: es deixa sencera


# --------------------------------------------------------------------------------------
# Construcció dels chunks
# --------------------------------------------------------------------------------------


@dataclass
class _Unit:
    start: int          # offset dins del text complet del document
    end: int
    length: int
    block_idx: int
    par_first: bool     # és la primera unitat del seu paràgraf
    par_len: int        # longitud del paràgraf sencer (per decidir si hi cap)


def _section_path(stack: list[tuple[int, str]]) -> list[str]:
    return [t for _, t in stack]


def build_chunks(blocks: list[Block], doc_meta: dict, cfg: ChunkConfig,
                 page_section_map: Optional[Callable[[int], list[str]]] = None) -> list[dict]:
    """Aplica el criteri comú a una llista de blocs i retorna els chunks."""
    L = cfg.length_fn
    sep = "\n\n"

    # 1) Text complet + offsets dels blocs de paràgraf; agrupació per seccions
    full_parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    pos = 0
    sections: list[tuple[list[str], list[int]]] = []   # (ruta_secció, [idx de blocs])
    stack: list[tuple[int, str]] = []
    current: list[int] = []
    current_path: list[str] = []
    for i, b in enumerate(blocks):
        if b.kind == "heading":
            if current:
                sections.append((current_path, current))
                current = []
            if cfg.respect_sections:
                while stack and stack[-1][0] >= max(1, b.level):
                    stack.pop()
                stack.append((max(1, b.level), b.text.strip("# ").strip()))
            current_path = _section_path(stack)
            offsets.append((-1, -1))
            continue
        if full_parts:
            full_parts.append(sep)
            pos += len(sep)
        offsets.append((pos, pos + len(b.text)))
        full_parts.append(b.text)
        pos += len(b.text)
        current.append(i)
    if current:
        sections.append((current_path, current))
    if not cfg.respect_sections:
        sections = [([], [i for s in sections for i in s[1]])]
    full = "".join(full_parts)

    # 2) Unitats (frases) amb spans absoluts
    def units_for_block(bi: int) -> list[_Unit]:
        b = blocks[bi]
        bstart, _ = offsets[bi]
        par_len = L(b.text)
        spans = split_sentences_spans(b.text)
        units: list[_Unit] = []
        for s, e in spans:
            for s2, e2 in _split_long_span(b.text, s, e, cfg.chunk_size, L):
                units.append(_Unit(bstart + s2, bstart + e2, L(b.text[s2:e2]), bi, False, par_len))
        if units:
            units[0].par_first = True
        return units

    chunks_spans: list[tuple[list[_Unit], list[str]]] = []

    for path, bidx in sections:
        units = [u for bi in bidx for u in units_for_block(bi)]
        if not units:
            continue
        cur: list[_Unit] = []
        cur_len = 0
        n_new = 0  # unitats noves (no de solapament) al chunk actual
        section_chunks: list[list[_Unit]] = []

        def sep_cost(u: _Unit) -> int:
            return 2 if u.par_first else 1     # "\n\n" entre paràgrafs, " " entre frases

        def joined_len(us: list[_Unit]) -> int:
            return sum(u.length for u in us) + sum(sep_cost(u) for u in us[1:])

        def close():
            nonlocal cur, cur_len, n_new
            section_chunks.append(cur)
            # solapament: frases senceres del final, sense superar `overlap`
            tail: list[_Unit] = []
            tl = 0
            for u in reversed(cur):
                extra = u.length + (sep_cost(tail[0]) if tail else 0)
                if tl + extra > cfg.overlap:
                    break
                tail.insert(0, u)
                tl += extra
            if len(tail) == len(cur):  # no repetir el chunk sencer
                tail = tail[1:]
            cur = tail
            cur_len = joined_len(cur)
            n_new = 0

        for i, u in enumerate(units):
            add = u.length + (sep_cost(u) if cur else 0)
            # Preferència per tallar entre paràgrafs:
            if (u.par_first and n_new > 0 and cur_len + 1 + u.par_len > cfg.chunk_size
                    and cur_len >= cfg.paragraph_break_ratio * cfg.chunk_size):
                close()
                add = u.length + (sep_cost(u) if cur else 0)
            elif n_new > 0 and cur_len + add > cfg.chunk_size:
                close()
                add = u.length + (sep_cost(u) if cur else 0)
            # si fins i tot amb el solapament no hi cap, descarta el solapament
            if cur and cur_len + add > cfg.chunk_size and n_new == 0:
                cur, cur_len = [], 0
                add = u.length
            cur.append(u)
            cur_len += add
            n_new += 1
        if cur and n_new > 0:
            section_chunks.append(cur)

        # 3) Fusió del darrer chunk si és massa petit
        if len(section_chunks) >= 2:
            last, prev = section_chunks[-1], section_chunks[-2]
            new_units = [u for u in last if u not in prev]
            merged = prev + new_units
            if (joined_len(last) < cfg.min_size
                    and joined_len(merged) <= cfg.chunk_size * cfg.max_overflow):
                section_chunks[-2] = merged
                section_chunks.pop()

        for sc in section_chunks:
            chunks_spans.append((sc, path))

    # 4) Materialització amb metadades
    doc_id = doc_meta["doc_id"]
    out: list[dict] = []
    n_total = len(chunks_spans)
    for idx, (us, path) in enumerate(chunks_spans):
        start, end = us[0].start, us[-1].end
        text = full[start:end].strip()
        meta = dict(doc_meta)
        meta.update({
            "chunk_index": idx,
            "n_chunks": n_total,
            "char_start": start,
            "char_end": end,
            "section": " > ".join(path) if path else None,
            "n_chars": len(text),
            "n_words": len(text.split()),
        })
        pages = [p for u in us for p in (blocks[u.block_idx].page_start, blocks[u.block_idx].page_end)
                 if p is not None]
        if pages:
            meta["page_start"], meta["page_end"] = min(pages), max(pages)
            if not path and page_section_map is not None:
                sec = page_section_map(meta["page_start"])
                if sec:
                    meta["section"] = " > ".join(sec)
        # `title` es manté sempre (encara que sigui null) perquè el payload de Qdrant
        # tingui la mateixa forma a tots els documents i es pugui omplir més endavant.
        meta = {k: v for k, v in meta.items() if v is not None or k == "title"}

        out.append({
            # UUID determinista: Qdrant accepta UUID com a id de punt, i re-executar
            # l'script sobreescriu els mateixos punts en lloc de duplicar-los.
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"pla-rag:{doc_id}:{idx}")),
            "text": text,
            "metadata": meta,
        })
    return out


def build_embed_text(text: str, title: Optional[str] = None,
                     section: Optional[str] = None) -> str:
    """Text que s'ha de vectoritzar a la fase d'embeddings: títol i secció al davant
    del chunk (millora el recall). Es construeix en el moment de fer els embeddings,
    no en el chunking, perquè el títol el pots definir més tard."""
    bits = [title] if title else []
    if section:
        parts = [p.strip() for p in section.split(">")]
        if title and parts and parts[0].lower() == title.strip().lower():
            parts = parts[1:]          # no repetir el títol de l'obra (H1 del markdown)
        if parts:
            bits.append(" > ".join(parts))
    return (" — ".join(bits) + "\n\n" + text) if bits else text


# --------------------------------------------------------------------------------------
# Utilitats compartides pels scripts
# --------------------------------------------------------------------------------------

'''
def file_sha1(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
'''

def parse_meta(pairs: list[str]) -> dict:
    """--meta any=1966 --meta genere=dietari  ->  {"any": 1966, "genere": "dietari"}"""
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise ValueError(f"--meta ha de ser CLAU=VALOR (rebut: {p!r})")
        k, v = p.split("=", 1)
        v = v.strip()
        out[k.strip()] = int(v) if v.isdigit() else v
    return out


def doc_id_from_path(path) -> str:
    """Identificador estable del document: el nom del fitxer (amb extensió).
    És el que lliga tots els chunks d'un document dins la col·lecció de Qdrant."""
    from pathlib import Path

    return Path(path).name


def default_out_path(input_path, out_dir: str):
    from pathlib import Path

    p = Path(input_path)
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{p.name}.chunks.jsonl"     # quadern_gris.pdf -> quadern_gris.pdf.chunks.jsonl


def add_common_args(ap):
    ap.add_argument("input", help="Document a processar (un sol fitxer)")
    ap.add_argument("-o", "--out", default=None,
                    help="JSONL de sortida (per defecte: <out-dir>/<fitxer>.chunks.jsonl)")
    ap.add_argument("--out-dir", default="chunks", help="Carpeta de sortida (per defecte: chunks/)")
    ap.add_argument("--doc-id", default=None,
                    help="Identificador del document (per defecte: el nom del fitxer)")
    ap.add_argument("--title", default=None,
                    help="Títol de l'obra (opcional; es pot afegir després a Qdrant)")
    ap.add_argument("--meta", action="append", default=[], metavar="CLAU=VALOR",
                    help="Metadada extra, repetible: --meta any=1966 --meta genere=dietari")
    ap.add_argument("--author", default="Josep Pla")
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="Mida màxima en caràcters (per defecte 1200)")
    ap.add_argument("--overlap", type=int, default=None,
                    help="Solapament en caràcters (per defecte 200)")
    ap.add_argument("--min-size", type=int, default=None,
                    help="Mida mínima del darrer chunk en caràcters (per defecte 300)")
    ap.add_argument("--no-sections", action="store_true",
                    help="Permet que un chunk travessi capítols/seccions")
    ap.add_argument("--preview", type=int, default=0, metavar="N",
                    help="Mostra per pantalla els N primers chunks per revisar-los")
    return ap


def config_from_args(args) -> ChunkConfig:
    cfg = ChunkConfig(
        chunk_size=args.chunk_size or 1200,
        overlap=args.overlap if args.overlap is not None else 200,
        min_size=args.min_size or 300,
        respect_sections=not args.no_sections,
    )
    return cfg.setup()


def base_doc_meta(path, args, fmt: str) -> dict:
    """Metadades a nivell de document, comunes als tres formats."""
    meta = {
        "doc_id": args.doc_id or doc_id_from_path(path),
        "filename": doc_id_from_path(path),
        "format": fmt,
        "author": args.author,
        "title": args.title,          # null si no s'indica: es pot omplir després
        # "file_sha1": file_sha1(path),
    }
    for k, v in parse_meta(args.meta).items():
        meta[k] = v
    return meta


def write_jsonl(chunks: list[dict], out_path) -> None:
    import json

    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def print_report(chunks: list[dict], out_path, preview: int = 0) -> None:
    if not chunks:
        print("Cap chunk generat.")
        return
    lens = sorted(c["metadata"]["n_chars"] for c in chunks)
    n = len(lens)
    m0 = chunks[0]["metadata"]
    print(f"Document: {m0['doc_id']} | títol: {m0.get('title') or '(sense definir)'}")
    print(f"Chunks: {n} | mida (caràcters): min {lens[0]} | mediana {lens[n // 2]} | "
          f"p90 {lens[(9 * n) // 10]} | max {lens[-1]}")
    secs = {c["metadata"].get("section") for c in chunks if c["metadata"].get("section")}
    print(f"Seccions detectades: {len(secs)}")
    if "page_start" in m0:
        print(f"Pàgines: {m0['page_start']}-{chunks[-1]['metadata']['page_end']}")
    for c in chunks[:preview]:
        m = c["metadata"]
        loc = f"pàg. {m['page_start']}-{m['page_end']}" if "page_start" in m else f"chars {m['char_start']}-{m['char_end']}"
        print(f"\n--- chunk {m['chunk_index']} | {loc} | {m.get('section') or ''} | {m['n_chars']} caràcters")
        print(c["text"])
    print(f"-> {out_path}")
