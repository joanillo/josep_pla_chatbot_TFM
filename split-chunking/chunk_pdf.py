#!/usr/bin/env python3
"""
chunk_pdf.py — Chunking de PDF amb PyMuPDF per al RAG de Josep Pla.

Processa UN document cada vegada i genera un JSONL amb els seus chunks.

Ús:
    python chunk_pdf.py corpus/quadern_gris.pdf
        -> chunks/quadern_gris.pdf.chunks.jsonl
    python chunk_pdf.py corpus/quadern_gris.pdf --pages 9-640 --title "El quadern gris" --preview 3
    python chunk_pdf.py corpus/quadern_gris.pdf --chunk-size 1000 --overlap 150
    python chunk_pdf.py escanejat.pdf --ocr          # requereix Tesseract + idioma 'cat'

El CRITERI de chunking és exactament el de chunk_text.py (chunking_core.build_chunks).
Aquest script només s'encarrega de convertir el PDF en paràgrafs nets:
  1. Extreu línies amb coordenades i mida de lletra (page.get_text("dict")).
  2. Elimina capçaleres i peus repetits (títol corrent, números de pàgina).
  3. Elimina notes a peu de pàgina (lletra petita a la part baixa) — opcional.
  4. Reconstrueix paràgrafs: espai vertical, sagnat de primera línia, línia curta
     acabada en punt.
  5. Detecta títols per mida de lletra (+ heurística de text) i usa l'índex del PDF
     (TOC) si n'hi ha.
  6. Uneix paràgrafs partits entre pàgines i desfà els guionets de final de línia.
Cada chunk conserva page_start / page_end per poder citar la pàgina al RAG.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf  # PyMuPDF >= 1.24 (abans: import fitz)

from chunking_core import (
    Block,
    _is_abbreviation,
    add_common_args,
    base_doc_meta,
    build_chunks,
    config_from_args,
    default_out_path,
    looks_like_heading,
    normalize_text,
    print_report,
    unwrap_lines,
    write_jsonl,
)

_TERMINAL = tuple(".!?…»\":)”")
_RE_PAGE_NUMBER = re.compile(r"^[\s\-–—.]*([0-9]{1,4}|[ivxlcdm]{1,7})[\s\-–—.]*$", re.IGNORECASE)


@dataclass
class Line:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    page: int           # 1-indexat
    page_h: float


# --------------------------------------------------------------------------------------
# 1. Extracció de línies
# --------------------------------------------------------------------------------------


def extract_lines(doc: pymupdf.Document, page_range: tuple[int, int] | None,
                  ocr: bool) -> list[list[Line]]:
    pages: list[list[Line]] = []
    first, last = page_range or (1, doc.page_count)
    n_empty = 0
    for pno in range(first - 1, min(last, doc.page_count)):
        page = doc[pno]
        textpage = None
        if ocr:
            try:
                textpage = page.get_textpage_ocr(language="cat", dpi=300, full=False)
            except Exception as e:  # Tesseract no instal·lat, etc.
                print(f"  [avís] OCR no disponible a la pàg. {pno + 1}: {e}", file=sys.stderr)
        d = page.get_text("dict", sort=True, textpage=textpage,
                          flags=pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_IMAGES)
        lines: list[Line] = []
        for b in d["blocks"]:
            if b.get("type", 0) != 0:
                continue
            for ln in b["lines"]:
                spans = [s for s in ln["spans"] if s["text"].strip()]
                if not spans:
                    continue
                # Ignora text vertical/girat (marques laterals)
                dx, dy = ln.get("dir", (1, 0))
                if abs(dy) > 0.1:
                    continue
                text = "".join(s["text"] for s in ln["spans"]).strip()
                nchar = sum(len(s["text"]) for s in spans)
                size = sum(s["size"] * len(s["text"]) for s in spans) / max(1, nchar)
                x0, y0, x1, y1 = ln["bbox"]
                lines.append(Line(text, x0, y0, x1, y1, round(size, 1), pno + 1, page.rect.height))
        if sum(len(l.text) for l in lines) < 20:
            n_empty += 1
        pages.append(lines)
    if pages and n_empty / len(pages) > 0.5 and not ocr:
        print("  [avís] Més de la meitat de pàgines no tenen text: probablement és un PDF "
              "escanejat. Torna-ho a provar amb --ocr.", file=sys.stderr)
    return pages


# --------------------------------------------------------------------------------------
# 2-3. Capçaleres, peus, números de pàgina i notes
# --------------------------------------------------------------------------------------


def _key(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def remove_furniture(pages: list[list[Line]], body_size: float, keep_footnotes: bool,
                     margin: float = 0.09) -> list[list[Line]]:
    n = len(pages)
    counts: Counter = Counter()
    for lines in pages:
        keys = {_key(l.text) for l in lines
                if l.y1 < l.page_h * margin or l.y0 > l.page_h * (1 - margin)}
        counts.update(keys)
    min_rep = max(3, int(0.25 * n))
    repeated = {k for k, c in counts.items() if c >= min_rep}

    cleaned = []
    for lines in pages:
        out = []
        for l in lines:
            in_margin = l.y1 < l.page_h * margin or l.y0 > l.page_h * (1 - margin)
            if in_margin and (_key(l.text) in repeated or _RE_PAGE_NUMBER.match(l.text)):
                continue
            if (not keep_footnotes and l.size < body_size * 0.85
                    and l.y0 > l.page_h * 0.6):
                continue
            out.append(l)
        cleaned.append(out)
    return cleaned


# --------------------------------------------------------------------------------------
# 4-5. Reconstrucció de paràgrafs i títols
# --------------------------------------------------------------------------------------


def body_font_size(pages: list[list[Line]]) -> float:
    c: Counter = Counter()
    for lines in pages:
        for l in lines:
            c[l.size] += len(l.text)
    return c.most_common(1)[0][0] if c else 10.0


def page_to_paragraphs(lines: list[Line], body_size: float) -> list[tuple[str, str, list[Line]]]:
    """Retorna [(kind, text_cru, línies)] per a una pàgina."""
    if not lines:
        return []
    body = [l for l in lines if abs(l.size - body_size) < 0.6] or lines
    left = statistics.median(round(l.x0) for l in body)
    right = max(l.x1 for l in body)
    heights = [l.y1 - l.y0 for l in body]
    lh = statistics.median(heights) if heights else body_size
    indent_min = 0.8 * body_size

    paras: list[tuple[str, list[Line]]] = []
    cur: list[Line] = []
    cur_kind = "para"

    def push():
        nonlocal cur
        if cur:
            paras.append((cur_kind, cur))
        cur = []

    prev: Line | None = None
    for l in lines:
        is_heading = l.size >= body_size * 1.18 and len(l.text) <= 90
        kind = "heading" if is_heading else "para"
        new = False
        if prev is None:
            new = True
        elif kind != cur_kind:
            new = True
        elif kind == "heading":
            new = (l.y0 - prev.y1) > lh * 1.2
        else:
            gap = l.y0 - prev.y1
            indented = (l.x0 - left) > indent_min
            # "curta" = ocupa menys del 70% de l'amplada de caixa (en text sense justificar
            # les línies normals ja queden irregulars, cal un llindar generós)
            prev_short = (prev.x1 - left) < 0.70 * (right - left)
            pt = prev.text.rstrip()
            prev_end = pt.endswith(_TERMINAL) and not (
                pt.endswith(".") and _is_abbreviation(pt[:-1]))
            starts_lower = l.text.lstrip()[:1].islower()
            if gap > lh * 0.8:
                new = True
            elif starts_lower:            # una minúscula mai obre paràgraf
                new = False
            elif indented and prev_end:
                new = True
            elif prev_short and prev_end:
                new = True
            elif l.text.lstrip().startswith(("—", "–")):   # diàleg
                new = True
        if new:
            push()
            cur_kind = kind
        cur.append(l)
        prev = l
    push()
    return [(k, "\n".join(x.text for x in ls), ls) for k, ls in paras]


def pdf_to_blocks(pages: list[list[Line]], body_size: float) -> list[Block]:
    blocks: list[Block] = []
    for lines in pages:
        for i, (kind, raw, ls) in enumerate(page_to_paragraphs(lines, body_size)):
            text = unwrap_lines(normalize_text(raw))
            if not text:
                continue
            p0, p1 = ls[0].page, ls[-1].page
            if kind == "para" and looks_like_heading(text):
                kind = "heading"
            # 6. Paràgraf que continua de la pàgina anterior
            if (i == 0 and kind == "para" and blocks and blocks[-1].kind == "para"
                    and blocks[-1].page_end == p0 - 1):
                prev = blocks[-1]
                ends_open = not prev.text.rstrip().endswith(_TERMINAL)
                if ends_open or prev.text.rstrip().endswith("-") or text[:1].islower():
                    joined = normalize_text(prev.text + "\n" + text)
                    prev.text = unwrap_lines(joined)
                    prev.page_end = p1
                    continue
            if kind == "heading" and blocks and blocks[-1].kind == "heading" \
                    and blocks[-1].page_end == p0 and len(blocks[-1].text) + len(text) < 120:
                # títol en dues línies separades per espai gran
                blocks[-1].text += " " + text
                continue
            level = 1
            blocks.append(Block(text, kind=kind, level=level, page_start=p0, page_end=p1))
    return blocks


def toc_section_map(doc: pymupdf.Document):
    """Funció pàgina -> ruta de seccions segons l'índex (marcadors) del PDF."""
    toc = doc.get_toc(simple=True)  # [[nivell, títol, pàgina], ...]
    if not toc:
        return None
    entries = sorted(((p, lvl, t.strip()) for lvl, t, p in toc if p > 0), key=lambda x: x[0])

    def lookup(page: int) -> list[str]:
        stack: list[tuple[int, str]] = []
        for p, lvl, t in entries:
            if p > page:
                break
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, t))
        return [t for _, t in stack]

    return lookup


# --------------------------------------------------------------------------------------
# Document -> chunks
# --------------------------------------------------------------------------------------


def parse_range(s: str | None):
    if not s:
        return None
    a, _, b = s.partition("-")
    return int(a), int(b) if b else 10**9


def page_labels(doc: pymupdf.Document) -> dict[int, str] | None:
    """Número de pàgina IMPRÈS (etiquetes del PDF: 'xii', '15'...), si el PDF en té.
    page_start/page_end són la pàgina física del fitxer (1 = primera)."""
    try:
        if not doc.get_page_labels():
            return None
        return {i + 1: doc[i].get_label() for i in range(doc.page_count)}
    except Exception:
        return None


def process_pdf(path: Path, cfg, args) -> list[dict]:
    doc = pymupdf.open(path)
    pages = extract_lines(doc, parse_range(args.pages), args.ocr)
    body = body_font_size(pages)
    pages = remove_furniture(pages, body, args.keep_footnotes)
    blocks = pdf_to_blocks(pages, body)

    # Si el PDF té índex (TOC), és més fiable que els títols heurístics
    sec_map = toc_section_map(doc)
    if sec_map and not args.heuristic_headings:
        # els títols ja són a l'índex: es treuen del cos perquè no creïn chunks propis
        blocks = [b for b in blocks if b.kind != "heading"]

    doc_meta = base_doc_meta(path, args, "pdf")
    doc_meta["n_pages"] = doc.page_count
    # El títol de les metadades internes del PDF sovint és brossa ("Microsoft Word -
    # doc1.docx"), així que no s'usa com a títol: només es desa com a pista.
    pdf_title = ((doc.metadata or {}).get("title") or "").strip()
    if pdf_title:
        doc_meta["pdf_meta_title"] = pdf_title
    labels = page_labels(doc)
    doc.close()

    chunks = build_chunks(blocks, doc_meta, cfg, page_section_map=sec_map)
    if labels:
        for c in chunks:
            m = c["metadata"]
            m["page_label_start"] = labels.get(m["page_start"])
            m["page_label_end"] = labels.get(m["page_end"])
    return chunks


def main(argv=None) -> int:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--pages", default=None, help="Rang de pàgines, p. ex. 7-350 (salta portades/índex)")
    ap.add_argument("--ocr", action="store_true", help="OCR amb Tesseract (idioma 'cat')")
    ap.add_argument("--keep-footnotes", action="store_true", help="No eliminis les notes a peu de pàgina")
    ap.add_argument("--heuristic-headings", action="store_true",
                    help="Usa títols detectats al text encara que hi hagi índex (TOC)")
    args = ap.parse_args(argv)
    path = Path(args.input)
    if not path.is_file() or path.suffix.lower() != ".pdf":
        print(f"Cal un fitxer .pdf: {path}", file=sys.stderr)
        return 1
    cfg = config_from_args(args)
    chunks = process_pdf(path.resolve(), cfg, args)
    out = Path(args.out) if args.out else default_out_path(path, args.out_dir)
    write_jsonl(chunks, out)
    print_report(chunks, out, args.preview)
    return 0


if __name__ == "__main__":
    sys.exit(main())
