#!/usr/bin/env python3
"""
chunk_text.py — Chunking de fitxers .txt i .md per al RAG de Josep Pla.

Processa UN document cada vegada i genera un JSONL amb els seus chunks.

Ús:
    python chunk_text.py corpus/quadern_gris.txt
        -> chunks/quadern_gris.txt.chunks.jsonl
    python chunk_text.py corpus/notes.md --title "Notes disperses" --meta any=1969 --preview 3
    python chunk_text.py corpus/quadern_gris.txt --chunk-size 1000 --overlap 150

El criteri de chunking és el de `chunking_core.py` (compartit amb chunk_pdf.py).
Aquí només hi ha la lectura i l'estructuració específica de cada format:
  - .txt: detecció d'encoding, desajust de línies dures, títols heurístics (CAPÍTOL, I, II...).
  - .md : front matter YAML, títols (# i setext), neteja de sintaxi markdown,
          separadors d'escena (***, ---) com a salt de paràgraf.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from chunking_core import (
    Block,
    add_common_args,
    base_doc_meta,
    build_chunks,
    config_from_args,
    default_out_path,
    normalize_text,
    paragraphs_to_blocks,
    print_report,
    unwrap_lines,
    write_jsonl,
)

TEXT_EXTS = {".txt", ".md", ".markdown"}


# --------------------------------------------------------------------------------------
# Lectura robusta (els txt antics sovint són latin-1 / cp1252)
# --------------------------------------------------------------------------------------


def read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            # 'Ã' + caràcter és el senyal típic d'UTF-8 llegit com a latin-1 (mojibake)
            if enc != "utf-8-sig" and re.search(r"Ã[\x80-\xbf©¨§³ ]", text):
                continue
            return text
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------

_RE_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n(---|\.\.\.)\s*\n", re.DOTALL)
_RE_ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_RE_SETEXT = re.compile(r"^(=+|-+)\s*$")
_RE_HR = re.compile(r"^\s*([*\-_]\s*){3,}$")
_RE_FENCE = re.compile(r"^\s*(```|~~~)")


def parse_front_matter(text: str) -> tuple[dict, str]:
    m = _RE_FRONT_MATTER.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line and not line.startswith((" ", "\t", "-")):
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip("\"'") or None
    return meta, text[m.end():]


def strip_inline_md(s: str) -> str:
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)                 # imatges
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)             # enllaços -> text
    s = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", s)            # enllaços per referència
    s = re.sub(r"\[\^[^\]]+\]", "", s)                          # crides a notes [^1]
    s = re.sub(r"<[^>\n]+>", "", s)                             # etiquetes HTML
    s = re.sub(r"`([^`]+)`", r"\1", s)                          # codi inline
    s = re.sub(r"(\*\*|__)(.+?)\1", r"\2", s)                   # negreta
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", s)  # cursiva *
    s = re.sub(r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])", r"\1", s)    # cursiva _
    s = re.sub(r"~~(.+?)~~", r"\1", s)
    s = s.replace("\\", "")                                     # escapes
    return s


def markdown_to_blocks(text: str) -> list[Block]:
    """Converteix markdown a blocs (títols amb nivell + paràgrafs nets)."""
    lines = text.split("\n")
    blocks: list[Block] = []
    buf: list[str] = []
    in_fence = False

    def flush():
        if buf:
            par = unwrap_lines(strip_inline_md("\n".join(buf)))
            if par.strip():
                blocks.append(Block(par.strip()))
            buf.clear()

    i = 0
    while i < len(lines):
        ln = lines[i]
        if _RE_FENCE.match(ln):
            flush()
            in_fence = not in_fence
            i += 1
            continue
        if in_fence:          # blocs de codi: improbables en Pla; es descarten
            i += 1
            continue
        if re.match(r"^\[\^[^\]]+\]:", ln):   # definició de nota a peu
            flush()
            buf.append(re.sub(r"^\[\^[^\]]+\]:\s*", "", ln))
            flush()
            i += 1
            continue
        m = _RE_ATX.match(ln)
        if m:
            flush()
            title = strip_inline_md(m.group(2)).strip()
            if title:
                blocks.append(Block(title, kind="heading", level=len(m.group(1))))
            i += 1
            continue
        # títol setext: línia de text seguida de === o ---
        if (ln.strip() and i + 1 < len(lines) and _RE_SETEXT.match(lines[i + 1])
                and not buf and not _RE_HR.match(ln)):
            level = 1 if lines[i + 1].strip().startswith("=") else 2
            blocks.append(Block(strip_inline_md(ln).strip(), kind="heading", level=level))
            i += 2
            continue
        if _RE_HR.match(ln):     # *** / --- : canvi d'escena -> salt de paràgraf
            flush()
            i += 1
            continue
        if not ln.strip():
            flush()
            i += 1
            continue
        ln = re.sub(r"^\s*>\s?", "", ln)                 # citacions
        ln = re.sub(r"^\s*[*+]\s+", "- ", ln)             # llistes -> "- "
        if ln.strip().startswith("|"):                    # taules -> text
            if re.fullmatch(r"\s*\|?[\s:\-|]+\|?\s*", ln):
                i += 1
                continue
            ln = " · ".join(c.strip() for c in ln.strip().strip("|").split("|"))
        buf.append(ln)
        i += 1
    flush()
    return blocks


# --------------------------------------------------------------------------------------
# Document -> chunks
# --------------------------------------------------------------------------------------


def process_file(path: Path, cfg, args) -> list[dict]:
    raw = read_text_file(path)
    fm: dict = {}
    if path.suffix.lower() in (".md", ".markdown"):
        fm, raw = parse_front_matter(raw)
        blocks = markdown_to_blocks(normalize_text(raw))
        fmt = "md"
    else:
        blocks = paragraphs_to_blocks(normalize_text(raw))
        fmt = "txt"

    doc_meta = base_doc_meta(path, args, fmt)
    # Si el .md porta front matter (title, year...), s'aprofita, però mai
    # sobreescriu el que s'ha indicat per línia d'ordres.
    for k, v in fm.items():
        if v is not None and doc_meta.get(k) is None:
            doc_meta[k] = v
    # Nota: en .txt/.md no hi ha pàgines. La posició del chunk queda a
    # chunk_index, char_start/char_end i section (capítol).
    return build_chunks(blocks, doc_meta, cfg)


def main(argv=None) -> int:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    args = ap.parse_args(argv)
    path = Path(args.input)
    if not path.is_file() or path.suffix.lower() not in TEXT_EXTS:
        print(f"Cal un fitxer .txt o .md: {path}", file=sys.stderr)
        return 1
    cfg = config_from_args(args)
    chunks = process_file(path.resolve(), cfg, args)
    out = Path(args.out) if args.out else default_out_path(path, args.out_dir)
    write_jsonl(chunks, out)
    print_report(chunks, out, args.preview)
    return 0


if __name__ == "__main__":
    sys.exit(main())
