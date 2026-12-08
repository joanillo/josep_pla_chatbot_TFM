#!/usr/bin/env python3
"""
Neteja el resultat de ocr_fotos.py:

  * treu les marques de pàgina  <!-- Pàgina N: fitxer.jpg -->
  * treu els separadors de pàgina  ---
  * uneix les paraules partides a final de línia  (pre-\\ncís -> precís)
  * uneix les línies del llibre en paràgrafs: un paràgraf = una línia,
    amb una línia en blanc entre paràgrafs
  * uneix els paràgrafs que continuen d'una pàgina a la següent
  * treu els números de pàgina sols (opcional: --mantenir-numeros)

Ús:
    python ocr_neteja.py document.md                 # -> document_net.md
    python ocr_neteja.py document.md -o net.md
    python ocr_neteja.py document.md --nomes-linies-en-blanc
"""

import argparse
import re
import statistics
from pathlib import Path

PAGE_MARK = re.compile(r"^\s*<!--.*?-->\s*$")
SEPARATOR = re.compile(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$")
PAGE_NUMBER = re.compile(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$")

# Línies amb estructura Markdown que no s'han d'ajuntar amb altres
STRUCT = re.compile(r"^\s*(#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>)")
# Inici típic de diàleg en un llibre
DIALOGUE = re.compile(r"^\s*[—–]")

# Final de frase (amb cometes o parèntesis de tancament opcionals)
END_SENTENCE = re.compile(r"[.!?…:][»”\"')\]]*\s*$")

# Guionet de partició al final de línia (inclou guionet tou i ¬)
HYPHEN_END = re.compile(r"(\w)[-‐¬­]\s*$")

# Pronoms febles: "dóna-\nli" o "porta-\nho" són guionets de debò
CLITICS = {
    "me", "te", "se", "nos", "vos", "us", "li", "lo", "la", "los", "les",
    "ho", "hi", "en", "ne", "m", "t", "s", "n", "l", "ns", "ls", "hi",
}


def join_hyphen(left: str, right: str) -> str:
    """Uneix 'left' (acabat en guionet) amb 'right'."""
    right = right.lstrip()
    first = re.match(r"[\w·']+", right)
    first_word = first.group(0).lower().split("'")[0] if first else ""
    if right[:1].islower() and first_word not in CLITICS:
        return HYPHEN_END.sub(r"\1", left) + right      # pre- + cís -> precís
    return left.rstrip() + right                        # dóna- + li -> dóna-li


def fix_inline_hyphens(text: str) -> str:
    """'pre- cís' dins d'una mateixa línia -> 'precís' (no toca 'pre- i post-')."""
    def repl(m):
        nxt = m.group(2)
        if nxt.lower() in {"i", "o", "ni", "y", "u", "and", "or"} | CLITICS:
            return m.group(0)
        return m.group(1) + nxt
    return re.sub(r"(\w)[-‐­] (\w[\w·]*)", repl, text)


def join_lines(lines):
    """Uneix una llista de línies d'un mateix paràgraf en una sola."""
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if not out:
            out = ln
        elif HYPHEN_END.search(out):
            out = join_hyphen(out, ln)
        else:
            out = out + " " + ln
    return re.sub(r"[ \t]{2,}", " ", out)


def split_pages(text: str):
    """Separa el document en pàgines a partir de les marques i els ---."""
    pages, cur = [], []
    for ln in text.splitlines():
        if PAGE_MARK.match(ln) or SEPARATOR.match(ln):
            if any(l.strip() for l in cur):
                pages.append(cur)
            cur = []
        else:
            cur.append(ln)
    if any(l.strip() for l in cur):
        pages.append(cur)
    return pages


def strip_page_numbers(lines):
    """Treu números de pàgina sols al principi o al final de la pàgina."""
    idx = [i for i, l in enumerate(lines) if l.strip()]
    if not idx:
        return lines
    drop = set()
    for i in (idx[0], idx[-1]):
        if PAGE_NUMBER.match(lines[i]):
            drop.add(i)
    return [l for i, l in enumerate(lines) if i not in drop]


def page_paragraphs(lines, only_blank_lines: bool):
    """Converteix les línies d'una pàgina en paràgrafs."""
    text_lines = [l.strip() for l in lines if l.strip() and not STRUCT.match(l)]
    lengths = [len(l) for l in text_lines if len(l) > 20]
    full = statistics.median(lengths) if lengths else 60

    paras, cur = [], []

    def flush():
        if cur:
            paras.append(join_lines(cur))
            cur.clear()

    for ln in lines:
        s = ln.strip()
        if not s:                         # línia en blanc
            if cur and HYPHEN_END.search(cur[-1]):
                continue                  # paraula partida: continua
            flush()
            continue
        if STRUCT.match(ln):              # títols, llistes, taules: línia pròpia
            flush()
            paras.append(s)
            continue
        if cur and not only_blank_lines:
            prev = cur[-1]
            short = len(prev) < 0.8 * full
            if DIALOGUE.match(s) and END_SENTENCE.search(prev):
                flush()                   # nova intervenció de diàleg
            elif END_SENTENCE.search(prev) and short:
                flush()                   # darrera línia curta d'un paràgraf
        cur.append(s)
    flush()
    return paras


def ends_open(par: str) -> bool:
    """El paràgraf acaba sense punt final (continua a la pàgina següent)."""
    return not STRUCT.match(par) and not END_SENTENCE.search(par)


def clean(text: str, only_blank_lines: bool, keep_numbers: bool) -> str:
    result = []
    for page in split_pages(text):
        if not keep_numbers:
            page = strip_page_numbers(page)
        paras = page_paragraphs(page, only_blank_lines)
        if not paras:
            continue
        # continuació entre pàgines
        if result and ends_open(result[-1]) and not STRUCT.match(paras[0]):
            first = paras.pop(0)
            if HYPHEN_END.search(result[-1]):
                result[-1] = join_hyphen(result[-1], first)
            else:
                result[-1] = result[-1] + " " + first
        result.extend(paras)

    result = [fix_inline_hyphens(p) for p in result]
    return "\n\n".join(result).strip() + "\n"


def main():
    ap = argparse.ArgumentParser(description="Neteja el Markdown generat per ocr_fotos.py")
    ap.add_argument("input", help="Fitxer .md generat per l'OCR")
    ap.add_argument("-o", "--output", help="Fitxer de sortida (per defecte: <nom>_net.md)")
    ap.add_argument("--nomes-linies-en-blanc", action="store_true",
                    help="Només considera paràgraf nou les línies en blanc de l'OCR "
                         "(sense endevinar-ho per punt final + línia curta)")
    ap.add_argument("--mantenir-numeros", action="store_true",
                    help="No treguis els números de pàgina sols")
    args = ap.parse_args()

    src = Path(args.input)
    dst = Path(args.output) if args.output else src.with_name(src.stem + "_net.md")
    text = src.read_text(encoding="utf-8")
    cleaned = clean(text, args.nomes_linies_en_blanc, args.mantenir_numeros)
    dst.write_text(cleaned, encoding="utf-8")

    n = cleaned.count("\n\n") + 1
    print(f"Fet: {n} paràgrafs -> {dst.resolve()}")


if __name__ == "__main__":
    main()