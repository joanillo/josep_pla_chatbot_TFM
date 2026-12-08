# Chunking per al RAG de Josep Pla

Tres fitxers, un sol criteri de chunking:

| Fitxer | Funció |
|---|---|
| `chunking_core.py` | Criteri comú: normalització, segmentació en frases (català), empaquetat amb solapament, metadades. |
| `chunk_text.py` | Lector de `.txt` i `.md` → blocs → `build_chunks` |
| `chunk_pdf.py` | Lector de PDF amb PyMuPDF → blocs → `build_chunks` |

Els dos scripts han d'estar a la mateixa carpeta que `chunking_core.py`.

## Instal·lació

```bash
pip install pymupdf            # només per als PDF
```

## Ús: un document cada vegada

```bash
python chunk_text.py corpus/quadern_gris.txt
#   -> chunks/quadern_gris.txt.chunks.jsonl

python chunk_text.py corpus/notes.md --preview 3          # mostra els 3 primers chunks

python chunk_pdf.py corpus/viatge.pdf --pages 9-410       # salta portada i índex
#   -> chunks/viatge.pdf.chunks.jsonl

# Títol i metadades extra (opcionals; també es poden afegir més tard a Qdrant)
python chunk_pdf.py corpus/viatge.pdf --title "Viatge a la Catalunya Vella" --meta any=1944

# Canviar la mida dels chunks i el solapament (en caràcters)
python chunk_text.py corpus/quadern_gris.txt --chunk-size 1000 --overlap 150
```

Opcions comunes: `-o`, `--out-dir`, `--doc-id`, `--title`, `--meta CLAU=VALOR` (repetible),
`--author`, `--chunk-size`, `--overlap`, `--min-size`, `--no-sections`, `--preview N`.
Només PDF: `--pages`, `--ocr`, `--keep-footnotes`, `--heuristic-headings`.

Mides en caràcters. Valors per defecte: chunks de 1200, solapament de 200, mínim de 300.

## Criteri de chunking

1. Un chunk no travessa mai un capítol/secció (`--no-sections` per desactivar-ho).
2. Unitat preferida: el paràgraf sencer. Si el chunk ja està ple a ≥55% i el paràgraf
   següent no hi cap sencer, es tanca el chunk abans del paràgraf.
3. Si no, es parteix per frases (abreviatures catalanes, inicials, diàlegs amb —, «»).
4. Una frase massa llarga es parteix per `; :`, després per `,` i en últim terme per
   espais. Mai es talla una paraula.
5. Solapament amb frases senceres del final del chunk anterior.
6. Un darrer chunk de secció massa petit s'annexa a l'anterior (fins a 1,25× la mida).

## Sortida (JSONL, un chunk per línia)

```json
{
  "id": "uuid5 determinista a partir de doc_id + chunk_index",
  "text": "text del chunk",
  "metadata": {
    "doc_id": "quadern_gris.pdf", "filename": "quadern_gris.pdf", "format": "pdf",
    "author": "Josep Pla", "title": null, "file_sha1": "...",
    "chunk_index": 12, "n_chunks": 840, "section": "1918 > Març",
    "char_start": 18230, "char_end": 19410, "n_chars": 1180,
    "page_start": 37, "page_end": 38,                 // només PDF (pàgina física)
    "page_label_start": "25", "page_label_end": "26"  // només PDF amb etiquetes de pàgina
  }
}
```

En `.txt`/`.md` no hi ha pàgines: la posició queda a `section`, `chunk_index` i
`char_start`/`char_end`. `title` sempre hi és (pot ser `null`), perquè tots els punts
tinguin la mateixa forma i el puguis omplir després.

## Cap a Qdrant (fase següent)

- **Una sola col·lecció per a tot el corpus** (p. ex. `josep_pla`), no una per document.
  El RAG ha de cercar a tota l'obra d'una vegada; per limitar a una obra es filtra per
  `doc_id`. Crea índexs de payload per a `doc_id`, `title`, `format` (i `any`, si en poses).
- Vectoritza amb `chunking_core.build_embed_text(text, title, section)` en el moment de
  fer els embeddings, perquè el títol vigent quedi dins del vector.
- Desa `text` + `metadata` com a payload i `id` com a id del punt.
- Re-processar un document: esborra primer els seus punts (filtre `doc_id`) i després
  fes l'upsert, perquè si ara surten menys chunks no en quedin d'antics.
- Posar o canviar el títol més tard: `set_payload` amb filtre per `doc_id`, sense tornar
  a calcular embeddings (si vols el títol també dins del vector, cal re-vectoritzar aquell document).
