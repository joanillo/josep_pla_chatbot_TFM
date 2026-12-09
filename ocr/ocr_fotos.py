#!/usr/bin/env python3
"""
OCR de fotos de documents fetes amb el mòbil, amb Qwen3-VL en local.

Dos motors possibles:
  * ollama (per defecte): fa servir el servidor d'Ollama que ja tens instal·lat.
        ollama pull qwen3-vl:8b-instruct
        pip install pillow
  * hf: Hugging Face transformers directament a la GPU.
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
        pip install -U "transformers>=4.57" accelerate pillow

Ús:
    python ocr_fotos.py carpeta_fotos/ -o document.md
    python ocr_fotos.py carpeta_fotos/ --rotate 0          # sense rotar
    python ocr_fotos.py carpeta_fotos/ --backend hf --model Qwen/Qwen3-VL-4B-Instruct

Les fotos s'ordenen pel segell de temps del nom (PXL_20261129_082243663.jpg).
Si un fitxer no el té, s'usa la data EXIF de la foto i, si tampoc, la data del fitxer.
"""

import argparse
import base64
import io
import json
import re
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}

PROMPT = (
    "Transcriu tot el text d'aquesta imatge d'un document, exactament tal com apareix, "
    "sense traduir-lo ni resumir-lo. Mantén l'ordre de lectura, els paràgrafs i els salts "
    "de línia. Formata els títols i les llistes en Markdown i les taules com a taules "
    "Markdown. Ignora el que quedi fora del document (taula, dits, fons). "
    "Si una paraula és il·legible, escriu [il·legible]. Retorna només la transcripció."
)

# PXL_20261129_082243663.jpg -> 2026-11-29 08:22:43.663
# També accepta IMG_20261129_082243.jpg, 20261129_082243.jpg, etc.
STAMP_RE = re.compile(r"(\d{8})[_-](\d{6})(\d{0,3})")


# ---------------------------------------------------------------- ordenació

def timestamp_of(path: Path) -> datetime:
    m = STAMP_RE.search(path.stem)
    if m:
        date, time, ms = m.groups()
        try:
            return datetime.strptime(date + time + (ms or "0").ljust(3, "0"), "%Y%m%d%H%M%S%f")
        except ValueError:
            pass
    try:  # data EXIF de captura
        with Image.open(path) as img:
            exif = img.getexif().get_ifd(0x8769)  # Exif IFD
            raw = exif.get(36867) or img.getexif().get(306)  # DateTimeOriginal / DateTime
            if raw:
                return datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return datetime.fromtimestamp(path.stat().st_mtime)


def collect_images(inputs):
    files = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += [f for f in p.iterdir() if f.suffix.lower() in EXTENSIONS]
        elif p.is_file():
            files.append(p)
        else:
            print(f"Avís: no trobo {p}", file=sys.stderr)
    return sorted(set(files), key=lambda f: (timestamp_of(f), f.name))


# ---------------------------------------------------------------- imatge

def load_image(path: Path, max_side: int, rotate: int, use_exif: bool) -> Image.Image:
    if path.suffix.lower() == ".heic":
        try:
            from pillow_heif import register_heif_opener  # pip install pillow-heif
            register_heif_opener()
        except ImportError:
            sys.exit("Per a fitxers .heic instal·la: pip install pillow-heif")
    img = Image.open(path)
    if use_exif:
        img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    if rotate % 360:
        # PIL gira en sentit antihorari amb angles positius
        img = img.rotate(rotate, expand=True)
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return img


# ---------------------------------------------------------------- motor Ollama

class OllamaOCR:
    def __init__(self, model, host, num_ctx, max_tokens):
        self.model, self.url = model, host.rstrip("/") + "/api/chat"
        self.num_ctx, self.max_tokens = num_ctx, max_tokens

    def __call__(self, img, prompt):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(buf.getvalue()).decode()],
            }],
            "options": {
                "temperature": 0,
                "repeat_penalty": 1.05,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
            },
        }
        req = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            sys.exit(f"Error d'Ollama ({e.code}): {e.read().decode(errors='ignore')}")
        except urllib.error.URLError:
            sys.exit("No puc connectar amb Ollama. Està en marxa? (ollama serve)")
        return data["message"]["content"].strip()


# ---------------------------------------------------------------- motor Hugging Face

class HFOCR:
    def __init__(self, model_id, use_4bit, max_tokens):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if not torch.cuda.is_available():
            sys.exit("No es detecta CUDA. Revisa que tens PyTorch amb suport cu128.")
        kwargs = {"device_map": "cuda", "dtype": torch.bfloat16}
        if use_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        self.torch = torch
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.max_tokens = max_tokens

    def __call__(self, img, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_tokens,
                                      do_sample=False, repetition_penalty=1.05)
        text = self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        self.torch.cuda.empty_cache()
        return text.strip()


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="OCR de fotos de documents amb Qwen3-VL")
    ap.add_argument("inputs", nargs="+", help="Imatges o carpetes amb imatges")
    ap.add_argument("-o", "--output", default="ocr_resultat.md", help="Fitxer de sortida (Markdown)")
    ap.add_argument("--backend", choices=["ollama", "hf"], default="ollama")
    ap.add_argument("--model", default=None,
                    help="Ollama: qwen3-vl:8b-instruct (defecte) | HF: Qwen/Qwen3-VL-4B-Instruct (defecte)")
    ap.add_argument("--host", default="http://localhost:11434", help="URL del servidor Ollama")
    ap.add_argument("--4bit", dest="use_4bit", action="store_true", help="(HF) carrega en 4 bits")
    ap.add_argument("--rotate", type=int, default=90,
                    help="Graus a girar en sentit antihorari (defecte 90; -90 = horari; 0 = res)")
    ap.add_argument("--no-exif", action="store_true",
                    help="No apliquis l'orientació EXIF abans de girar")
    ap.add_argument("--max-side", type=int, default=2048, help="Costat màxim de la imatge (px)")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Màxim de tokens per pàgina")
    ap.add_argument("--num-ctx", type=int, default=16384, help="(Ollama) mida del context")
    ap.add_argument("--prompt", default=PROMPT, help="Instrucció personalitzada")
    ap.add_argument("--dry-run", action="store_true", help="Només mostra l'ordre de les pàgines")
    args = ap.parse_args()

    files = collect_images(args.inputs)
    if not files:
        sys.exit("No hi ha imatges per processar.")

    print("Ordre de les pàgines:")
    for i, f in enumerate(files, 1):
        print(f"  {i:3d}. {timestamp_of(f):%Y-%m-%d %H:%M:%S}  {f.name}")
    if args.dry_run:
        return

    if args.backend == "ollama":
        model = args.model or "qwen3-vl:8b-instruct"
        ocr = OllamaOCR(model, args.host, args.num_ctx, args.max_tokens)
    else:
        model = args.model or "Qwen/Qwen3-VL-4B-Instruct"
        print(f"Carregant {model}...")
        ocr = HFOCR(model, args.use_4bit, args.max_tokens)
    print(f"Motor: {args.backend} · model: {model}\n")

    out_path = Path(args.output)
    with out_path.open("w", encoding="utf-8") as f:
        for i, path in enumerate(files, 1):
            print(f"[{i}/{len(files)}] {path.name}")
            img = load_image(path, args.max_side, args.rotate, not args.no_exif)
            text = ocr(img, args.prompt)
            path.with_suffix(".ocr.md").write_text(text, encoding="utf-8")
            f.write(f"<!-- Pàgina {i}: {path.name} -->\n\n{text}\n\n---\n\n")
            f.flush()

    print(f"\nFet. Resultat complet a: {out_path.resolve()}")


if __name__ == "__main__":
    main()