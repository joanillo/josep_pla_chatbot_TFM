#!/usr/bin/env python3
"""Tradueix un fitxer de text del castellà al català amb salamandraTA-7b-instruct.

Ús:
    python tradueix.py entrada.txt sortida.txt
    python tradueix.py entrada.txt sortida.txt --bits 4      # menys VRAM, més ràpid
    python tradueix.py entrada.txt sortida.txt --target Valencian
"""

import argparse
import re
import sys
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "BSC-LT/salamandraTA-7b-instruct"
MAX_CHARS = 1200  # els paràgrafs més llargs es parteixen per frases


def carrega_model(bits: int):
    if bits == 16:
        # ~15,5 GB: va molt just en una targeta de 16 GB
        kwargs = {"torch_dtype": torch.bfloat16}
    else:
        quant = (
            BitsAndBytesConfig(load_in_8bit=True)
            if bits == 8
            else BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        )
        kwargs = {"quantization_config": quant}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", **kwargs)
    model.eval()
    return tokenizer, model


def parteix(paragraf: str) -> list[str]:
    """Parteix un paràgraf llarg en blocs de frases de MAX_CHARS com a màxim."""
    if len(paragraf) <= MAX_CHARS:
        return [paragraf]
    frases = re.split(r"(?<=[.!?…])\s+", paragraf)
    blocs, actual = [], ""
    for frase in frases:
        if actual and len(actual) + len(frase) + 1 > MAX_CHARS:
            blocs.append(actual)
            actual = frase
        else:
            actual = f"{actual} {frase}".strip()
    if actual:
        blocs.append(actual)
    return blocs


@torch.inference_mode()
def tradueix(text: str, tokenizer, model, source: str, target: str, beams: int) -> str:
    instruccio = (
        f"Translate the following text from {source} into {target}.\n"
        f"{source}: {text} \n{target}:"
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruccio}],
        tokenize=False,
        add_generation_prompt=True,
        date_string=datetime.today().strftime("%Y-%m-%d"),
    )
    inputs = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
    n_text = len(tokenizer.encode(text, add_special_tokens=False))
    outputs = model.generate(
        input_ids=inputs.to(model.device),
        max_new_tokens=min(2048, int(n_text * 1.5) + 32),
        num_beams=beams,
        early_stopping=beams > 1,
        do_sample=False,
    )
    return tokenizer.decode(outputs[0, inputs.shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada")
    ap.add_argument("sortida")
    ap.add_argument("--source", default="Spanish")
    ap.add_argument("--target", default="Catalan", help="p. ex. Catalan o Valencian")
    ap.add_argument("--bits", type=int, choices=[4, 8, 16], default=8, help="quantització (per defecte 8)")
    ap.add_argument("--beams", type=int, default=4, help="beam search; 1 = més ràpid")
    ap.add_argument("--encoding", default="utf-8")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("AVÍS: no s'ha detectat cap GPU amb CUDA; anirà molt lent.", file=sys.stderr)

    with open(args.entrada, encoding=args.encoding) as f:
        linies = f.read().splitlines()

    print(f"Carregant {MODEL_ID} ({args.bits} bits)...", file=sys.stderr)
    tokenizer, model = carrega_model(args.bits)

    total = sum(1 for l in linies if l.strip())
    fet = 0
    # S'escriu línia a línia: si s'interromp, el que ja està traduït queda desat.
    with open(args.sortida, "w", encoding="utf-8") as out:
        for linia in linies:
            if not linia.strip():
                out.write("\n")
                continue
            sagnat = linia[: len(linia) - len(linia.lstrip())]
            blocs = parteix(linia.strip())
            traduit = " ".join(
                tradueix(b, tokenizer, model, args.source, args.target, args.beams) for b in blocs
            )
            out.write(sagnat + traduit + "\n")
            out.flush()
            fet += 1
            print(f"\r{fet}/{total} paràgrafs", end="", file=sys.stderr)

    print(f"\nFet: {args.sortida}", file=sys.stderr)


if __name__ == "__main__":
    main()
