"""
Escombrat de paràmetres amb Matxa-TTS v2: per cada veu, genera les frases de prova
amb totes les combinacions de temperature i length_scale.

Reutilitza les frases, les veus i la funció de síntesi de genera_veus_v2.py,
que ha d'estar a la mateixa carpeta.

Per defecte: totes les veus, totes les frases,
    temperature  = 0.3 0.5 0.7 0.9 1.1
    length_scale = 0.7 0.9 1.1 1.3
(16 veus x 10 frases x 20 combinacions = 3200 àudios)

Ús (amb el venv activat, des de la carpeta Matcha-TTS):
    python genera_veus_parametres_frases.py
    python genera_veus_parametres_frases.py --veus 6 7 --frases 1 2 3
    python genera_veus_parametres_frases.py --temperatures 0.5 0.7 --length_scales 0.9 1.1
    python genera_veus_parametres_frases.py --sobreescriu   # torna a generar els que ja existeixen

Els fitxers es desen a <output_dir>/temp<T>_ls<L>/ amb el nom
    <id>_<accent>_<nom>_temp<T>_ls<L>_<frase>.wav
Els que ja existeixen se salten, així es pot reprendre un escombrat interromput.
"""
import argparse
import itertools
from pathlib import Path

import torch
import soundfile as sf
from vocos import Vocos
from vocos.spectral_ops import ISTFT

from matcha.models.matcha_tts import MatchaTTS

from genera_veus import FRASES, MATXA_HF, SAMPLE_RATE, VEUS, VOCODER_HF, sintetitza

TEMPERATURES = [0.667] # aquest és el valor per defecte del projecte
LENGTH_SCALES = [0.7, 0.9, 1.1, 1.3, 1.5]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output_dir", default="escombrat_matxa/")
    p.add_argument("--veus", type=int, nargs="+", default=sorted(VEUS), help="ID de les veus a generar")
    p.add_argument("--frases", type=int, nargs="+", default=list(range(1, len(FRASES) + 1)),
                   help=f"Números de les frases a generar (1-{len(FRASES)})")
    p.add_argument("--temperatures", type=float, nargs="+", default=TEMPERATURES)
    p.add_argument("--length_scales", type=float, nargs="+", default=LENGTH_SCALES,
                   help="Més alt = més lent")
    p.add_argument("--steps", type=int, default=20, help="Passos de flow matching")
    p.add_argument("--sense_denoiser", action="store_true", help="Desactiva el filtre de soroll")
    p.add_argument("--sobreescriu", action="store_true", help="Torna a generar els fitxers que ja existeixen")
    args = p.parse_args()

    # Filtra veus i frases no vàlides abans de començar
    veus = [v for v in args.veus if v in VEUS]
    for v in set(args.veus) - set(veus):
        print(f"ID de veu {v} desconegut, el salto.")
    frases = [f for f in args.frases if 1 <= f <= len(FRASES)]
    for f in set(args.frases) - set(frases):
        print(f"Frase {f} fora de rang, la salto.")

    combinacions = list(itertools.product(args.temperatures, args.length_scales))
    total = len(veus) * len(frases) * len(combinacions)
    print(f"{len(veus)} veus x {len(frases)} frases x {len(combinacions)} combinacions = {total} àudios")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositiu: {device}")

    print("Carregant Matxa v2...")
    model = MatchaTTS.from_pretrained(MATXA_HF, token_hf=None, device=device).to(device)
    print("Carregant alVoCat...")
    vocoder = Vocos.from_pretrained(VOCODER_HF, device=device).to(device)
    istft = ISTFT(n_fft=1024, hop_length=256, win_length=1024, padding="same").to(device)

    out_root = Path(args.output_dir)
    fets = saltats = 0

    for temperature, length_scale in combinacions:
        sub = out_root / f"temp{temperature:.2f}_ls{length_scale:.2f}"
        sub.mkdir(parents=True, exist_ok=True)
        print(f"\n== temperature={temperature:.2f}  length_scale={length_scale:.2f} ==")

        for spk_id in veus:
            accent, nom = VEUS[spk_id]
            for num_frase in frases:
                fitxer = sub / (f"{spk_id:02d}_{accent}_{nom}"
                                f"_temp{temperature:.2f}_ls{length_scale:.2f}"
                                f"_{num_frase:02d}.wav")
                n = fets + saltats + 1
                if fitxer.exists() and not args.sobreescriu:
                    saltats += 1
                    continue
                audio = sintetitza(model, vocoder, istft, FRASES[num_frase - 1], spk_id, device,
                                   temperature, length_scale, args.steps,
                                   denoise=not args.sense_denoiser)
                sf.write(fitxer, audio, SAMPLE_RATE)
                fets += 1
                print(f"  [{n}/{total}] {fitxer}  ({len(audio) / SAMPLE_RATE:.1f} s)")

    print(f"\nFet! {fets} àudios generats, {saltats} ja existien. Són a '{out_root}/'.")


if __name__ == "__main__":
    main()
