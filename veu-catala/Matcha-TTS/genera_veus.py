"""
Genera una bateria de 10 frases amb les 16 veus de Matxa-TTS v2 (multiaccent, grafemes).

Cada fitxer de sortida porta com a sufix el número de la frase (_01.wav, _02.wav, ...).

Ús (amb el venv activat, des de la carpeta Matcha-TTS):
    python genera_veus.py
    python genera_veus.py --output_dir proves
    python genera_veus.py --veus 6 7 8 9          # només algunes veus
    python genera_veus.py --frases 1 3 5          # només algunes frases (numerades de l'1 al 10)

Recorda: escriu els números en lletres ("vint-i-tres", no "23").
"""
import argparse
from pathlib import Path

import soundfile as sf
import torch
from vocos import Vocos
from vocos.spectral_ops import ISTFT

from matcha.models.matcha_tts import MatchaTTS
from matcha.text import text_to_sequence
from matcha.utils.utils import intersperse

MATXA_HF = "BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes"
VOCODER_HF = "projecte-aina/alvocat-vocos-22khz"
SAMPLE_RATE = 22050

# ID de veu -> (accent, nom). Els noms no són els dels locutors reals.
VEUS = {
    0: ("balear", "quim"),
    1: ("balear", "olga"),
    2: ("central", "grau"),
    3: ("central", "elia"),
    4: ("nord-occidental", "pere"),
    5: ("nord-occidental", "emma"),
    6: ("valencia", "lluc"),
    7: ("valencia", "gina"),
    8: ("valencia", "arnau"),
    9: ("valencia", "berta"),
    10: ("balear", "bm"),
    11: ("central", "cf"),
    12: ("central", "cm"),
    13: ("nord-occidental", "estel"),
    14: ("septentrional", "jordi"),
    15: ("septentrional", "laura"),
}

# Bateria de frases de prova (frases planes, sense accents ni interrogants).
FRASES = [
    "Avui el sol entra per la finestra del menjador i tot sembla possible, encara que fora faci fred i el carrer estigui buit.",
    "Ballem sense sabates fins que surti la lluna, i quan arribi la matinada tornarem a casa cantant per la carretera.",
    "La platja estava plena de gent que cantava amb nosaltres, i el soroll de les onades se sentia per sota de la guitarra.",
    "Tenim la furgoneta a punt i les ganes de marxar, ara ens falta decidir si anem cap al nord o seguim la costa.",
    "Sempre que plou penso en aquell estiu a la costa, les nits a la sorra mirant les estrelles amb la teva samarreta posada.",
    "Els amics de sempre ens esperen al bar del poble, amb la taula de fora parada i una ampolla de vi negre per obrir.",
    "Respira fort i deixa que el ritme et porti lluny, que les preocupacions es quedin a terra mentre tu vas pujant.",
    "Les nits de juliol fan olor de mar i de festa, i els carrers del poble s'omplen de llums penjades d'una finestra a l'altra.",
    "Pujarem la muntanya abans que surti el sol, i des de dalt veurem tot el poble encara adormit sota la boira.",
    "No tinc pressa, avui la vida va lenta, i penso quedar-me estirat a l'herba fins que el cel es torni de color taronja.",
]


@torch.inference_mode()
def sintetitza(model, vocoder, istft, text, spk_id, device,
               temperature, length_scale, n_timesteps, denoise):
    x = torch.tensor(intersperse(text_to_sequence(text, ["basic_cleaners"]), 0),
                     dtype=torch.long, device=device)[None]
    x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
    spks = torch.tensor([spk_id], dtype=torch.long, device=device)

    out = model.synthesise(x, x_lengths, n_timesteps=n_timesteps, temperature=temperature,
                           spks=spks, length_scale=length_scale, sway_sampling_coef=-1.0)
    mel = out["mel"]

    if not denoise:
        audio, _ = vocoder.decode(mel)
        return audio.cpu().squeeze().numpy()

    # Mateix filtre de soroll que el script oficial: resta el "biaix" del vocoder
    _, spec = vocoder.decode(mel)
    _, spec_bias = vocoder.decode(torch.zeros_like(mel))
    mag = spec.abs()
    mag_bias = spec_bias.abs()
    mag_net = torch.clamp(mag - mag_bias * 0.0025, min=0.0)
    angle = torch.angle(spec)
    spec_net = torch.polar(mag_net, angle)
    audio = istft(spec_net)
    return audio.cpu().squeeze().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output_dir", default="veus_matxa/")
    p.add_argument("--veus", type=int, nargs="+", default=sorted(VEUS), help="ID de les veus a generar")
    p.add_argument("--frases", type=int, nargs="+", default=list(range(1, len(FRASES) + 1)),
                   help=f"Números de les frases a generar (1-{len(FRASES)})")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--length_scale", type=float, default=0.9, help="Més alt = més lent")
    p.add_argument("--steps", type=int, default=20, help="Passos de flow matching")
    p.add_argument("--sense_denoiser", action="store_true", help="Desactiva el filtre de soroll")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositiu: {device}")

    print("Carregant Matxa v2...")
    model = MatchaTTS.from_pretrained(MATXA_HF, token_hf=None, device=device).to(device)
    print("Carregant alVoCat...")
    vocoder = Vocos.from_pretrained(VOCODER_HF, device=device).to(device)
    istft = ISTFT(n_fft=1024, hop_length=256, win_length=1024, padding="same").to(device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for spk_id in args.veus:
        if spk_id not in VEUS:
            print(f"  ID de veu {spk_id} desconegut, el salto.")
            continue
        accent, nom = VEUS[spk_id]
        print(f"Veu {spk_id:02d} ({accent}, {nom}):")

        for num_frase in args.frases:
            if not 1 <= num_frase <= len(FRASES):
                print(f"  Frase {num_frase} fora de rang, la salto.")
                continue
            text = FRASES[num_frase - 1]
            fitxer = out_dir / (f"{spk_id:02d}_{accent}_{nom}"
                                f"_temp{args.temperature:.2f}_ls{args.length_scale:.2f}"
                                f"_{num_frase:02d}.wav")
            audio = sintetitza(model, vocoder, istft, text, spk_id, device,
                               args.temperature, args.length_scale, args.steps,
                               denoise=not args.sense_denoiser)
            sf.write(fitxer, audio, SAMPLE_RATE)
            print(f"  {fitxer}  ({len(audio) / SAMPLE_RATE:.1f} s)")

    print(f"Fet! Els àudios són a '{out_dir}/'.")


if __name__ == "__main__":
    main()
