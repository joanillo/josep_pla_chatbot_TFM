#!/usr/bin/env python3
"""
Sintetitza amb un checkpoint (.ckpt) del fine-tuning de Matxa-TTS + vocoder alVoCat.

Poseu aquest fitxer a l'arrel de Matcha-TTS (al costat de matxa_graphemes_alvocat_inference.py).

Exemples:
  python sintetitzar_ckpt.py logs/train/veu_joan/runs/<data>/checkpoints/last.ckpt \
      --text "Bon dia, això és una prova de la meva veu." --speaker_id 15

  python sintetitzar_ckpt.py last.ckpt --fitxer_text frases_prova.txt --speaker_id 15 --sortida proves/

  # A més, exporta el model en el mateix format que el repositori de Hugging Face
  python sintetitzar_ckpt.py last.ckpt --exporta model_joan/
"""
import argparse
import os
from pathlib import Path

import soundfile as sf
import torch
from omegaconf import OmegaConf

from matcha.models.matcha_tts import MatchaTTS
from matcha.text import text_to_sequence
from matcha.utils.utils import intersperse
from vocos import Vocos
from vocos.spectral_ops import ISTFT

SR = 22050
CLAUSES_MODEL = ["n_vocab", "n_spks", "spk_emb_dim", "n_feats", "encoder", "decoder", "cfm",
                 "data_statistics", "out_size", "optimizer", "scheduler", "prior_loss"]


def carregar_ckpt(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    hp = dict(ckpt["hyper_parameters"])
    model = MatchaTTS(**hp)
    # durant la validació s'hi enganxa el vocoder; no forma part del model acústic
    sd = {k: v for k, v in ckpt["state_dict"].items()
          if not k.startswith(("_vocoder.", "_squim_model.", "_scoreq_onnx."))}
    model.load_state_dict(sd)
    model.to(device).eval()
    print(f"Checkpoint carregat: pas {ckpt.get('global_step', '?')}, epoch {ckpt.get('epoch', '?')}")
    return model, hp, sd


def exportar(hp, sd, carpeta):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    cfg = {k: hp[k] for k in CLAUSES_MODEL if k in hp}
    cfg["optimizer"] = None
    cfg["scheduler"] = None
    OmegaConf.save(OmegaConf.create(cfg), carpeta / "config.yaml")
    torch.save(sd, carpeta / "pytorch_model.bin")
    print(f"Model exportat a {carpeta}/ (config.yaml + pytorch_model.bin)")


@torch.inference_mode()
def a_ona(mel, vocoder, istft, device, denoise=True, strength=0.0025):
    if not denoise:
        audio, _ = vocoder.decode(mel)
        return audio.float().cpu().squeeze()
    # mateix "denoiser" que matxa_graphemes_alvocat_inference.py
    _, spec = vocoder.decode(mel)
    _, spec_bias = vocoder.decode(torch.zeros_like(mel))
    spec = torch.view_as_real(spec)
    mag = torch.sqrt(spec.pow(2).sum(-1))
    mag_bias = torch.sqrt(torch.view_as_real(spec_bias).pow(2).sum(-1))
    mag = torch.clamp(mag - mag_bias * strength, 0.0)
    angle = torch.atan2(spec[..., -1], spec[..., 0])
    spec = torch.complex(mag * torch.cos(angle), mag * torch.sin(angle))
    return istft(spec).float().cpu().squeeze()


@torch.inference_mode()
def sintetitzar(model, vocoder, istft, text, spk, device, args):
    x = torch.tensor(intersperse(text_to_sequence(text, ["basic_cleaners"]), 0),
                     dtype=torch.long, device=device)[None]
    x_len = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
    spks = torch.tensor([spk], dtype=torch.long, device=device)
    out = model.synthesise(x, x_len, n_timesteps=args.steps, temperature=args.temperature,
                           spks=spks, length_scale=args.length_scale,
                           sway_sampling_coef=args.sway_sampling_coef)
    return a_ona(out["mel"], vocoder, istft, device, denoise=not args.sense_denoiser)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="fitxer .ckpt (p. ex. .../checkpoints/last.ckpt)")
    ap.add_argument("--text", default="Bon dia, això és una prova de síntesi de veu.")
    ap.add_argument("--fitxer_text", help="fitxer amb una frase per línia")
    ap.add_argument("--speaker_id", type=int, default=15)
    ap.add_argument("--sortida", default="proves_joan")
    ap.add_argument("--vocoder", default="projecte-aina/alvocat-vocos-22khz")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--length_scale", type=float, default=0.9, help="<1 més ràpid, >1 més lent")
    ap.add_argument("--steps", type=int, default=20, help="passos del decoder (flow matching)")
    ap.add_argument("--sway_sampling_coef", type=float, default=-1.0)
    ap.add_argument("--sense_denoiser", action="store_true")
    ap.add_argument("--exporta", help="carpeta on desar config.yaml + pytorch_model.bin")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, hp, sd = carregar_ckpt(args.ckpt, device)
    if args.exporta:
        exportar(hp, sd, args.exporta)

    vocoder = Vocos.from_pretrained(args.vocoder, device=device).to(device).eval()
    istft = ISTFT(n_fft=1024, hop_length=256, win_length=1024, padding="same").to(device)

    if args.fitxer_text:
        with open(args.fitxer_text, encoding="utf-8") as f:
            frases = [l.strip() for l in f if l.strip()]
    else:
        frases = [args.text]

    os.makedirs(args.sortida, exist_ok=True)
    for i, frase in enumerate(frases, 1):
        audio = sintetitzar(model, vocoder, istft, frase, args.speaker_id, device, args)
        nom = os.path.join(args.sortida, f"spk{args.speaker_id}_{i:03d}.wav")
        sf.write(nom, audio.numpy(), SR, subtype="PCM_16")
        print(f"[{i}/{len(frases)}] {nom}  ←  {frase}")


if __name__ == "__main__":
    main()
