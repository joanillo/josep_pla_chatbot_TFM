#!/usr/bin/env python3
"""
Síntesi de veu en català amb Matxa (Matcha-TTS v2) + AlVoCat (Vocos).

Per defecte reprodueix l'àudio directament (enviant PCM a `aplay` per stdin),
sense escriure cap fitxer al disc. Si s'indica --output_path, també desa el wav
i el mel.

Exemple:
    python sintesi_catala.py \
        BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes \
        projecte-aina/alvocat-vocos-22khz \
        --text_input "Bon dia, això és una prova de síntesi de veu en català" \
        --speaker_id 6
"""
import sys

sys.path.append('..')
import os
import shutil
import subprocess
import datetime as dt
from pathlib import Path

import numpy as np
import torch
import argparse

# Vocos imports
from vocos import Vocos
from vocos.spectral_ops import ISTFT

# Matcha imports
from matcha.models.matcha_tts import MatchaTTS
from matcha.text import sequence_to_text, text_to_sequence
from matcha.utils.utils import intersperse

SAMPLE_RATE = 22050


def load_model_from_hf(matcha_hf, token_hf, device):
    return MatchaTTS.from_pretrained(matcha_hf, token_hf=token_hf, device=device)


count_params = lambda x: f"{sum(p.numel() for p in x.parameters()):,}"


def load_vocos_vocoder_from_hf(vocos_hf, device):
    return Vocos.from_pretrained(vocos_hf, device=device)


@torch.inference_mode()
def process_text(text: str, cleaner: str):
    x = torch.tensor(intersperse(text_to_sequence(text, [cleaner]), 0),
                     dtype=torch.long, device=device)[None]
    x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
    x_phones = sequence_to_text(x.squeeze(0).tolist())
    return {
        'x_orig': text,
        'x': x,
        'x_lengths': x_lengths,
        'x_phones': x_phones
    }


@torch.inference_mode()
def synthesise(text, spks, n_timesteps, temperature, length_scale, sway_samp_coef, cleaner):
    text_processed = process_text(text, cleaner)
    start_t = dt.datetime.now()
    output = model.synthesise(
        text_processed['x'],
        text_processed['x_lengths'],
        n_timesteps=n_timesteps,
        temperature=temperature,
        spks=spks,
        length_scale=length_scale,
        sway_sampling_coef=sway_samp_coef
    )
    output.update({'start_t': start_t, **text_processed})
    return output


@torch.inference_mode()
def to_vocos_waveform(mel, vocoder):
    """Converteix l'espectrograma mel en forma d'ona amb Vocos."""
    if denoise:
        _, spectrogram = vocoder.decode(mel)
        # Biaix del vocoder (mel tot a zeros)
        _, spectrogram_bias = vocoder.decode(torch.zeros_like(mel))

        spec = torch.view_as_real(spectrogram)
        mag_spec = torch.sqrt(spec.pow(2).sum(-1))

        spec_bias = torch.view_as_real(spectrogram_bias)
        mag_spec_bias = torch.sqrt(spec_bias.pow(2).sum(-1))

        strength = 0.0025
        mag_spec_denoised = torch.clamp(mag_spec - mag_spec_bias * strength, 0.0)

        angle = torch.atan2(spec[..., -1], spec[..., 0])
        spectrogram = torch.complex(mag_spec_denoised * torch.cos(angle),
                                    mag_spec_denoised * torch.sin(angle))
        audio = istft(spectrogram)
    else:
        audio, _ = vocoder.decode(mel)

    return audio.cpu().squeeze()


def to_pcm16(waveform) -> bytes:
    """Float [-1, 1] -> bytes PCM 16 bits little-endian."""
    wav = np.asarray(waveform, dtype=np.float32)
    wav = np.clip(wav, -1.0, 1.0)
    return (wav * 32767.0).astype('<i2').tobytes()


def play(waveform, alsa_device=None):
    """Reprodueix l'àudio enviant-lo per stdin a aplay (sense fitxers temporals)."""
    if shutil.which("aplay") is None:
        print("No s'ha trobat 'aplay' (paquet alsa-utils).", file=sys.stderr)
        return
    cmd = ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(SAMPLE_RATE)]
    if alsa_device:
        cmd += ["-D", alsa_device]
    subprocess.run(cmd, input=to_pcm16(waveform), check=False)


def save_to_folder(filename: str, output: dict, folder: str):
    import soundfile as sf
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    np.save(folder / f'{filename}', output['mel'].cpu().numpy())
    sf.write(folder / f'{filename}.wav', output['waveform'], SAMPLE_RATE, 'PCM_24')
    print(f"Desat a: {folder / f'{filename}.wav'}")


def tts(text, spk_id, n_timesteps=10, length_scale=1.0, temperature=0.70,
        sway_samp_coef=-1.0, output_path=None, cleaner="basic_cleaners",
        do_play=True, alsa_device=None, verbose=True):
    n_spk = torch.tensor([spk_id], device=device, dtype=torch.long) if spk_id >= 0 else None

    output = synthesise(text, n_spk, n_timesteps, temperature,
                        length_scale, sway_samp_coef, cleaner)
    output['waveform'] = to_vocos_waveform(output['mel'], vocos_vocoder)

    # Real Time Factor (inclou el vocoder)
    t = (dt.datetime.now() - output['start_t']).total_seconds()
    rtf_w = t * SAMPLE_RATE / output['waveform'].shape[-1]

    if verbose:
        print(f"{'*' * 53}")
        print(output['x_orig'])
        print(f"{'-' * 53}")
        print(f"RTF:\t\t{output['rtf']:.6f}")
        print(f"RTF Waveform:\t{rtf_w:.6f}")
        print(f"Passos ODE:\t{n_timesteps}")
        print(f"{'*' * 53}")

    if output_path:
        save_to_folder("synth", output, os.path.join(output_path, "spk_" + str(spk_id)))

    if do_play:
        play(output['waveform'].numpy(), alsa_device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Síntesi de veu en català (Matxa + AlVoCat)")
    parser.add_argument('matxa_model', type=str, help="Model Matxa (p. ex. BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes)")
    parser.add_argument('vocoder_model', type=str, help="Vocoder (p. ex. projecte-aina/alvocat-vocos-22khz)")
    parser.add_argument('--output_path', type=str, default=None,
                        help="Opcional: carpeta on desar el wav i el mel. Si no s'indica, no es desa res.")
    parser.add_argument('--token_hf', type=str, default=None, help='Token per a repos privats de HF.')
    parser.add_argument('--text_input', type=str, default="Això és una prova de síntesi de veu.",
                        help='Text a sintetitzar')
    parser.add_argument('--temperature', type=float, default=0.70, help='Temperatura')
    parser.add_argument('--length_scale', type=float, default=0.9, help='Velocitat de parla (més gran = més lent)')
    parser.add_argument('--speaker_id', type=int, default=2, help='ID del parlant')
    parser.add_argument('--sway_sampling_coef', type=float, default=-1.0, help='Coeficient de sway sampling del CFM')
    parser.add_argument('--num_timesteps_cfm', type=int, default=20, help='Passos de flow-matching')
    parser.add_argument('--denoiser', action=argparse.BooleanOptionalAction, default=True,
                        help='Activa/desactiva el denoiser (--no-denoiser per desactivar-lo)')
    parser.add_argument('--no-play', dest='play', action='store_false',
                        help="No reprodueixis l'àudio")
    parser.add_argument('--alsa_device', type=str, default=None,
                        help="Dispositiu ALSA per a aplay (p. ex. 'default', 'plughw:1,0')")
    args = parser.parse_args()

    if not args.play and not args.output_path:
        parser.error("Amb --no-play cal indicar --output_path (si no, no es faria res amb l'àudio).")

    cleaner = "basic_cleaners"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    denoise = args.denoiser
    istft = ISTFT(n_fft=1024, hop_length=256, win_length=1024, padding="same").to(device)

    model = load_model_from_hf(args.matxa_model, args.token_hf, device=device).to(device)
    model.eval()
    print(f"Model carregat! Paràmetres: {count_params(model)}")

    vocos_vocoder = load_vocos_vocoder_from_hf(args.vocoder_model, device=device).to(device)
    vocos_vocoder.eval()

    tts(args.text_input, spk_id=args.speaker_id, n_timesteps=args.num_timesteps_cfm,
        length_scale=args.length_scale, temperature=args.temperature,
        sway_samp_coef=args.sway_sampling_coef, output_path=args.output_path,
        cleaner=cleaner, do_play=args.play, alsa_device=args.alsa_device)
