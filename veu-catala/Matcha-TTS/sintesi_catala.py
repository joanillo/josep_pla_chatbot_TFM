#!/usr/bin/env python3
"""
Síntesi de veu en català amb Matxa (Matcha-TTS v2) + AlVoCat (Vocos) — v3 interactiva.

Carrega els models UNA sola vegada i després va llegint frases del terminal.
Cada frase es reprodueix directament (PCM per stdin a `aplay`), sense fitxers.

Models per defecte:
    Matxa:   BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes
    Vocoder: projecte-aina/alvocat-vocos-22khz
(es poden canviar amb --matxa_model i --vocoder_model)

Ús:
    python sintesi_catala_v3.py --speaker_id 6

També accepta text per un pipe (una frase per línia):
    cat frases.txt | python sintesi_catala_v3.py

Ordres dins del bucle (escriu /help):
    /speaker N        canvia de parlant
    /speed X          length_scale (més gran = més lent)
    /temperature X    temperatura
    /steps N          passos de flow-matching
    /denoiser         activa/desactiva el denoiser
    /save [folder]    activa/desactiva desar wavs
    /repeat           torna a reproduir l'última frase
    /status           mostra la configuració actual
    /quit             surt (també Ctrl+D)
Ctrl+C atura la reproducció en curs i torna al prompt.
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

try:
    import readline  # noqa: F401  (historial i edició de línia amb fletxes)
except ImportError:
    pass

from vocos import Vocos
from vocos.spectral_ops import ISTFT

from matcha.models.matcha_tts import MatchaTTS
from matcha.text import sequence_to_text, text_to_sequence
from matcha.utils.utils import intersperse

DEFAULT_MATXA_MODEL = "BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes"
DEFAULT_VOCODER_MODEL = "projecte-aina/alvocat-vocos-22khz"

SAMPLE_RATE = 22050
CLEANER = "basic_cleaners"
DENOISE_STRENGTH = 0.0025


class Sintetitzador:
    def __init__(self, matxa_model, vocoder_model, token_hf=None, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t0 = dt.datetime.now()

        self.model = MatchaTTS.from_pretrained(matxa_model, token_hf=token_hf, device=self.device).to(self.device)
        self.model.eval()
        self.vocoder = Vocos.from_pretrained(vocoder_model, device=self.device).to(self.device)
        self.vocoder.eval()
        self.istft = ISTFT(n_fft=1024, hop_length=256, win_length=1024, padding="same").to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        secs = (dt.datetime.now() - t0).total_seconds()
        print(f"Models carregats en {secs:.1f} s ({n_params:,} paràmetres, {self.device}).")

    @torch.inference_mode()
    def _process_text(self, text):
        x = torch.tensor(intersperse(text_to_sequence(text, [CLEANER]), 0),
                         dtype=torch.long, device=self.device)[None]
        x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=self.device)
        return x, x_lengths

    @torch.inference_mode()
    def _vocode(self, mel, denoise):
        if not denoise:
            audio, _ = self.vocoder.decode(mel)
            return audio.cpu().squeeze()

        _, spectrogram = self.vocoder.decode(mel)
        _, spectrogram_bias = self.vocoder.decode(torch.zeros_like(mel))

        spec = torch.view_as_real(spectrogram)
        mag_spec = torch.sqrt(spec.pow(2).sum(-1))
        mag_bias = torch.sqrt(torch.view_as_real(spectrogram_bias).pow(2).sum(-1))

        mag_denoised = torch.clamp(mag_spec - mag_bias * DENOISE_STRENGTH, 0.0)
        angle = torch.atan2(spec[..., -1], spec[..., 0])
        spectrogram = torch.complex(mag_denoised * torch.cos(angle), mag_denoised * torch.sin(angle))
        return self.istft(spectrogram).cpu().squeeze()

    @torch.inference_mode()
    def sintetitza(self, text, cfg):
        """Retorna (waveform numpy float32, mel, rtf_total)."""
        x, x_lengths = self._process_text(text)
        spks = (torch.tensor([cfg['speaker_id']], device=self.device, dtype=torch.long)
                if cfg['speaker_id'] >= 0 else None)
        t0 = dt.datetime.now()
        out = self.model.synthesise(
            x, x_lengths,
            n_timesteps=cfg['steps'],
            temperature=cfg['temperature'],
            spks=spks,
            length_scale=cfg['speed'],
            sway_sampling_coef=cfg['sway_sampling_coef'],
        )
        wav = self._vocode(out['mel'], cfg['denoiser']).numpy().astype(np.float32)
        secs = (dt.datetime.now() - t0).total_seconds()
        rtf = secs * SAMPLE_RATE / max(len(wav), 1)
        return wav, out['mel'], rtf


def to_pcm16(wav) -> bytes:
    return (np.clip(wav, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()


def play(wav, alsa_device=None):
    cmd = ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(SAMPLE_RATE)]
    if alsa_device:
        cmd += ["-D", alsa_device]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        proc.communicate(to_pcm16(wav))
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        print("\n(reproducció aturada)")
    except BrokenPipeError:
        pass


def save(wav, mel, folder, idx):
    import soundfile as sf
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"synth_{idx:03d}.wav"
    sf.write(path, wav, SAMPLE_RATE, 'PCM_24')
    np.save(folder / f"synth_{idx:03d}", mel.cpu().numpy())
    print(f"  desat: {path}")


HELP = """Ordres:
  /speaker N       canvia de parlant (ara: {speaker_id})
  /speed X         length_scale, més gran = més lent (ara: {speed})
  /temperature X   temperatura (ara: {temperature})
  /steps N         passos de flow-matching (ara: {steps})
  /denoiser        activa/desactiva el denoiser (ara: {denoiser})
  /save [folder]   activa/desactiva desar wavs (ara: {output_path})
  /repeat          torna a reproduir l'última frase
  /status          mostra la configuració
  /quit            surt (també Ctrl+D)
Qualsevol altra línia es sintetitza. Ctrl+C atura la reproducció."""


def handle_command(line, cfg, state):
    """Processa una ordre /... Retorna False si cal sortir."""
    parts = line[1:].split(maxsplit=1)
    if not parts:
        return True
    cmd, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else None)

    def need(conv, key):
        if arg is None:
            print(f"Cal un valor. Ara: {cfg[key]}")
            return
        try:
            cfg[key] = conv(arg)
            print(f"{key} = {cfg[key]}")
        except ValueError:
            print(f"Valor no vàlid: {arg}")

    if cmd in ("quit", "exit", "q"):
        return False
    elif cmd in ("help", "h", "?"):
        print(HELP.format(**cfg))
    elif cmd in ("speaker", "spk"):
        need(int, 'speaker_id')
    elif cmd in ("speed", "s"):
        need(float, 'speed')
    elif cmd in ("temperature", "temp", "t"):
        need(float, 'temperature')
    elif cmd == "steps":
        need(int, 'steps')
    elif cmd == "denoiser":
        cfg['denoiser'] = not cfg['denoiser']
        print(f"denoiser = {cfg['denoiser']}")
    elif cmd == "save":
        if arg:
            cfg['output_path'] = arg
        elif cfg['output_path']:
            cfg['output_path'] = None
        else:
            cfg['output_path'] = os.getcwd()
        print(f"desar a: {cfg['output_path'] or '(desactivat)'}")
    elif cmd in ("repeat", "r"):
        if state.get('last_wav') is None:
            print("Encara no hi ha cap frase.")
        else:
            play(state['last_wav'], cfg['alsa_device'])
    elif cmd == "status":
        for k, v in cfg.items():
            print(f"  {k}: {v}")
    else:
        print(f"Ordre desconeguda: /{cmd}  (escriu /help)")
    return True


def main():
    parser = argparse.ArgumentParser(description="Síntesi de veu en català interactiva (Matxa + AlVoCat)")
    parser.add_argument('--matxa_model', type=str, default=DEFAULT_MATXA_MODEL,
                        help=f"Model Matxa (per defecte: {DEFAULT_MATXA_MODEL})")
    parser.add_argument('--vocoder_model', type=str, default=DEFAULT_VOCODER_MODEL,
                        help=f"Vocoder (per defecte: {DEFAULT_VOCODER_MODEL})")
    parser.add_argument('--output_path', type=str, default=None, help="Opcional: carpeta on desar els wavs")
    parser.add_argument('--token_hf', type=str, default=None, help='Token per a repos privats de HF')
    parser.add_argument('--text_input', type=str, default=None,
                        help="Opcional: primera frase a sintetitzar en arrencar")
    parser.add_argument('--temperature', type=float, default=0.70)
    parser.add_argument('--length_scale', type=float, default=0.9, help='Velocitat (més gran = més lent)')
    parser.add_argument('--speaker_id', type=int, default=2)
    parser.add_argument('--sway_sampling_coef', type=float, default=-1.0)
    parser.add_argument('--num_timesteps_cfm', type=int, default=20)
    parser.add_argument('--denoiser', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--no-play', dest='play', action='store_false', help="No reprodueixis l'àudio")
    parser.add_argument('--alsa_device', type=str, default=None, help="p. ex. 'plughw:1,0'")
    parser.add_argument('--no-warmup', dest='warmup', action='store_false',
                        help="No facis la síntesi d'escalfament en arrencar")
    args = parser.parse_args()

    if args.play and shutil.which("aplay") is None:
        sys.exit("No s'ha trobat 'aplay' (instal·la alsa-utils) o fes servir --no-play amb --output_path.")
    if not args.play and not args.output_path:
        parser.error("Amb --no-play cal indicar --output_path.")

    cfg = {
        'speaker_id': args.speaker_id,
        'speed': args.length_scale,
        'temperature': args.temperature,
        'steps': args.num_timesteps_cfm,
        'sway_sampling_coef': args.sway_sampling_coef,
        'denoiser': args.denoiser,
        'output_path': args.output_path,
        'play': args.play,
        'alsa_device': args.alsa_device,
    }
    state = {'last_wav': None, 'idx': 0}

    synth = Sintetitzador(args.matxa_model, args.vocoder_model, args.token_hf)

    # Escalfament: la primera inferència (sobretot a GPU) és més lenta
    if args.warmup:
        synth.sintetitza("Hola.", cfg)

    interactive = sys.stdin.isatty()

    def do_text(text):
        try:
            wav, mel, rtf = synth.sintetitza(text, cfg)
        except Exception as e:  # p. ex. caràcters que el cleaner no accepta
            print(f"Error en sintetitzar: {e}")
            return
        state['last_wav'] = wav
        state['idx'] += 1
        print(f"  [{len(wav) / SAMPLE_RATE:.1f} s d'àudio, RTF {rtf:.3f}, parlant {cfg['speaker_id']}]")
        if cfg['output_path']:
            save(wav, mel, os.path.join(cfg['output_path'], f"spk_{cfg['speaker_id']}"), state['idx'])
        if cfg['play']:
            play(wav, cfg['alsa_device'])

    if args.text_input:
        do_text(args.text_input)

    if interactive:
        print("Escriu una frase i prem Enter. /ajuda per veure les ordres, Ctrl+D per sortir.")

    while True:
        try:
            line = input("🗣  " if interactive else "")
        except EOFError:
            if interactive:
                print()
            break
        except KeyboardInterrupt:
            print()
            continue

        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            if not handle_command(line, cfg, state):
                break
            continue
        if not interactive:
            print(line)
        try:
            do_text(line)
        except KeyboardInterrupt:
            print("\n(interromput)")

    if interactive:
        print("Adéu!")


if __name__ == "__main__":
    main()
