#!/usr/bin/env python3
"""
Gravador de frases per al corpus de veu (Matxa-TTS fine-tuning).

Llegeix guio_gravacio_joan.txt (format: joan_0001<TAB>frase) i, per a cada frase:
  - la mostra per pantalla i comença a gravar automàticament
  - s : desa la gravació (wav mono, 22050 Hz, 16 bits) i passa a la següent
  - r : descarta la presa i torna a començar la mateixa frase
  - e : atura i escolta la presa actual (després: s per desar, r per repetir)
  - a : torna a la frase anterior (per tornar-la a gravar)
  - q : surt (la presa en curs no es desa)

Si ja hi ha fitxers gravats, continua a partir del primer que falti.

Dependències:  pip install sounddevice soundfile numpy scipy
(a Linux potser cal també:  sudo apt install libportaudio2)
"""
import argparse
import os
import select
import sys
import termios
import time
import tty

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

SR = 22050
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- utilitats
def llegir_guio(path):
    frases = []
    with open(path, encoding="utf-8") as f:
        for n, linia in enumerate(f, 1):
            linia = linia.rstrip("\n")
            if not linia.strip():
                continue
            if "\t" not in linia:
                sys.exit(f"Línia {n} del guió sense tabulador: {linia!r}")
            nom, text = linia.split("\t", 1)
            frases.append((nom.strip(), text.strip()))
    return frases


def dbfs(x):
    return 20 * np.log10(max(float(x), 1e-9))


def retallar(audio, sr, tall_final=0.15, marge=0.15, llindar_rel_db=-35.0, llindar_min_db=-55.0):
    """Treu el soroll de la tecla del final i els silencis dels extrems."""
    audio = audio[: max(0, len(audio) - int(tall_final * sr))]
    if len(audio) == 0:
        return audio
    fin = int(0.010 * sr)  # finestres de 10 ms
    n = len(audio) // fin
    if n == 0:
        return audio
    rms = np.sqrt(np.mean(audio[: n * fin].reshape(n, fin) ** 2, axis=1) + 1e-12)
    llindar = max(rms.max() * 10 ** (llindar_rel_db / 20), 10 ** (llindar_min_db / 20))
    actius = np.where(rms > llindar)[0]
    if len(actius) == 0:
        return audio
    ini = max(0, actius[0] * fin - int(marge * sr))
    fi = min(len(audio), (actius[-1] + 1) * fin + int(marge * sr))
    return audio[ini:fi]


class Teclat:
    """Llegeix tecles sense haver de prémer Enter (Linux/macOS)."""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *a):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def tecla(self, timeout=0.1):
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        return sys.stdin.read(1).lower() if r else None

    def esperar(self, valides):
        while True:
            t = self.tecla(0.2)
            if t in valides:
                return t


# ---------------------------------------------------------------- gravació
class Gravador:
    def __init__(self, device=None):
        self.device = device
        self.sr_dev = self._triar_sr()
        self.blocs = []

    def _triar_sr(self):
        for sr in (SR, 48000, 44100):
            try:
                sd.check_input_settings(device=self.device, channels=1, samplerate=sr, dtype="float32")
                return sr
            except Exception:
                continue
        sys.exit("El micròfon no accepta ni 22050, ni 48000, ni 44100 Hz.")

    def _cb(self, indata, frames, t, status):
        self.blocs.append(indata[:, 0].copy())

    def començar(self):
        self.blocs = []
        self.stream = sd.InputStream(device=self.device, channels=1, samplerate=self.sr_dev,
                                     dtype="float32", callback=self._cb)
        self.stream.start()

    def aturar(self):
        self.stream.stop()
        self.stream.close()
        audio = np.concatenate(self.blocs) if self.blocs else np.zeros(0, dtype=np.float32)
        if self.sr_dev != SR:
            g = np.gcd(SR, self.sr_dev)
            audio = resample_poly(audio, SR // g, self.sr_dev // g).astype(np.float32)
        return audio

    def estat(self):
        n = sum(len(b) for b in self.blocs)
        recent = self.blocs[-5:] if self.blocs else []
        pic = max((np.abs(b).max() for b in recent), default=0.0)
        return n / self.sr_dev, pic


# ---------------------------------------------------------------- pantalla
def pantalla(i, total, nom, text, avis=""):
    sys.stdout.write("\033[2J\033[H")
    print(f"  Frase {i + 1} de {total}    [{nom}.wav]\n")
    print("  " + "─" * 70)
    print(f"\n      {text}\n")
    print("  " + "─" * 70)
    print("\n  s = desar i següent   r = repetir   e = escoltar   a = anterior   q = sortir\n")
    if avis:
        print(f"  {avis}\n")
    sys.stdout.flush()


def barra(durada, pic):
    db = dbfs(pic)
    n = int(np.clip((db + 60) / 60, 0, 1) * 30)
    sat = "  ⚠ SATURACIÓ!" if pic >= 0.99 else ""
    sys.stdout.write(f"\r  ● REC {durada:5.1f} s  [{'█' * n}{' ' * (30 - n)}] {db:6.1f} dBFS{sat}   ")
    sys.stdout.flush()


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description="Gravador de frases per a corpus TTS")
    ap.add_argument("--guio", default=os.path.join(SCRIPT_DIR, "guio_gravacio_joan.txt"))
    ap.add_argument("--sortida", default=os.path.join(SCRIPT_DIR, "wav"), help="carpeta dels wav")
    ap.add_argument("--inici", type=int, default=None, help="número de frase on començar (1 = joan_0001)")
    ap.add_argument("--device", default=None, help="micròfon (número o nom; vegeu --llista)")
    ap.add_argument("--llista", action="store_true", help="mostra els dispositius d'àudio i surt")
    ap.add_argument("--sense-retall", action="store_true", help="no retallis silencis ni la tecla final")
    args = ap.parse_args()

    if args.llista:
        print(sd.query_devices())
        return
    device = int(args.device) if args.device and args.device.isdigit() else args.device

    frases = llegir_guio(args.guio)
    os.makedirs(args.sortida, exist_ok=True)
    ruta = lambda k: os.path.join(args.sortida, frases[k][0] + ".wav")

    if args.inici:
        i = args.inici - 1
    else:  # continua pel primer fitxer que falti
        i = next((k for k in range(len(frases)) if not os.path.exists(ruta(k))), len(frases))
    if i >= len(frases):
        print("Totes les frases ja estan gravades. Fes servir --inici N per tornar-ne a gravar alguna.")
        return

    grav = Gravador(device)
    avis = ""
    with Teclat() as kb:
        while 0 <= i < len(frases):
            nom, text = frases[i]
            if os.path.exists(ruta(i)) and not avis:
                avis = "(aquesta frase ja estava gravada; si la deses, se sobreescriurà)"
            pantalla(i, len(frases), nom, text, avis)
            avis = ""
            time.sleep(0.25)  # petita pausa perquè no es gravi la tecla anterior
            grav.començar()
            accio, saturat = None, False
            while accio is None:
                durada, pic = grav.estat()
                saturat |= pic >= 0.99
                barra(durada, pic)
                t = kb.tecla(0.1)
                if t in ("s", "r", "e", "a", "q"):
                    accio = t
            audio = grav.aturar()
            if not args.sense_retall:
                audio = retallar(audio, SR)

            if accio == "e":
                print(f"\n\n  ▶ Escoltant ({len(audio) / SR:.1f} s)...")
                sd.play(audio, SR)
                sd.wait()
                print("  s = desar   r = repetir   q = sortir")
                accio = kb.esperar({"s", "r", "q"})

            if accio == "q":
                break
            if accio == "r":
                avis = "↻ Presa descartada, torna-ho a provar."
                continue
            if accio == "a":
                i = max(0, i - 1)
                continue

            # accio == "s"
            if len(audio) < 0.5 * SR:
                avis = "⚠ La gravació era massa curta o en silenci; no s'ha desat. Torna-ho a provar."
                continue
            if saturat:
                print("\n\n  ⚠ La gravació ha saturat. s = desar igualment   r = repetir")
                if kb.esperar({"s", "r"}) == "r":
                    avis = "↻ Presa descartada (saturació)."
                    continue
            tmp = ruta(i) + ".tmp"
            sf.write(tmp, audio, SR, subtype="PCM_16", format="WAV")
            os.replace(tmp, ruta(i))
            avis = f"✔ Desat {nom}.wav ({len(audio) / SR:.1f} s)"
            i += 1

    sys.stdout.write("\033[2J\033[H")
    fetes = sum(os.path.exists(ruta(k)) for k in range(len(frases)))
    print(f"Gravades {fetes} de {len(frases)} frases a {args.sortida}")


if __name__ == "__main__":
    main()
