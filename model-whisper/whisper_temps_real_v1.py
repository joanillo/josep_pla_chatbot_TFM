#!/usr/bin/env python3
"""
Transcripció en català en temps real des del micròfon, amb faster-whisper.

- Mentre parles, la línia actual es va actualitzant (text provisional).
- Quan fas una pausa, la frase es tanca, es reescriu amb més precisió i queda fixada.

Ús:
    python whisper_temps_real.py                       # model turbo, català
    python whisper_temps_real.py --model ./whisper-ca-ct2 --out transcripcio.txt
    python -m sounddevice                              # per veure els micròfons disponibles
"""
import argparse
import queue
import shutil
import sys
import time

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

SR = 16000  # Whisper treballa a 16 kHz


def parse_args():
    p = argparse.ArgumentParser(description="Transcripció en català en temps real")
    p.add_argument("--model", default="large-v3-turbo",
                   help="nom del model o carpeta d'un model convertit a CTranslate2 (per defecte: large-v3-turbo)")
    p.add_argument("--language", default="ca")
    p.add_argument("--mic", type=int, default=None,
                   help="índex del micròfon (llista'ls amb: python -m sounddevice)")
    p.add_argument("--mic-rate", type=int, default=None,
                   help="freqüència de mostreig del micròfon (per defecte, la seva nativa)")
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--step", type=float, default=0.8,
                   help="cada quants segons s'actualitza el text provisional")
    p.add_argument("--silence", type=float, default=0.7,
                   help="segons de silenci que tanquen una frase")
    p.add_argument("--max-seg", type=float, default=20.0,
                   help="durada màxima d'un fragment abans de tallar-lo igualment")
    p.add_argument("--out", default=None, help="fitxer on anar desant les frases finals")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"Carregant el model {args.model}...", file=sys.stderr)
    model = WhisperModel(args.model, device="cuda", compute_type=args.compute_type)

    def transcribe(audio, prompt, final):
        segments, _ = model.transcribe(
            audio,
            language=args.language,
            task="transcribe",
            beam_size=5 if final else 1,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=prompt or None,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    # Escalfament: la primera inferència a la GPU sempre és lenta
    transcribe(np.zeros(SR, dtype=np.float32), None, final=False)

    vad_opts = VadOptions(min_silence_duration_ms=300, speech_pad_ms=150)
    q: "queue.Queue[np.ndarray]" = queue.Queue()

    # El micròfon grava a la seva freqüència i amb els canals que suporti;
    # aquí ho passem a mono i a 16 kHz, que és el que necessita Whisper.
    dev_info = sd.query_devices(args.mic, "input")
    mic_rate = int(args.mic_rate or dev_info["default_samplerate"])
    mic_channels = min(2, int(dev_info["max_input_channels"])) or 1
    print(f"Micròfon: {dev_info['name']} ({mic_rate} Hz, {mic_channels} canal/s)", file=sys.stderr)

    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(SR, mic_rate)
        up, down = SR // g, mic_rate // g

        def to_16k(x):
            return resample_poly(x, up, down).astype(np.float32)
    except ImportError:
        def to_16k(x):
            n_out = int(round(len(x) * SR / mic_rate))
            return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)

    def on_audio(indata, frames, time_info, status):
        if status:
            print(f"\n[àudio] {status}", file=sys.stderr)
        mono = indata.mean(axis=1)
        q.put(mono if mic_rate == SR else to_16k(mono))

    out_file = open(args.out, "a", encoding="utf-8") if args.out else None
    buffer = np.zeros(0, dtype=np.float32)
    context = ""          # última frase final, ajuda a mantenir la coherència
    last_run = 0.0

    def show_partial(text):
        width = shutil.get_terminal_size().columns - 4
        if len(text) > width:
            text = "…" + text[-(width - 1):]
        sys.stdout.write("\r\033[K\033[2m" + text + "\033[0m")
        sys.stdout.flush()

    def emit_final(text):
        sys.stdout.write("\r\033[K" + text + "\n")
        sys.stdout.flush()
        if out_file:
            out_file.write(text + "\n")
            out_file.flush()

    stream = sd.InputStream(samplerate=mic_rate, channels=mic_channels, dtype="float32",
                            blocksize=int(mic_rate * 0.1), device=args.mic, callback=on_audio)

    print("Escoltant... (Ctrl+C per aturar)\n", file=sys.stderr)
    try:
        with stream:
            while True:
                buffer = np.concatenate([buffer, q.get()])
                while not q.empty():
                    buffer = np.concatenate([buffer, q.get_nowait()])

                if time.monotonic() - last_run < args.step or len(buffer) < SR * 0.5:
                    continue
                last_run = time.monotonic()

                speech = get_speech_timestamps(buffer, vad_opts, sampling_rate=SR)
                if not speech:
                    # Silenci: guardem només l'últim mig segon per no perdre l'inici de la propera frase
                    buffer = buffer[-int(SR * 0.5):]
                    continue

                last_end = speech[-1]["end"]
                trailing_silence = (len(buffer) - last_end) / SR

                if trailing_silence >= args.silence or len(buffer) >= SR * args.max_seg:
                    cut = min(len(buffer), last_end + int(SR * 0.2))
                    text = transcribe(buffer[:cut], context, final=True)
                    if text:
                        emit_final(text)
                        context = text
                    buffer = buffer[cut:]
                else:
                    show_partial(transcribe(buffer, context, final=False))
    except KeyboardInterrupt:
        if len(buffer) > SR * 0.5 and get_speech_timestamps(buffer, vad_opts, sampling_rate=SR):
            text = transcribe(buffer, context, final=True)
            if text:
                emit_final(text)
        print("\nAturat.", file=sys.stderr)
    finally:
        if out_file:
            out_file.close()


if __name__ == "__main__":
    main()
