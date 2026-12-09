#!/usr/bin/env python3
"""
Transcripció en català en temps real amb faster-whisper.

- Mentre parles, la línia actual es va actualitzant (text provisional).
- Quan fas una pausa, la frase es tanca, es reescriu amb més precisió i queda fixada.

Dues maneres d'entrar-hi l'àudio:

1) Micròfon connectat al servidor:
       python whisper_temps_real.py --mic 6
       python -m sounddevice              # per veure els micròfons disponibles

2) Micròfon del portàtil, enviant l'àudio per SSH (--stdin).
   L'àudio ha d'arribar en brut: 16 kHz, mono, enters de 16 bits (s16le).
   Exemple des d'un portàtil Linux:
       arecord -q -f S16_LE -r 16000 -c 1 -t raw | \
         ssh -T servidor 'cd ~/model-whisper && source whisper-env/bin/activate && python -u whisper_temps_real.py --stdin'
"""
import argparse
import queue
import shutil
import sys
import threading
import time

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

SR = 16000  # Whisper treballa a 16 kHz
BLOCK = int(SR * 0.1)  # blocs de 0,1 s


def parse_args():
    p = argparse.ArgumentParser(description="Transcripció en català en temps real")
    p.add_argument("--model", default="large-v3-turbo",
                   help="nom del model o carpeta d'un model convertit a CTranslate2 (per defecte: large-v3-turbo)")
    p.add_argument("--language", default="ca")
    p.add_argument("--stdin", action="store_true",
                   help="llegeix l'àudio de l'entrada estàndard (s16le, 16 kHz, mono) en lloc del micròfon")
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


def start_stdin_source(q):
    """Fil que llegeix àudio s16le de stdin i el posa a la cua. Envia None en acabar."""
    def reader():
        raw = sys.stdin.buffer
        leftover = b""
        while True:
            chunk = raw.read1(BLOCK * 2) if hasattr(raw, "read1") else raw.read(BLOCK * 2)
            if not chunk:
                break
            chunk = leftover + chunk
            n = len(chunk) - (len(chunk) % 2)
            leftover = chunk[n:]
            if n:
                q.put(np.frombuffer(chunk[:n], dtype="<i2").astype(np.float32) / 32768.0)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    print("Llegint l'àudio de l'entrada estàndard (s16le, 16 kHz, mono)", file=sys.stderr)
    return None  # no hi ha cap stream a obrir


def start_mic_source(q, args):
    """Obre el micròfon local; grava a la seva freqüència i ho converteix a 16 kHz mono."""
    import sounddevice as sd

    dev_info = sd.query_devices(args.mic, "input")
    mic_rate = int(args.mic_rate or dev_info["default_samplerate"])
    mic_channels = min(2, int(dev_info["max_input_channels"])) or 1
    print(f"Micròfon: {dev_info['name']} ({mic_rate} Hz, {mic_channels} canal/s)", file=sys.stderr)

    try:
        from math import gcd
        from scipy.signal import resample_poly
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

    return sd.InputStream(samplerate=mic_rate, channels=mic_channels, dtype="float32",
                          blocksize=int(mic_rate * 0.1), device=args.mic, callback=on_audio)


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
    q: "queue.Queue[np.ndarray | None]" = queue.Queue()

    out_file = open(args.out, "a", encoding="utf-8") if args.out else None
    buffer = np.zeros(0, dtype=np.float32)
    context = ""          # última frase final, ajuda a mantenir la coherència
    last_run = 0.0

    def show_partial(text):
        width = max(20, shutil.get_terminal_size().columns - 4)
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

    def flush_remaining():
        if len(buffer) > SR * 0.5 and get_speech_timestamps(buffer, vad_opts, sampling_rate=SR):
            text = transcribe(buffer, context, final=True)
            if text:
                emit_final(text)

    stream = start_stdin_source(q) if args.stdin else start_mic_source(q, args)

    print("Escoltant... (Ctrl+C per aturar)\n", file=sys.stderr)
    try:
        if stream is not None:
            stream.start()
        ended = False
        while not ended:
            blocks = [q.get()]
            while not q.empty():
                blocks.append(q.get_nowait())
            if blocks[-1] is None:
                ended = True
            blocks = [b for b in blocks if b is not None]
            if blocks:
                buffer = np.concatenate([buffer] + blocks)
            if ended:
                break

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
        flush_remaining()
    except KeyboardInterrupt:
        flush_remaining()
    finally:
        if stream is not None:
            stream.stop()
            stream.close()
        if out_file:
            out_file.close()
        print("\nAturat.", file=sys.stderr)


if __name__ == "__main__":
    main()
