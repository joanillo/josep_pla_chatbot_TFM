#!/usr/bin/env python3
"""
Conversa per veu amb el RAG de Josep Pla.

El micròfon queda sempre obert:
- Una pausa curta (--silence, 0,7 s) tanca una frase i la mostra.
- Una pausa llarga (--turn, 1,5 s) vol dir "he acabat la pregunta": totes les
  frases acumulades s'envien al RAG+LLM i se'n mostra la resposta.
- Després continua escoltant. Ctrl+C per sortir.

El RAG (rag_josep_pla.py) s'importa dins d'aquest mateix procés: Whisper, bge-m3,
Qdrant i el model d'Ollama es carreguen UN SOL COP en arrencar. Cada pregunta
només paga la cerca i la generació.

Cal que aquest Python tingui també les dependències del RAG:
    pip install qdrant-client sentence-transformers ollama

Ús:
    python conversa.py --mic 6
    python conversa.py --mic 6 --verbose
    python conversa.py --mic 6 --turn 2 --out conversa.txt
    python conversa.py --mic 6 --rag-model gemma3:12b --rag-mode mixt --rag-top 5
"""
import argparse
import os
import queue
import re
import shutil
import sys
import threading
import time

import numpy as np
# faster_whisper i el RAG s'importen dins de main(), després de silenciar els avisos

SR = 16000  # Whisper treballa a 16 kHz
BLOCK = int(SR * 0.1)

# Valors per defecte del RAG (abans eren dins de DEFAULT_RAG_CMD)
DEFAULT_RAG_DIR = os.path.dirname(os.path.abspath(__file__))  # la carpeta d'aquest script
DEFAULT_RAG_MODEL = "qwen3:8b"
DEFAULT_RAG_MODE = "1a_persona"
DEFAULT_RAG_TOP = 8

# Frases que Whisper s'inventa a vegades quan només sent soroll o silenci
HALLUCINATIONS = [
    r"amara\.org", r"subt[íi]tols", r"subtitulad", r"gr[àa]cies per (veure|mirar|escoltar)",
    r"^\W*(gr[àa]cies|m[ée]s)\W*$", r"^\W*$",
]


def parse_args():
    p = argparse.ArgumentParser(description="Conversa per veu amb el RAG")
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--language", default="ca")
    p.add_argument("--stdin", action="store_true",
                   help="llegeix l'àudio de l'entrada estàndard (s16le, 16 kHz, mono)")
    p.add_argument("--mic", type=int, default=None, help="índex del micròfon (python -m sounddevice)")
    p.add_argument("--mic-rate", type=int, default=None)
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--step", type=float, default=0.5,
                   help="cada quants segons s'analitza l'àudio")
    p.add_argument("--silence", type=float, default=0.7,
                   help="segons de silenci que tanquen una frase")
    p.add_argument("--turn", type=float, default=1.5,
                   help="segons de silenci que indiquen que la pregunta s'ha acabat")
    p.add_argument("--max-seg", type=float, default=20.0)
    p.add_argument("--rag-dir", default=DEFAULT_RAG_DIR,
                   help="carpeta on hi ha rag_josep_pla.py")
    p.add_argument("--rag-model", default=DEFAULT_RAG_MODEL, help="model d'Ollama")
    p.add_argument("--rag-mode", default=DEFAULT_RAG_MODE,
                   help="estricte, mixt o 1a_persona")
    p.add_argument("--rag-top", type=int, default=DEFAULT_RAG_TOP,
                   help="nombre de chunks a recuperar")
    p.add_argument("--pensa", action="store_true",
                   help="activa el raonament als models Qwen3 (més lent)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="mostra chunks, fonts, referències [n] i temps de cada resposta")
    p.add_argument("--out", default=None, help="fitxer on desar preguntes i respostes")
    return p.parse_args()


def is_hallucination(text):
    t = text.strip().lower()
    return any(re.search(p, t) for p in HALLUCINATIONS)


def start_stdin_source(q):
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
    return None


def start_mic_source(q, args):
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

    # El RAG és un mòdul de la carpeta --rag-dir
    sys.path.insert(0, os.path.abspath(args.rag_dir))
    import rag_josep_pla as rag_mod
    if not hasattr(rag_mod, "RagPla"):
        sys.exit(f"El fitxer {rag_mod.__file__} és una versió antiga del RAG (no té RagPla).\n"
                 f"Fes servir la v3, o indica'n la carpeta amb --rag-dir.")

    if not args.verbose:
        rag_mod.silencia_llibreries()  # abans d'importar faster_whisper i sentence-transformers

    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions, get_speech_timestamps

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

    transcribe(np.zeros(SR, dtype=np.float32), None, final=False)  # escalfament

    # RAG: es carrega i s'escalfa ara, no a la primera pregunta
    print(f"Carregant el RAG ({args.rag_model}, mode {args.rag_mode})...", file=sys.stderr)
    t0 = time.monotonic()
    try:
        rag = rag_mod.RagPla(model=args.rag_model, mode=args.rag_mode, top_k=args.rag_top,
                             verbose=args.verbose, pensa=args.pensa)
        rag.escalfa()
    except Exception as e:
        sys.exit(rag_mod.missatge_error(e) or f"No s'ha pogut carregar el RAG: {e}")
    print(f"RAG a punt ({time.monotonic() - t0:.1f} s).", file=sys.stderr)

    vad_opts = VadOptions(min_silence_duration_ms=300, speech_pad_ms=150)
    q: "queue.Queue[np.ndarray | None]" = queue.Queue()
    out_file = open(args.out, "a", encoding="utf-8") if args.out else None

    def log(text):
        if out_file:
            out_file.write(text + "\n")
            out_file.flush()

    def show_partial(text):
        width = max(20, shutil.get_terminal_size().columns - 4)
        if len(text) > width:
            text = "…" + text[-(width - 1):]
        sys.stdout.write("\r\033[K\033[2m" + text + "\033[0m")
        sys.stdout.flush()

    def show_final(text):
        sys.stdout.write("\r\033[K" + text + "\n")
        sys.stdout.flush()

    def ask_rag(question):
        """Passa la pregunta al RAG (ja carregat). La resposta surt en streaming."""
        print(f"\n\033[1m» Pregunta:\033[0m {question}\n", flush=True)
        log(f"\n» Pregunta: {question}")
        t0 = time.monotonic()
        try:
            res = rag.respon(question)
            log(res["resposta"])
        except Exception as e:
            msg = rag_mod.missatge_error(e) or f"Error del RAG: {e}"
            print(f"\n\033[31m{msg}\033[0m", flush=True)
            log(f"[{msg}]")
        print(f"\n\033[2m({time.monotonic() - t0:.1f} s) — Escoltant...\033[0m\n", flush=True)

    buffer = np.zeros(0, dtype=np.float32)
    question = []        # frases de la pregunta que s'està fent
    context = ""         # última frase, ajuda Whisper a mantenir la coherència
    audio_pos = 0        # mostres rebudes en total (temps d'àudio, no de rellotge)
    last_voice = 0.0     # segon d'àudio on ha acabat l'última veu
    last_run = 0.0

    def finalize(audio):
        nonlocal context
        text = transcribe(audio, context, final=True)
        if text and not is_hallucination(text):
            show_final(text)
            question.append(text)
            context = text

    stream = start_stdin_source(q) if args.stdin else start_mic_source(q, args)
    print(f"Escoltant... Fes una pausa de {args.turn:g} s per enviar la pregunta. Ctrl+C per sortir.\n",
          file=sys.stderr)

    try:
        if stream is not None:
            stream.start()
        ended = False
        while not ended:
            blocks = [q.get()]
            while not q.empty():
                blocks.append(q.get_nowait())
            ended = blocks[-1] is None
            blocks = [b for b in blocks if b is not None]
            if blocks:
                buffer = np.concatenate([buffer] + blocks)
                audio_pos += sum(len(b) for b in blocks)

            if not ended and (time.monotonic() - last_run < args.step or len(buffer) < SR * 0.5):
                continue
            last_run = time.monotonic()

            speech = get_speech_timestamps(buffer, vad_opts, sampling_rate=SR) if len(buffer) else []
            if speech:
                last_end = speech[-1]["end"]
                trailing_silence = (len(buffer) - last_end) / SR
                last_voice = (audio_pos - trailing_silence * SR) / SR
                if ended or trailing_silence >= args.silence or len(buffer) >= SR * args.max_seg:
                    cut = min(len(buffer), last_end + int(SR * 0.2))
                    finalize(buffer[:cut])
                    buffer = buffer[cut:]
                else:
                    show_partial(transcribe(buffer, context, final=False))
                    continue
            else:
                buffer = buffer[-int(SR * 0.5):]

            # Final de torn: prou silenci i alguna frase pendent
            if question and (ended or audio_pos / SR - last_voice >= args.turn):
                ask_rag(" ".join(question))
                question.clear()
                context = ""
                # Descarta l'àudio acumulat mentre responia (no hi ha veu nova a mitges)
                while not q.empty():
                    if q.get_nowait() is None:
                        ended = True
                buffer = np.zeros(0, dtype=np.float32)
                last_voice = audio_pos / SR
    except KeyboardInterrupt:
        pass
    finally:
        if stream is not None:
            stream.stop()
            stream.close()
        if out_file:
            out_file.close()
        rag.allibera()  # treu el model de la memòria de la GPU
        print("\nAturat.", file=sys.stderr)


if __name__ == "__main__":
    main()
