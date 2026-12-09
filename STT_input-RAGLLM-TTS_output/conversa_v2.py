#!/usr/bin/env python3
"""
Conversa VEU -> VEU amb el RAG de Josep Pla.

    micròfon -> Whisper (STT) -> RAG + LLM (Ollama) -> Matxa v2 (TTS) -> altaveu

El micròfon queda sempre obert:
- Una pausa curta (--silence, 0,7 s) tanca una frase i la mostra.
- Una pausa llarga (--turn, 1,5 s) vol dir "he acabat la pregunta": les frases
  acumulades s'envien al RAG+LLM.
- La resposta s'escriu en pantalla i, a mesura que el LLM acaba cada frase,
  s'envia a la síntesi de veu: Pla comença a parlar abans que el LLM acabi.
- Mentre parla, el que capta el micròfon es descarta (perquè no s'escolti a si
  mateix). Quan acaba de parlar, torna a escoltar. Ctrl+C per sortir.

Dos processos, dos venvs:
- Aquest script (Whisper + RAG) corre amb el venv d'aquest projecte.
- La síntesi (tts_worker.py) corre amb el Python del venv de Matxa
  (--tts-python), que ja té matcha, vocos i torch. Es comuniquen per una pipe.

Ús:
    python conversa.py --mic 6
    python conversa.py --mic 6 --speaker 2 --speed 0.95
    python conversa.py --mic 6 --verbose --out conversa.txt
    python conversa.py --mic 6 --no-veu          # com el projecte anterior (només text)
"""
import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
# faster_whisper i el RAG s'importen dins de main(), després de silenciar els avisos

SR = 16000  # Whisper treballa a 16 kHz
BLOCK = int(SR * 0.1)

AQUI = os.path.dirname(os.path.abspath(__file__))

# RAG
DEFAULT_RAG_DIR = AQUI
DEFAULT_RAG_MODEL = "qwen3:8b"
DEFAULT_RAG_MODE = "1a_persona"
DEFAULT_RAG_TOP = 8

# Síntesi de veu (projecte ~/veu-catala)
DEFAULT_TTS_PYTHON = os.path.expanduser("~/veu-catala/venv-matxa-v2/bin/python")
DEFAULT_TTS_DIR = os.path.expanduser("~/veu-catala/Matcha-TTS")   # on hi ha sintesi_catala.py
TTS_WORKER = os.path.join(AQUI, "tts_worker.py")

# Frases que Whisper s'inventa a vegades quan només sent soroll o silenci
HALLUCINATIONS = [
    r"amara\.org", r"subt[íi]tols", r"subtitulad", r"gr[àa]cies per (veure|mirar|escoltar)",
    r"^\W*(gr[àa]cies|m[ée]s)\W*$", r"^\W*$",
]


def parse_args():
    p = argparse.ArgumentParser(description="Conversa per veu (micròfon -> RAG -> veu sintètica)")
    # STT
    p.add_argument("--model", default="large-v3-turbo", help="model de Whisper")
    p.add_argument("--language", default="ca")
    p.add_argument("--stdin", action="store_true",
                   help="llegeix l'àudio de l'entrada estàndard (s16le, 16 kHz, mono)")
    p.add_argument("--mic", type=int, default=None, help="índex del micròfon (python -m sounddevice)")
    p.add_argument("--mic-rate", type=int, default=None)
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--step", type=float, default=0.5, help="cada quants segons s'analitza l'àudio")
    p.add_argument("--silence", type=float, default=0.7, help="segons de silenci que tanquen una frase")
    p.add_argument("--turn", type=float, default=1.5,
                   help="segons de silenci que indiquen que la pregunta s'ha acabat")
    p.add_argument("--max-seg", type=float, default=20.0)
    # RAG
    p.add_argument("--rag-dir", default=DEFAULT_RAG_DIR, help="carpeta on hi ha rag_josep_pla.py")
    p.add_argument("--rag-model", default=DEFAULT_RAG_MODEL, help="model d'Ollama")
    p.add_argument("--rag-mode", default=DEFAULT_RAG_MODE, help="estricte, mixt o 1a_persona")
    p.add_argument("--rag-top", type=int, default=DEFAULT_RAG_TOP, help="nombre de chunks a recuperar")
    p.add_argument("--pensa", action="store_true", help="activa el raonament als models Qwen3 (més lent)")
    # TTS
    p.add_argument("--no-veu", dest="veu", action="store_false", help="no parlis, només text")
    p.add_argument("--tts-python", default=DEFAULT_TTS_PYTHON, help="Python del venv de Matxa")
    p.add_argument("--tts-dir", default=DEFAULT_TTS_DIR, help="carpeta on hi ha sintesi_catala.py")
    p.add_argument("--tts-device", default=None, help="cuda o cpu (per defecte, automàtic)")
    p.add_argument("--speaker", type=int, default=2,
                   help="veu de Matxa: balear 0,1,10 | central 2,3,11,12 | nord-occ. 4,5,13 | "
                        "valencià 6,7,8,9 | septentrional 14,15")
    p.add_argument("--speed", type=float, default=0.9, help="length_scale (més gran = més lent)")
    p.add_argument("--temperature", type=float, default=0.7, help="variabilitat de l'entonació")
    p.add_argument("--steps", type=int, default=20, help="passos de flow-matching")
    p.add_argument("--no-denoiser", dest="denoiser", action="store_false")
    p.add_argument("--alsa-device", default=None, help="sortida d'àudio, p. ex. plughw:1,0 (aplay -l)")
    p.add_argument("--eco", type=float, default=0.4,
                   help="segons que es descarten després de parlar (eco de la sala)")
    # General
    p.add_argument("-v", "--verbose", action="store_true",
                   help="mostra chunks, fonts, referències [n] i temps de cada resposta")
    p.add_argument("--out", default=None, help="fitxer on desar preguntes i respostes")
    return p.parse_args()


def is_hallucination(text):
    t = text.strip().lower()
    return any(re.search(p, t) for p in HALLUCINATIONS)


# ---------------------------------------------------------------------------
# TEXT -> FRASES PER A LA VEU
# ---------------------------------------------------------------------------
try:
    from num2words import num2words
except ImportError:
    num2words = None


def nombres_en_lletres(text):
    """'1925' -> 'mil nou-cents vint-i-cinc' (Matxa no sap llegir xifres)."""
    if num2words is None:
        return text

    def conv(m):
        try:
            return num2words(int(m.group()), lang="ca")
        except Exception:
            return m.group()
    text = re.sub(r"(\d+)\s*%", r"\1 per cent", text)
    return re.sub(r"\d+", conv, text)


def neteja_per_veu(text):
    """Treu del text el que no s'ha de llegir en veu alta."""
    t = re.sub(r"\(\s*coneixement general[^)]*\)", "", text, flags=re.I)
    t = re.sub(r"\[\d+(?:\s*[,\-–]\s*\d+)*\]", "", t)          # referències [n] que hagin quedat
    t = re.sub(r"^\s*#+\s*", "", t, flags=re.M)               # títols markdown
    t = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", t, flags=re.M)  # llistes
    t = re.sub(r"[*_`#]+", "", t)                             # negretes, cursives, codi
    t = re.sub(r"[«»“”\"]", "", t)                            # cometes
    t = t.replace("’", "'").replace("—", ", ").replace("–", ", ")
    t = nombres_en_lletres(t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t if re.search(r"[^\W\d_]", t) else ""


class Frases:
    """Rep el text del LLM a trossos i el talla en frases completes."""
    FI = re.compile(r"[.!?…]+[\"»”’)\]]*(?=\s)|\n+")
    MIN = 20     # no tallis frases massa curtes ("Sr.", "p. ex.")
    MAX = 280    # frases massa llargues: talla per una coma

    def __init__(self, sortida):
        self.sortida = sortida
        self.buf = ""

    def afegeix(self, tros):
        self.buf += tros
        while True:
            tall = None
            for m in self.FI.finditer(self.buf):
                if m.end() >= self.MIN:
                    tall = m.end()
                    break
            if tall is None and len(self.buf) > self.MAX:
                coma = self.buf.rfind(", ", 0, self.MAX)
                tall = coma + 1 if coma > self.MIN else None
            if tall is None:
                return
            self._emet(self.buf[:tall])
            self.buf = self.buf[tall:]

    def buida(self):
        self._emet(self.buf)
        self.buf = ""

    def _emet(self, frase):
        frase = neteja_per_veu(frase)
        if frase:
            self.sortida(frase)


# ---------------------------------------------------------------------------
# CLIENT DEL SERVEI DE SÍNTESI (tts_worker.py amb el Python de Matxa)
# ---------------------------------------------------------------------------
def entorn_per_al_tts():
    """L'entorn del procés de síntesi, sense les biblioteques CUDA d'aquest venv
    (el torch del venv de Matxa porta les seves i no s'han de barrejar)."""
    env = os.environ.copy()
    prefix = os.path.realpath(sys.prefix)
    rutes = [r for r in env.get("LD_LIBRARY_PATH", "").split(":")
             if r and not os.path.realpath(r).startswith(prefix)]
    if rutes:
        env["LD_LIBRARY_PATH"] = ":".join(rutes)
    else:
        env.pop("LD_LIBRARY_PATH", None)
    env.pop("VIRTUAL_ENV", None)
    env["PYTHONUNBUFFERED"] = "1"
    return env


class Veu:
    def __init__(self, args):
        if not os.path.exists(args.tts_python):
            sys.exit(f"No trobo el Python de Matxa: {args.tts_python}\nIndica'l amb --tts-python.")
        if shutil.which("aplay") is None:
            sys.exit("No s'ha trobat 'aplay' (sudo apt install alsa-utils).")
        cmd = [args.tts_python, TTS_WORKER,
               "--tts-dir", args.tts_dir,
               "--speaker", str(args.speaker),
               "--speed", str(args.speed),
               "--temperature", str(args.temperature),
               "--steps", str(args.steps)]
        if not args.denoiser:
            cmd.append("--no-denoiser")
        if args.alsa_device:
            cmd += ["--alsa-device", args.alsa_device]
        if args.tts_device:
            cmd += ["--device", args.tts_device]
        if not args.verbose:
            cmd.append("--quiet")
        # start_new_session: el Ctrl+C del terminal no li arriba; el tanquem nosaltres
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", bufsize=1,
                                     env=entorn_per_al_tts(), start_new_session=True)
        self.events = queue.Queue()
        threading.Thread(target=self._llegeix, daemon=True).start()

    def _llegeix(self):
        for linia in self.proc.stdout:
            try:
                self.events.put(json.loads(linia))
            except json.JSONDecodeError:
                sys.stderr.write(linia)
        self.events.put({"event": "exit"})

    def espera(self, esdeveniment):
        while True:
            ev = self.events.get()
            if ev.get("event") == esdeveniment:
                return
            if ev.get("event") == "error":
                print(f"\n\033[33m[veu] {ev.get('msg')}\033[0m", file=sys.stderr, flush=True)
            elif ev.get("event") == "exit":
                raise RuntimeError("El procés de síntesi de veu s'ha aturat (mira els errors de sobre).")

    def _envia(self, msg):
        try:
            self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def diu(self, frase):
        self._envia({"text": frase})

    def acaba(self):
        """Espera que s'hagi dit tot el que hi ha a la cua."""
        self._envia({"cmd": "flush"})
        self.espera("done")

    def atura(self):
        self._envia({"cmd": "stop"})

    def tanca(self):
        try:
            self.atura()
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------------------
# ENTRADA D'ÀUDIO
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    # El RAG és un mòdul de la carpeta --rag-dir
    sys.path.insert(0, os.path.abspath(args.rag_dir))
    import rag_josep_pla as rag_mod
    if not hasattr(rag_mod, "RagPla"):
        sys.exit(f"El fitxer {rag_mod.__file__} és una versió antiga del RAG (no té RagPla).")

    if not args.verbose:
        rag_mod.silencia_llibreries()  # abans d'importar faster_whisper i sentence-transformers

    # 1. Síntesi de veu: s'engega primer perquè carregui en paral·lel amb la resta
    veu = None
    if args.veu:
        print(f"Engegant la síntesi de veu (Matxa, parlant {args.speaker})...", file=sys.stderr)
        veu = Veu(args)

    # 2. Whisper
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

    # 3. RAG
    print(f"Carregant el RAG ({args.rag_model}, mode {args.rag_mode})...", file=sys.stderr)
    t0 = time.monotonic()
    try:
        rag = rag_mod.RagPla(model=args.rag_model, mode=args.rag_mode, top_k=args.rag_top,
                             verbose=args.verbose, pensa=args.pensa)
        rag.escalfa()
    except Exception as e:
        if veu:
            veu.tanca()
        sys.exit(rag_mod.missatge_error(e) or f"No s'ha pogut carregar el RAG: {e}")
    print(f"RAG a punt ({time.monotonic() - t0:.1f} s).", file=sys.stderr)

    if veu:
        try:
            veu.espera("ready")
        except RuntimeError as e:
            rag.allibera()
            sys.exit(str(e))
        print("Síntesi de veu a punt.", file=sys.stderr)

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
        """Passa la pregunta al RAG. La resposta surt en pantalla i, frase a frase, per l'altaveu."""
        print(f"\n\033[1m» Pregunta:\033[0m {question}\n", flush=True)
        log(f"\n» Pregunta: {question}")
        t0 = time.monotonic()
        frases = Frases(veu.diu) if veu else None
        try:
            res = rag.respon(question, en_text=frases.afegeix if frases else None)
            log(res["resposta"])
            if frases:
                frases.buida()
                veu.acaba()  # espera que acabi de parlar
                time.sleep(args.eco)
        except RuntimeError as e:   # la veu ha caigut
            print(f"\n\033[31m{e}\033[0m", flush=True)
            raise SystemExit(1)
        except Exception as e:
            msg = rag_mod.missatge_error(e) or f"Error del RAG: {e}"
            print(f"\n\033[31m{msg}\033[0m", flush=True)
            log(f"[{msg}]")
            if veu:
                veu.atura()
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
                # Descarta l'àudio captat mentre responia i parlava (inclosa la pròpia veu)
                while not q.empty():
                    b = q.get_nowait()
                    if b is None:
                        ended = True
                    else:
                        audio_pos += len(b)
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
        if veu:
            veu.tanca()
        rag.allibera()  # treu el model d'Ollama de la memòria de la GPU
        print("\nAturat.", file=sys.stderr)


if __name__ == "__main__":
    main()
