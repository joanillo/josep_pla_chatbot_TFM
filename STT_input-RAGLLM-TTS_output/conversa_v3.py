#!/usr/bin/env python3
"""
conversa_v3.py — Conversa amb el RAG de Josep Pla, amb entrada i sortida a triar.

    --input:   voice (micròfon -> Whisper)  o  text (teclat)
    --output:  text (pantalla) | voice (altaveu, Matxa v2) | both (pantalla + altaveu)

Novetats respecte de la v2:
  - --input i --output: totes les combinacions.
  - Tallar la resposta sense sortir del programa: Enter, Esc o espai mentre
    respon (o Ctrl+C). S'atura el LLM i la veu, i torna a esperar una pregunta.
    Ctrl+C mentre s'espera la pregunta surt del programa.
  - Colors: resposta del LLM en groc, missatges del sistema en cian, la teva
    pregunta en verd, errors en vermell. --no-color per treure'ls.
  - Opcions de línia d'ordres i noms de variables en anglès.

Entrada per veu: una pausa curta (--silence) tanca una frase; una pausa llarga
(--turn) envia la pregunta. Mentre la màquina parla, el micròfon es descarta.
Entrada per text: escriu la pregunta i prem Enter. /quit o Ctrl+D per sortir.

Fitxers necessaris a la mateixa carpeta: rag_josep_pla.py (v6) i tts_worker.py.

Ús:
    python conversa_v3.py --mic 6                            # veu  -> text + veu
    python conversa_v3.py --mic 6 --output voice             # veu  -> veu
    python conversa_v3.py --mic 6 --output text              # veu  -> text
    python conversa_v3.py --input text                       # text -> text + veu
    python conversa_v3.py --input text --output text         # text -> text
    python conversa_v3.py --input text --output voice --speaker 3
"""
import argparse
import contextlib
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

HERE = os.path.dirname(os.path.abspath(__file__))

# RAG
DEFAULT_RAG_DIR = HERE
DEFAULT_RAG_MODEL = "qwen3:8b"
DEFAULT_RAG_MODE = "first_person"
DEFAULT_RAG_TOP = 8
RAG_MODES = ("strict", "mixed", "first_person")

# Síntesi de veu (projecte ~/veu-catala)
DEFAULT_TTS_PYTHON = os.path.expanduser("~/veu-catala/venv-matxa-v2/bin/python")
DEFAULT_TTS_DIR = os.path.expanduser("~/veu-catala/Matcha-TTS")   # on hi ha sintesi_catala.py
TTS_WORKER = os.path.join(HERE, "tts_worker.py")

# Veus del model BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes: id -> (nom, dialecte, corpus).
# Correspondència id-nom comprovada escoltant el model (la fitxa de Hugging Face té les
# parelles 0/1, 2/3, 4/5, 6/7 i 14/15 intercanviades). Els noms no són els dels locutors reals.
SPEAKERS = {
    0: ("Quim", "balear", "LaFresCat"),
    1: ("Olga", "balear", "LaFresCat"),
    2: ("Grau", "central", "LaFresCat"),
    3: ("Elia", "central", "LaFresCat"),
    4: ("Pere", "nord-occidental", "LaFresCat"),
    5: ("Emma", "nord-occidental", "LaFresCat"),
    6: ("Lluc", "valencià", "LaFresCat"),
    7: ("Gina", "valencià", "LaFresCat"),
    8: ("Arnau", "valencià", "ReFresCat"),
    9: ("Berta", "valencià", "ReFresCat"),
    10: ("BM", "balear", "EnVeuAlta"),
    11: ("CF", "central", "EnVeuAlta"),
    12: ("CM", "central", "EnVeuAlta"),
    13: ("Estel", "nord-occidental", "ReFresCat"),
    14: ("Jordi", "septentrional", "ReFresCat"),
    15: ("Laura", "septentrional", "ReFresCat"),
}
DIALECTS = ("balear", "central", "nord-occidental", "valencià", "septentrional")
DEFAULT_SPEAKER = 2


def speaker_name(speaker_id):
    name, dialect, _ = SPEAKERS.get(speaker_id, ("?", "?", "?"))
    return f"{speaker_id} ({name}, {dialect})"


def list_speakers(current):
    """Escriu les veus disponibles, agrupades per dialecte."""
    print(f"{C.SYSTEM}Veus de Matxa v2 (--speaker N):{C.RESET}")
    for dialect in DIALECTS:
        print(f"\n  {C.QUESTION}{dialect}{C.RESET}")
        for sid, (name, d, corpus) in SPEAKERS.items():
            if d == dialect:
                marks = []
                if sid == DEFAULT_SPEAKER:
                    marks.append("per defecte")
                if sid == current and current != DEFAULT_SPEAKER:
                    marks.append("triada")
                mark = f"  ← {', '.join(marks)}" if marks else ""
                print(f"    {sid:>2}  {name:<6} {C.PARTIAL}({corpus}){C.RESET}{mark}")
    print(f"\n{C.PARTIAL}Els noms no són els dels locutors reals.{C.RESET}")

# Frases que Whisper s'inventa a vegades quan només sent soroll o silenci
HALLUCINATIONS = [
    r"amara\.org", r"subt[íi]tols", r"subtitulad", r"gr[àa]cies per (veure|mirar|escoltar)",
    r"^\W*(gr[àa]cies|m[ée]s)\W*$", r"^\W*$",
]


# ---------------------------------------------------------------------------
# COLORS
# ---------------------------------------------------------------------------
class C:
    SYSTEM = "\033[36m"      # cian: missatges del sistema
    QUESTION = "\033[1;32m"  # verd: la pregunta
    PARTIAL = "\033[2m"      # gris: transcripció parcial
    WARN = "\033[35m"        # magenta: avisos (veu, àudio)
    ERROR = "\033[31m"       # vermell: errors
    RESET = "\033[0m"

    @classmethod
    def disable(cls):
        for name in ("SYSTEM", "QUESTION", "PARTIAL", "WARN", "ERROR", "RESET"):
            setattr(cls, name, "")


def system_msg(text, **kwargs):
    """Missatge del sistema (a stderr, en cian)."""
    print(f"{C.SYSTEM}{text}{C.RESET}", file=sys.stderr, flush=True, **kwargs)


def error_msg(text):
    print(f"{C.ERROR}{text}{C.RESET}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# ARGUMENTS
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Conversa amb el RAG de Josep Pla (text/veu -> text/veu)")
    p.add_argument("--input", choices=["voice", "text"], default="voice",
                   help="voice: micròfon (Whisper) | text: teclat")
    p.add_argument("--output", choices=["text", "voice", "both"], default="both",
                   help="text: pantalla | voice: altaveu | both: pantalla i altaveu")
    p.add_argument("--no-voice", dest="output", action="store_const", const="text",
                   help="equival a --output text")
    # STT
    p.add_argument("--model", default="large-v3-turbo",
                   help="model de Whisper per al reconeixement de veu (STT)")
    p.add_argument("--language", default="ca", help="idioma per a Whisper")
    p.add_argument("--stdin", action="store_true",
                   help="(entrada voice) llegeix l'àudio de l'entrada estàndard (s16le, 16 kHz, mono)")
    p.add_argument("--mic", type=int, default=None, help="índex del micròfon (python -m sounddevice)")
    p.add_argument("--mic-rate", type=int, default=None, help="freqüència de mostreig del micròfon")
    p.add_argument("--compute-type", default="float16", help="precisió de Whisper a la GPU")
    p.add_argument("--step", type=float, default=0.5, help="cada quants segons s'analitza l'àudio")
    p.add_argument("--silence", type=float, default=0.7, help="segons de silenci que tanquen una frase")
    p.add_argument("--turn", type=float, default=1.5,
                   help="segons de silenci que indiquen que la pregunta s'ha acabat")
    p.add_argument("--max-seg", type=float, default=20.0, help="durada màxima d'un fragment d'àudio (s)")
    # RAG
    p.add_argument("--rag-dir", default=DEFAULT_RAG_DIR, help="carpeta on hi ha rag_josep_pla.py")
    p.add_argument("--rag-model", default=DEFAULT_RAG_MODEL, help="model d'Ollama")
    p.add_argument("--rag-mode", choices=RAG_MODES, default=DEFAULT_RAG_MODE,
                   help="strict: només context | mixed: context + coneixement general marcat | "
                        "first_person: respon com si fos Pla")
    p.add_argument("--rag-top", type=int, default=DEFAULT_RAG_TOP, help="nombre de chunks a recuperar")
    p.add_argument("--think", action="store_true", help="activa el raonament als models Qwen3 (més lent)")
    p.add_argument("--sources", type=int, choices=[0, 1, 2], default=0,
                   help="0: sense fonts | 1: referències [n] al text i títol de les fonts | "
                        "2: referències [n] al text i fonts amb detall (secció, URL, fragment). "
                        "La veu mai llegeix les referències")
    # TTS
    p.add_argument("--tts-python", default=DEFAULT_TTS_PYTHON, help="Python del venv de Matxa")
    p.add_argument("--tts-dir", default=DEFAULT_TTS_DIR, help="carpeta on hi ha sintesi_catala.py")
    p.add_argument("--tts-device", default=None, help="cuda o cpu (per defecte, automàtic)")
    p.add_argument("--speaker", type=int, choices=sorted(SPEAKERS), default=DEFAULT_SPEAKER,
                   metavar="N", help="veu de Matxa, de 0 a 15 (vegeu --list-speakers)")
    p.add_argument("--list-speakers", action="store_true",
                   help="mostra les veus disponibles de Matxa v2 i surt")
    p.add_argument("--speed", type=float, default=0.9, help="length_scale (més gran = més lent)")
    p.add_argument("--temperature", type=float, default=0.7, help="variabilitat de l'entonació")
    p.add_argument("--steps", type=int, default=20, help="passos de flow-matching")
    p.add_argument("--no-denoiser", dest="denoiser", action="store_false", help="sense denoiser")
    p.add_argument("--alsa-device", default=None, help="sortida d'àudio, p. ex. plughw:1,0 (aplay -l)")
    p.add_argument("--echo", type=float, default=0.4,
                   help="(entrada voice) segons que es descarten després de parlar (eco de la sala)")
    # General
    p.add_argument("--no-color", action="store_true", help="sense colors")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="mostra chunks, fonts, referències [n] i temps de cada resposta")
    p.add_argument("--log", default=None, help="fitxer on desar preguntes i respostes")
    return p.parse_args()


def is_hallucination(text):
    t = text.strip().lower()
    return any(re.search(p, t) for p in HALLUCINATIONS)


# ---------------------------------------------------------------------------
# TECLAT: tallar la resposta amb Enter, Esc o espai
# ---------------------------------------------------------------------------
class Keyboard:
    """Mentre el sistema respon, llegeix tecles del terminal (/dev/tty) sense esperar
    Enter. Enter, Esc o espai activen l'Event 'stop_event'. Ctrl+C continua funcionant."""
    STOP_KEYS = b"\n\r\x1b "

    def __init__(self):
        try:
            import termios  # noqa: F401
            import tty  # noqa: F401
            self.fd = os.open("/dev/tty", os.O_RDONLY)
        except Exception:
            self.fd = None  # sense terminal (p. ex. dins un servei): no es pot tallar amb tecles

    @property
    def available(self):
        return self.fd is not None

    @contextlib.contextmanager
    def listen(self, stop_event):
        if self.fd is None:
            yield
            return
        import select
        import termios
        import tty
        old_attrs = termios.tcgetattr(self.fd)
        done = threading.Event()

        def loop():
            while not done.is_set():
                ready, _, _ = select.select([self.fd], [], [], 0.1)
                if ready:
                    keys = os.read(self.fd, 64)
                    if any(k in self.STOP_KEYS for k in keys):
                        stop_event.set()

        tty.setcbreak(self.fd)                      # tecla a tecla, sense eco
        termios.tcflush(self.fd, termios.TCIFLUSH)  # oblida el que s'hagi escrit abans
        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()
            termios.tcsetattr(self.fd, termios.TCSADRAIN, old_attrs)
            termios.tcflush(self.fd, termios.TCIFLUSH)


# ---------------------------------------------------------------------------
# TEXT -> FRASES PER A LA VEU
# ---------------------------------------------------------------------------
try:
    from num2words import num2words
except ImportError:
    num2words = None


def numbers_to_words(text):
    """'1925' -> 'mil nou-cents vint-i-cinc' (Matxa no sap llegir xifres)."""
    if num2words is None:
        return text

    def convert(m):
        try:
            return num2words(int(m.group()), lang="ca")
        except Exception:
            return m.group()
    text = re.sub(r"(\d+)\s*%", r"\1 per cent", text)
    return re.sub(r"\d+", convert, text)


def clean_for_speech(text):
    """Treu del text el que no s'ha de llegir en veu alta."""
    t = re.sub(r"\(\s*coneixement general[^)]*\)", "", text, flags=re.I)
    t = re.sub(r"\[\d+(?:\s*[,\-–]\s*\d+)*\]", "", t)          # referències [n] que hagin quedat
    t = re.sub(r"^\s*#+\s*", "", t, flags=re.M)               # títols markdown
    t = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", t, flags=re.M)  # llistes
    t = re.sub(r"[*_`#]+", "", t)                             # negretes, cursives, codi
    t = re.sub(r"[«»“”\"]", "", t)                            # cometes
    t = t.replace("’", "'").replace("—", ", ").replace("–", ", ")
    t = numbers_to_words(t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t if re.search(r"[^\W\d_]", t) else ""


class SentenceSplitter:
    """Rep el text del LLM a trossos i el talla en frases completes."""
    END_RE = re.compile(r"[.!?…]+[\"»”’)\]]*(?=\s)|\n+")
    MIN_LEN = 20     # no tallis frases massa curtes ("Sr.", "p. ex.")
    MAX_LEN = 280    # frases massa llargues: talla per una coma

    def __init__(self, on_sentence):
        self.on_sentence = on_sentence
        self.buf = ""

    def add(self, chunk):
        self.buf += chunk
        while True:
            cut = None
            for m in self.END_RE.finditer(self.buf):
                if m.end() >= self.MIN_LEN:
                    cut = m.end()
                    break
            if cut is None and len(self.buf) > self.MAX_LEN:
                comma = self.buf.rfind(", ", 0, self.MAX_LEN)
                cut = comma + 1 if comma > self.MIN_LEN else None
            if cut is None:
                return
            self._emit(self.buf[:cut])
            self.buf = self.buf[cut:]

    def flush(self):
        self._emit(self.buf)
        self.buf = ""

    def _emit(self, sentence):
        sentence = clean_for_speech(sentence)
        if sentence:
            self.on_sentence(sentence)


# ---------------------------------------------------------------------------
# CLIENT DEL SERVEI DE SÍNTESI (tts_worker.py amb el Python de Matxa)
# ---------------------------------------------------------------------------
def tts_environment():
    """L'entorn del procés de síntesi, sense les biblioteques CUDA d'aquest venv."""
    env = os.environ.copy()
    prefix = os.path.realpath(sys.prefix)
    paths = [p for p in env.get("LD_LIBRARY_PATH", "").split(":")
             if p and not os.path.realpath(p).startswith(prefix)]
    if paths:
        env["LD_LIBRARY_PATH"] = ":".join(paths)
    else:
        env.pop("LD_LIBRARY_PATH", None)
    env.pop("VIRTUAL_ENV", None)
    env["PYTHONUNBUFFERED"] = "1"
    return env


class Voice:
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
        # start_new_session: el Ctrl+C del terminal no li arriba; el controlem nosaltres
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", bufsize=1,
                                     env=tts_environment(), start_new_session=True)
        self.events = queue.Queue()
        self._flush_id = 0
        threading.Thread(target=self._read_events, daemon=True).start()

    def _read_events(self):
        for line in self.proc.stdout:
            try:
                self.events.put(json.loads(line))
            except json.JSONDecodeError:
                sys.stderr.write(line)
        self.events.put({"event": "exit"})

    def _handle(self, ev):
        if ev.get("event") == "error":
            print(f"\n{C.WARN}[veu] {ev.get('msg')}{C.RESET}", file=sys.stderr, flush=True)
        elif ev.get("event") == "exit":
            raise RuntimeError("El procés de síntesi de veu s'ha aturat (mira els errors de sobre).")

    def wait_ready(self):
        while True:
            ev = self.events.get()
            if ev.get("event") == "ready":
                return
            self._handle(ev)

    def _send(self, msg):
        try:
            self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def say(self, sentence):
        self._send({"text": sentence})

    def stop(self):
        """Talla la frase que sona i buida la cua."""
        self._send({"cmd": "stop"})

    def wait_done(self, stop_event=None):
        """Espera que s'hagi dit tot el que hi ha a la cua. Si 'stop_event' s'activa
        mentre s'espera, talla la veu i retorna en acabat."""
        self._flush_id += 1
        flush_id = self._flush_id
        self._send({"cmd": "flush", "id": flush_id})
        stopped = False
        while True:
            if stop_event is not None and stop_event.is_set() and not stopped:
                self.stop()
                stopped = True
            try:
                ev = self.events.get(timeout=0.1)
            except queue.Empty:
                continue
            if ev.get("event") == "done":
                if ev.get("id") in (flush_id, None):   # None: tts_worker.py antic
                    return
                continue                               # 'done' d'una espera anterior tallada
            self._handle(ev)

    def close(self):
        try:
            self.stop()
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
    system_msg(f"Micròfon: {dev_info['name']} ({mic_rate} Hz, {mic_channels} canal/s)")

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
            print(f"\n{C.WARN}[àudio] {status}{C.RESET}", file=sys.stderr)
        mono = indata.mean(axis=1)
        q.put(mono if mic_rate == SR else to_16k(mono))

    return sd.InputStream(samplerate=mic_rate, channels=mic_channels, dtype="float32",
                          blocksize=int(mic_rate * 0.1), device=args.mic, callback=on_audio)


# ---------------------------------------------------------------------------
# BUCLES D'ENTRADA
# ---------------------------------------------------------------------------
def text_loop(ask):
    """Entrada per teclat. /quit, Ctrl+D o Ctrl+C per sortir."""
    try:
        import readline  # noqa: F401  (historial i edició amb fletxes)
    except ImportError:
        pass
    # \001 i \002 fan que readline no compti els codis de color com a caràcters
    if C.QUESTION:
        prompt = f"\001{C.QUESTION}\002» Pregunta:\001{C.RESET}\002 "
    else:
        prompt = "» Pregunta: "
    system_msg("Escriu la pregunta i prem Enter. /quit o Ctrl+D per sortir.\n")
    while True:
        try:
            question = input(prompt).strip()
        except EOFError:
            print()
            return
        if not question:
            continue
        if question.lower() in ("/quit", "/exit", "/q"):
            return
        ask(question, show_question=False)


def voice_loop(ask, args, transcribe, get_speech_timestamps, vad_opts):
    """Entrada per micròfon (o per stdin amb --stdin)."""
    q: "queue.Queue[np.ndarray | None]" = queue.Queue()

    def show_partial(text):
        width = max(20, shutil.get_terminal_size().columns - 4)
        if len(text) > width:
            text = "…" + text[-(width - 1):]
        sys.stdout.write(f"\r\033[K{C.PARTIAL}{text}{C.RESET}")
        sys.stdout.flush()

    def show_final(text):
        sys.stdout.write("\r\033[K" + text + "\n")
        sys.stdout.flush()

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
    system_msg(f"Escoltant... Fes una pausa de {args.turn:g} s per enviar la pregunta. "
               f"Ctrl+C per sortir.\n")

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
                ask(" ".join(question), show_question=True)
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
    finally:
        if stream is not None:
            stream.stop()
            stream.close()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    if args.no_color or os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        C.disable()
    if args.list_speakers:
        list_speakers(args.speaker)
        return
    text_out = args.output in ("text", "both")
    voice_out = args.output in ("voice", "both")
    voice_in = args.input == "voice"

    # El RAG és un mòdul de la carpeta --rag-dir
    sys.path.insert(0, os.path.abspath(args.rag_dir))
    import rag_josep_pla as rag_mod
    if not hasattr(rag_mod, "PlaRag"):
        sys.exit(f"{rag_mod.__file__} és una versió antiga del RAG: conversa_v3.py necessita la v6.")

    if not args.verbose:
        rag_mod.silence_libraries()  # abans d'importar faster_whisper i sentence-transformers

    system_msg(f"Entrada: {args.input}  |  Sortida: {args.output}")

    # 1. Síntesi de veu: s'engega primer perquè carregui en paral·lel amb la resta
    voice = None
    if voice_out:
        system_msg(f"Engegant la síntesi de veu (TTS, Matxa v2, veu {speaker_name(args.speaker)})...")
        voice = Voice(args)

    # 2. Whisper (només amb entrada per veu)
    transcribe = get_speech_timestamps = vad_opts = None
    if voice_in:
        from faster_whisper import WhisperModel
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        system_msg(f"Carregant el reconeixement de veu (STT, Whisper {args.model})...")
        whisper = WhisperModel(args.model, device="cuda", compute_type=args.compute_type)

        def transcribe(audio, prompt, final):
            segments, _ = whisper.transcribe(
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
        vad_opts = VadOptions(min_silence_duration_ms=300, speech_pad_ms=150)

    # 3. RAG
    system_msg(f"Carregant el RAG (LLM {args.rag_model} amb Ollama, mode {args.rag_mode})...")
    t0 = time.monotonic()
    try:
        rag = rag_mod.PlaRag(model=args.rag_model, mode=args.rag_mode, top_k=args.rag_top,
                             verbose=args.verbose, think=args.think,
                             colors=bool(C.RESET), print_answer=text_out,
                             sources=args.sources)
        rag.warm_up()
    except Exception as e:
        if voice:
            voice.close()
        sys.exit(rag_mod.error_message(e) or f"No s'ha pogut carregar el RAG: {e}")
    system_msg(f"RAG a punt ({time.monotonic() - t0:.1f} s).")

    if voice:
        try:
            voice.wait_ready()
        except RuntimeError as e:
            rag.release()
            sys.exit(str(e))
        system_msg("Síntesi de veu (TTS) a punt.")

    keyboard = Keyboard()
    if keyboard.available:
        system_msg("Mentre respon: Enter, Esc o espai (o Ctrl+C) tallen la resposta.")

    log_file = open(args.log, "a", encoding="utf-8") if args.log else None

    def log(text):
        if log_file:
            log_file.write(text + "\n")
            log_file.flush()

    def ask(question, show_question=True):
        """Passa la pregunta al RAG. La resposta surt per pantalla i/o per l'altaveu.
        Es pot tallar amb Enter/Esc/espai o Ctrl+C."""
        if show_question:
            print(f"\n{C.QUESTION}» Pregunta:{C.RESET} {question}\n", flush=True)
        else:
            print(flush=True)
        log(f"\n» Pregunta: {question}")
        if not text_out:
            system_msg("(responent per veu...)")
        t0 = time.monotonic()
        stop_event = threading.Event()
        splitter = SentenceSplitter(voice.say) if voice else None
        with keyboard.listen(stop_event):
            try:
                try:
                    res = rag.answer(question, on_text=splitter.add if splitter else None,
                                     stop_event=stop_event)
                    log(res["answer"] + (" [...]" if res.get("interrupted") else ""))
                    if splitter and not stop_event.is_set():
                        splitter.flush()
                    if voice:
                        voice.wait_done(stop_event)  # espera que acabi de parlar (o que es talli)
                except KeyboardInterrupt:
                    stop_event.set()
                    log("[interromput]")
                    if voice:
                        voice.wait_done(stop_event)  # talla la veu i espera que s'aturi
            except RuntimeError as e:   # la veu ha caigut
                error_msg(f"\n{e}")
                raise SystemExit(1)
            except Exception as e:
                msg = rag_mod.error_message(e) or f"Error del RAG: {e}"
                error_msg(f"\n{msg}")
                log(f"[{msg}]")
                if voice:
                    voice.stop()
        sys.stdout.write(C.RESET)
        if stop_event.is_set():
            system_msg("\n[resposta tallada]")
        if voice and voice_in:
            time.sleep(args.echo)
        waiting = "Escoltant..." if voice_in else "Pots fer una altra pregunta."
        system_msg(f"\n({time.monotonic() - t0:.1f} s) — {waiting}\n")

    try:
        if voice_in:
            voice_loop(ask, args, transcribe, get_speech_timestamps, vad_opts)
        else:
            text_loop(ask)
    except KeyboardInterrupt:
        pass
    finally:
        if log_file:
            log_file.close()
        if voice:
            voice.close()
        rag.release()  # treu el model d'Ollama de la memòria de la GPU
        system_msg("\nAturat.")


if __name__ == "__main__":
    main()
