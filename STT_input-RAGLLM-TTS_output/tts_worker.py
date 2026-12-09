#!/usr/bin/env python3
"""
tts_worker.py — servei de síntesi de veu (Matxa v2 + AlVoCat) en un procés a part.

S'executa amb el Python del venv de Matxa (~/veu-catala/venv-matxa-v2), NO amb
el del projecte. Així cada projecte conserva les seves dependències.
conversa_v3.py el llança automàticament; no cal executar-lo a mà.

Reutilitza la classe Sintetitzador de sintesi_catala.py (carpeta --tts-dir).
Els models es carreguen UN SOL COP i es queden a la GPU.

Protocol (una línia JSON per missatge):
  entrada (stdin):   {"text": "Una frase."}     sintetitza i reprodueix (en ordre)
                     {"cmd": "flush", "id": n}  avisa ({"event": "done", "id": n}) quan
                                                tot el que hi ha a la cua s'ha dit
                     {"cmd": "stop"}            atura la frase actual i buida la cua
                     Una línia que no sigui JSON es tracta com a text.
  sortida (stdout):  {"event": "ready"}  {"event": "done", "id": n}
                     {"event": "error", "msg": ...}

Tot el que escriuen les llibreries va a stderr (o enlloc, amb --quiet);
stdout és només per al protocol.

Prova manual (des de la carpeta del projecte):
    echo "Bon dia, sóc en Josep Pla." | ~/veu-catala/venv-matxa-v2/bin/python tts_worker.py
"""
import os
import sys


def drop_foreign_cuda_libs():
    """Si LD_LIBRARY_PATH apunta a biblioteques NVIDIA (cuDNN, cuBLAS...) d'un ALTRE venv
    (p. ex. el de Whisper), el torch de Matxa les carrega en lloc de les seves i peta
    ('Unable to load libcudnn_engines_...'). El carregador dinàmic només llegeix
    LD_LIBRARY_PATH en arrencar, així que les traiem i tornem a llançar el procés."""
    paths = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    own_prefix = os.path.realpath(sys.prefix)
    clean = [p for p in paths
             if "/nvidia/" not in p or os.path.realpath(p).startswith(own_prefix)]
    if clean == paths:
        return
    env = os.environ.copy()
    if clean:
        env["LD_LIBRARY_PATH"] = ":".join(clean)
    else:
        env.pop("LD_LIBRARY_PATH", None)
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


drop_foreign_cuda_libs()

PROTOCOL_OUT = sys.stdout
sys.stdout = sys.stderr  # qualsevol print() de les llibreries va a stderr

import argparse
import json
import queue
import signal
import subprocess
import threading


def send(**msg):
    PROTOCOL_OUT.write(json.dumps(msg, ensure_ascii=False) + "\n")
    PROTOCOL_OUT.flush()


def parse_args():
    p = argparse.ArgumentParser(description="Servei de síntesi de veu Matxa per a conversa_v3.py")
    p.add_argument("--tts-dir", default=os.path.expanduser("~/veu-catala/Matcha-TTS"),
                   help="carpeta on hi ha sintesi_catala.py")
    p.add_argument("--matxa-model", default=None, help="model Matxa (per defecte, el de sintesi_catala.py)")
    p.add_argument("--vocoder-model", default=None, help="vocoder (per defecte, el de sintesi_catala.py)")
    p.add_argument("--speaker", type=int, default=2, help="veu de Matxa (0-15)")
    p.add_argument("--speed", type=float, default=0.9, help="length_scale (més gran = més lent)")
    p.add_argument("--temperature", type=float, default=0.7, help="variabilitat de l'entonació")
    p.add_argument("--steps", type=int, default=20, help="passos de flow-matching")
    p.add_argument("--no-denoiser", dest="denoiser", action="store_false", help="sense denoiser")
    p.add_argument("--alsa-device", default=None, help="sortida d'àudio, p. ex. plughw:1,0")
    p.add_argument("--device", default=None, help="cuda o cpu (per defecte, automàtic)")
    p.add_argument("--quiet", action="store_true", help="amaga els missatges de les llibreries")
    return p.parse_args()


def make_symbol_filter(cleaner):
    """Retorna una funció que treu els caràcters que el model no coneix
    (si no, text_to_sequence peta amb KeyError). Cada caràcter es prova amb el
    mateix text_to_sequence del model, així val per a qualsevol vocabulari
    (el de grafemes de Matxa v2 té accents, ela geminada, etc.)."""
    import unicodedata
    try:
        from matcha.text import text_to_sequence
    except Exception:
        return lambda t: unicodedata.normalize("NFC", t)

    known = {}

    def is_known(c):
        if c not in known:
            try:
                text_to_sequence(c, [cleaner])
                known[c] = True
            except Exception:
                known[c] = False
        return known[c]

    def filter_text(text):
        text = unicodedata.normalize("NFC", text)  # "ó" com a un sol caràcter
        return "".join(c if c.isspace() or is_known(c) else " " for c in text)
    return filter_text


def main():
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C el gestiona conversa_v3.py
    args = parse_args()

    if args.quiet:
        # Matxa fa print() a cada frase ("NUM OF SPEAKERS", "Sway Sampling..."),
        # que es barrejaria amb la resposta al terminal. Els errors arriben igualment
        # a conversa_v3.py pel protocol (event "error").
        sys.stdout = open(os.devnull, "w")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        import logging
        import warnings
        warnings.filterwarnings("ignore")
        logging.disable(logging.WARNING)

    sys.path.insert(0, os.path.abspath(os.path.expanduser(args.tts_dir)))
    try:
        import torch
        import sintesi_catala as sc
    except Exception as e:
        send(event="error", msg=f"No puc importar sintesi_catala.py de {args.tts_dir}: {e}")
        sys.exit(1)

    device = torch.device(args.device) if args.device else None
    synth = sc.Sintetitzador(args.matxa_model or sc.DEFAULT_MATXA_MODEL,
                             args.vocoder_model or sc.DEFAULT_VOCODER_MODEL, device=device)
    # Les claus d'aquest diccionari les fixa sintesi_catala.py
    cfg = {
        "speaker_id": args.speaker,
        "speed": args.speed,
        "temperature": args.temperature,
        "steps": args.steps,
        "sway_sampling_coef": -1.0,
        "denoiser": args.denoiser,
    }
    filter_text = make_symbol_filter(getattr(sc, "CLEANER", "basic_cleaners"))
    synth.sintetitza("Hola.", cfg)  # escalfament
    send(event="ready")

    text_queue = queue.Queue()             # (generació, tipus, text o id)
    audio_queue = queue.Queue(maxsize=4)   # (generació, tipus, wav o id)
    state = {"gen": 0, "aplay": None}
    lock = threading.Lock()

    def synth_loop():
        """Sintetitza la frase següent mentre l'anterior encara sona."""
        while True:
            item = text_queue.get()
            if item is None:
                audio_queue.put(None)
                return
            gen, kind, payload = item
            if kind == "flush":
                audio_queue.put(item)
                continue
            if gen != state["gen"]:
                continue  # descartada per un "stop"
            text = " ".join(filter_text(payload).split())
            if not any(c.isalpha() for c in text):
                continue
            try:
                wav, _, _ = synth.sintetitza(text, cfg)
            except Exception as e:
                send(event="error", msg=f"No s'ha pogut sintetitzar «{text[:60]}»: {e}")
                continue
            audio_queue.put((gen, "wav", wav))

    def player_loop():
        cmd = ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(sc.SAMPLE_RATE)]
        if args.alsa_device:
            cmd += ["-D", args.alsa_device]
        while True:
            item = audio_queue.get()
            if item is None:
                return
            gen, kind, payload = item
            if kind == "flush":
                send(event="done", id=payload)
                continue
            if gen != state["gen"]:
                continue
            with lock:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                state["aplay"] = proc
            try:
                proc.communicate(sc.to_pcm16(payload))
            except (BrokenPipeError, OSError):
                pass
            with lock:
                state["aplay"] = None

    def stop_playback():
        with lock:
            state["gen"] += 1
            if state["aplay"] is not None:
                state["aplay"].kill()

    threads = [threading.Thread(target=synth_loop, daemon=True),
               threading.Thread(target=player_loop, daemon=True)]
    for t in threads:
        t.start()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                msg = {"text": str(msg)}
        except json.JSONDecodeError:
            msg = {"text": line}
        if "text" in msg:
            text_queue.put((state["gen"], "text", msg["text"]))
        elif msg.get("cmd") == "flush":
            text_queue.put((state["gen"], "flush", msg.get("id")))
        elif msg.get("cmd") == "stop":
            stop_playback()

    # stdin tancat: acaba de dir el que hi hagi a la cua i surt
    text_queue.put(None)
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
