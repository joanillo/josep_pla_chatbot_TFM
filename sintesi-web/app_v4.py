"""
sintesi-web — petita web Flask per generar veu amb Matxa-TTS v2 multiaccent.

Funcionament:
  * La web (Flask) s'executa amb venv-web, que només necessita Flask.
  * En arrencar, engega aquest mateix fitxer en "mode worker" amb el Python de
    venv-matxa-v2. El worker carrega el model i el vocoder UNA sola vegada i es
    queda esperant textos. Cada clic a "Generar" només fa la síntesi.
  * "Clonar veu" passa el wav sintetitzat per RVC (infer_cli.py, amb el Python de
    venv-rvc), amb el model de l'usuari seleccionat. Igual que clonacio-web.

Execució:
    source venv-web/bin/activate
    python app.py
    -> http://127.0.0.1:5000   (la primera càrrega del model triga una mica)
"""
import datetime as dt
import json
import subprocess
import sys
import threading
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIGURACIÓ (canvia-ho aquí)
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path("/home/joan/projectes/output")                   # on es desen els .wav
MATCHA_DIR = Path("/home/joan/veu-catala/Matcha-TTS")               # projecte que ja funciona
MATXA_PYTHON = Path("/home/joan/veu-catala/venv-matxa-v2/bin/python")
MATXA_MODEL = "BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes"
VOCODER_MODEL = "projecte-aina/alvocat-vocos-22khz"
TEXT_PER_DEFECTE = "Bon dia, això és una prova de síntesi de veu en català."

# Textos d'exemple de la llista de la dreta: títol -> text.
# L'ordre d'aquí és l'ordre de la llista. Afegeix, treu o canvia el que vulguis.
# Recorda que el model no llegeix xifres: escriu els números en lletres.
TEXTOS_EXEMPLE = {
    "Tirant lo Blanc": (
        "Text provisional: substitueix-lo per un paràgraf del Tirant lo Blanc. "
        "Aquí aniria el relat de com el cavaller Tirant arriba a la cort del rei "
        "d'Anglaterra per prendre part en les grans festes i torneigs."
    ),
    "Embarbussament": (
        "Setze jutges d'un jutjat mengen fetge d'un penjat. "
        "Visca la ximpleria, que fa riure tot el dia."
    ),
    "Previsió del temps": (
        "Demà el cel estarà mig ennuvolat al litoral i al prelitoral. "
        "A la tarda hi haurà ruixats a l'interior, i les temperatures màximes "
        "seran de vint-i-cinc graus a Barcelona i de trenta a Lleida."
    ),
    "Avís a l'estació": (
        "Atenció, si us plau. El tren regional amb destinació a València "
        "sortirà amb un retard aproximat de quinze minuts. Disculpin les molèsties."
    ),
    "Recepta": (
        "Per fer un bon pa amb tomàquet, torra una llesca de pa de pagès, "
        "frega-hi mig tomàquet ben madur, afegeix-hi un raig d'oli d'oliva i una mica de sal."
    ),
}

# Paràmetres de síntesi (els mateixos per defecte que matxa_graphemes_alvocat_inference.py)
N_TIMESTEPS = 20
TEMPERATURE = 0.70     # variabilitat/expressivitat de la veu (valor per defecte del slider)
LENGTH_SCALE = 0.9     # durada: < 1 parla més de pressa, > 1 més a poc a poc
SWAY_SAMPLING_COEF = -1.0
DENOISE = True
DENOISE_STRENGTH = 0.0025
CLEANER = "basic_cleaners"
SAMPLE_RATE = 22050    # fix: és la freqüència amb què s'han entrenat el model i el vocoder (alvocat-vocos-22khz)

# Sliders a la web per a TEMPERATURE i LENGTH_SCALE.
# False -> no surten i es fan servir sempre els valors d'aquí dalt.
MOSTRAR_SLIDERS = True
SLIDER_TEMPERATURE = {"min": 0.0, "max": 2.0, "step": 0.05}    # rangs de la demo oficial de Matcha-TTS
SLIDER_LENGTH_SCALE = {"min": 0.5, "max": 1.5, "step": 0.05}

# Parlants: id -> (nom, gènere H/D, dialecte). L'ordre d'aquí és l'ordre de la llista desplegable.
# Dialectes: CEN (central), NOC (nord-occidental), VAL (valencià), BAL (balear), SEP (septentrional)
PARLANTS = {
    2:  ("Grau",  "H", "CEN"),
    3:  ("Èlia",  "D", "CEN"),
    11: ("CF",    "D", "CEN"),
    12: ("CM",    "H", "CEN"),
    4:  ("Pere",  "H", "NOC"),
    5:  ("Emma",  "D", "NOC"),
    13: ("Estel", "D", "NOC"),
    6:  ("Gina",  "D", "VAL"),
    7:  ("Lluc",  "H", "VAL"),
    8:  ("Arnau", "H", "VAL"),
    9:  ("Berta", "D", "VAL"),
    0:  ("Quim",  "H", "BAL"),
    1:  ("Olga",  "D", "BAL"),
    10: ("BM",    "H", "BAL"),
    14: ("Laura", "D", "SEP"),
    15: ("Jordi", "H", "SEP"),
}
PARLANT_PER_DEFECTE = next(iter(PARLANTS))   # el primer de la llista
MOSTRAR_LLISTA_PARLANTS_ACTIVA = False       # True -> la llista de 16 parlants torna a ser seleccionable

# Usuaris: inicials -> (gènere H/D, dialecte). A la llista surten per ordre alfabètic.
USUARIS = {
    "JQC": ("H", "CEN"),
    "XGR": ("H", "CEN"),
    "MPS": ("D", "CEN"),
    "ALL": ("H", "NOC"),
    "NBT": ("D", "NOC"),
    "RCF": ("D", "VAL"),
    "PVM": ("H", "VAL"),
    "AFC": ("H", "BAL"),
    "MCO": ("D", "BAL"),
    "LSV": ("D", "SEP"),
}

# Correspondència usuari -> parlant del model (índex de PARLANTS).
# Ex.: homes de central n'hi ha dos (Grau=2, CM=12); aquí tries quin fa servir cada usuari.
USUARI_A_PARLANT = {
    "JQC": 2,    # Grau (H) [CEN]
    "XGR": 12,   # CM (H) [CEN]
    "MPS": 3,    # Èlia (D) [CEN]
    "ALL": 4,    # Pere (H) [NOC]
    "NBT": 13,   # Estel (D) [NOC]
    "RCF": 6,    # Gina (D) [VAL]
    "PVM": 8,    # Arnau (H) [VAL]
    "AFC": 0,    # Quim (H) [BAL]
    "MCO": 1,    # Olga (D) [BAL]
    "LSV": 14,   # Laura (D) [SEP]
}
USUARI_PER_DEFECTE = sorted(USUARIS)[0]      # el primer per ordre alfabètic

# --- Clonació de veu (RVC, com a clonacio-web) ---
RVC_DIR      = Path("/home/joan/veu-catala/rvc")               # carpeta on hi ha infer_cli.py
RVC_PYTHON   = Path("/home/joan/veu-catala/venv-rvc/bin/python")
INFER_SCRIPT = "infer_cli.py"
WEIGHTS_DIR  = RVC_DIR / "assets" / "weights"                  # fitxers .pth
INDICES_DIR  = RVC_DIR / "assets" / "indices"                  # fitxers .index
TIMEOUT_RVC  = 600                                             # temps màxim per clonació (s)

# Model RVC de cada usuari (nom del .pth sense extensió).
# De moment tots fan servir "trump"; quan cada usuari tingui el seu, canvia-ho aquí.
MODEL_RVC_PER_DEFECTE = "trump"
USUARI_A_MODEL_RVC = {
    "AFC": "trump",
    "ALL": "trump",
    "JQC": "trump",
    "LSV": "trump",
    "MCO": "trump",
    "MPS": "trump",
    "NBT": "trump",
    "PVM": "trump",
    "RCF": "trump",
    "XGR": "trump",
}
# ---------------------------------------------------------------------------


def find_index(model_name):
    """
    Troba el fitxer .index d'un model encara que no es digui igual
    (p.ex. 'added_IVF1927_Flat_nprobe_1_mi-test17_v2.index'). Igual que a clonacio-web.
    """
    for p in sorted(INDICES_DIR.glob("*.index")):
        stem = p.stem
        if (f"_{model_name}_" in stem
                or stem.endswith(f"_{model_name}")
                or stem.startswith(f"{model_name}_")
                or stem == model_name):
            return p
    return None


def model_rvc(usuari):
    """Retorna (nom_model, pth, index, error) per a un usuari."""
    nom = USUARI_A_MODEL_RVC.get(usuari, MODEL_RVC_PER_DEFECTE)
    pth = WEIGHTS_DIR / f"{nom}.pth"
    if not pth.is_file():
        return nom, None, None, f"no existeix {pth}"
    idx = find_index(nom)
    if idx is None:
        return nom, pth, None, f"no s'ha trobat cap .index per a '{nom}' a {INDICES_DIR}"
    return nom, pth, idx, None


def comprova_rvc():
    """Avisa (al terminal) si falta alguna cosa de RVC."""
    for p in (RVC_PYTHON, RVC_DIR / INFER_SCRIPT, WEIGHTS_DIR, INDICES_DIR):
        if not p.exists():
            print(f"AVÍS RVC: no existeix {p}")
    for nom in sorted(set(USUARI_A_MODEL_RVC.values()) | {MODEL_RVC_PER_DEFECTE}):
        err = model_rvc_nom(nom)
        if err:
            print(f"AVÍS RVC: {err}")


def model_rvc_nom(nom):
    if not (WEIGHTS_DIR / f"{nom}.pth").is_file():
        return f"no existeix {WEIGHTS_DIR / (nom + '.pth')}"
    if find_index(nom) is None:
        return f"no s'ha trobat cap .index per a '{nom}'"
    return None


def comprova_usuaris():
    """Avisa (al terminal) si falta alguna correspondència o si gènere/dialecte no quadren."""
    for u, (g, d) in USUARIS.items():
        spk = USUARI_A_PARLANT.get(u)
        if spk not in PARLANTS:
            print(f"AVÍS: l'usuari {u} no té cap parlant vàlid a USUARI_A_PARLANT")
        elif PARLANTS[spk][1:] != (g, d):
            nom, pg, pd = PARLANTS[spk]
            print(f"AVÍS: {u} ({g}) [{d}] està associat a {nom} ({pg}) [{pd}]")


# ===========================================================================
# MODE WORKER (s'executa amb el Python de venv-matxa-v2)
# ===========================================================================
def worker():
    # Tot el que imprimeixin les llibreries va a stderr (terminal);
    # stdout queda reservat per respondre a la web.
    resposta = sys.stdout
    sys.stdout = sys.stderr

    import os
    os.chdir(MATCHA_DIR)
    sys.path.insert(0, str(MATCHA_DIR))

    import soundfile as sf
    import torch
    from matcha.models.matcha_tts import MatchaTTS
    from matcha.text import text_to_sequence
    from matcha.utils.utils import intersperse
    from vocos import Vocos
    from vocos.spectral_ops import ISTFT

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[worker] Carregant models a {device}...", flush=True)
    model = MatchaTTS.from_pretrained(MATXA_MODEL, token_hf=None, device=device).to(device)
    vocoder = Vocos.from_pretrained(VOCODER_MODEL, device=device).to(device)
    istft = ISTFT(n_fft=1024, hop_length=256, win_length=1024, padding="same").to(device)
    print("[worker] Models carregats.", flush=True)
    resposta.write(json.dumps({"ok": True, "ready": True}) + "\n")
    resposta.flush()

    @torch.inference_mode()
    def sintetitza(text, spk_id, temperature, length_scale):
        x = torch.tensor(intersperse(text_to_sequence(text, [CLEANER]), 0),
                         dtype=torch.long, device=device)[None]
        x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
        spks = torch.tensor([spk_id], dtype=torch.long, device=device)
        out = model.synthesise(x, x_lengths, n_timesteps=N_TIMESTEPS,
                               temperature=temperature, spks=spks,
                               length_scale=length_scale,
                               sway_sampling_coef=SWAY_SAMPLING_COEF)
        mel = out["mel"]
        if DENOISE:
            _, spec = vocoder.decode(mel)
            _, spec_bias = vocoder.decode(torch.zeros_like(mel))
            spec = torch.view_as_real(spec)
            mag = torch.sqrt(spec.pow(2).sum(-1))
            mag_bias = torch.sqrt(torch.view_as_real(spec_bias).pow(2).sum(-1))
            mag = torch.clamp(mag - mag_bias * DENOISE_STRENGTH, 0.0)
            angle = torch.atan2(spec[..., -1], spec[..., 0])
            spec = torch.complex(mag * torch.cos(angle), mag * torch.sin(angle))
            audio = istft(spec)
        else:
            audio, _ = vocoder.decode(mel)
        return audio.cpu().squeeze().numpy()

    for linia in sys.stdin:
        try:
            p = json.loads(linia)
            wav = sintetitza(p["text"], int(p["spk"]), float(p["temperature"]), float(p["length_scale"]))
            Path(p["out"]).parent.mkdir(parents=True, exist_ok=True)
            sf.write(p["out"], wav, SAMPLE_RATE, "PCM_24")
            r = {"ok": True}
        except Exception as e:
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        resposta.write(json.dumps(r) + "\n")
        resposta.flush()


# ===========================================================================
# CLIENT DEL WORKER (a la web)
# ===========================================================================
class Sintetitzador:
    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def _engega(self):
        self.proc = subprocess.Popen(
            [str(MATXA_PYTHON), str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        r = self._llegeix()
        if not r.get("ready"):
            raise RuntimeError("el worker no s'ha pogut engegar")

    def _llegeix(self):
        linia = self.proc.stdout.readline()
        if not linia:
            self.proc = None
            raise RuntimeError("el procés de síntesi s'ha aturat (mira el terminal)")
        return json.loads(linia)

    def assegura(self):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._engega()

    def sintetitza(self, text, spk_id, desti, temperature=TEMPERATURE, length_scale=LENGTH_SCALE):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._engega()
            self.proc.stdin.write(json.dumps({"text": text, "spk": spk_id, "out": str(desti),
                                             "temperature": temperature, "length_scale": length_scale}) + "\n")
            self.proc.stdin.flush()
            r = self._llegeix()
        if not r["ok"]:
            raise RuntimeError(r["error"])


# ===========================================================================
# WEB (s'executa amb venv-web)
# ===========================================================================
def crea_app():
    from flask import Flask, render_template, request, send_from_directory, abort, jsonify

    app = Flask(__name__, template_folder=".")   # index.html al costat d'app.py
    synth = Sintetitzador()
    clone_lock = threading.Lock()   # només una clonació alhora (GPU/CPU)
    app.synth = synth

    def etiqueta(spk_id):
        nom, genere, dialecte = PARLANTS[spk_id]
        return f"{nom} ({genere}) [{dialecte}]"

    def etiqueta_usuari(u):
        genere, dialecte = USUARIS[u]
        return f"{u} ({genere}) [{dialecte}]"

    def llegeix_valor(camp, per_defecte, rang):
        """Llegeix un valor del formulari i el limita al rang del slider."""
        try:
            v = float(request.form.get(camp, per_defecte))
        except ValueError:
            v = per_defecte
        return min(max(v, rang["min"]), rang["max"])

    @app.route("/", methods=["GET", "POST"])
    def index():
        text = TEXT_PER_DEFECTE
        spk_id = PARLANT_PER_DEFECTE
        usuari = USUARI_PER_DEFECTE
        temperature, length_scale = TEMPERATURE, LENGTH_SCALE
        fitxer = error = info = None

        if request.method == "POST":
            text = request.form.get("text", "").strip()
            usuari = request.form.get("usuari", USUARI_PER_DEFECTE)
            if MOSTRAR_SLIDERS:
                temperature = llegeix_valor("temperature", TEMPERATURE, SLIDER_TEMPERATURE)
                length_scale = llegeix_valor("length_scale", LENGTH_SCALE, SLIDER_LENGTH_SCALE)
            spk_id = USUARI_A_PARLANT.get(usuari)
            if not text:
                error = "Cal escriure algun text."
            elif usuari not in USUARIS or spk_id not in PARLANTS:
                error = f"L'usuari {usuari} no existeix o no té parlant assignat."
                spk_id = PARLANT_PER_DEFECTE
            else:
                genere, dialecte = USUARIS[usuari]
                ara = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                fitxer = f"{usuari}-{genere}-{dialecte}-{ara}.wav".lower()
                info = f"{etiqueta_usuari(usuari)} → veu de {etiqueta(spk_id)}"
                try:
                    synth.sintetitza(text, spk_id, OUTPUT_DIR / fitxer, temperature, length_scale)
                except Exception as e:
                    error = f"Error en la síntesi: {e}"
                    fitxer = None

        parlants = [(i, etiqueta(i)) for i in PARLANTS]            # ordre del diccionari
        usuaris = [(u, etiqueta_usuari(u)) for u in sorted(USUARIS)]  # ordre alfabètic
        nom_rvc, _, idx_rvc, error_rvc = model_rvc(usuari)
        return render_template("index.html", text=text, parlants=parlants,
                               seleccionat=spk_id, fitxer=fitxer, error=error,
                               parlants_actiu=MOSTRAR_LLISTA_PARLANTS_ACTIVA,
                               usuaris=usuaris, usuari=usuari, info=info,
                               output_dir=OUTPUT_DIR, textos=TEXTOS_EXEMPLE,
                               sliders=MOSTRAR_SLIDERS, temperature=temperature,
                               length_scale=length_scale, rang_temp=SLIDER_TEMPERATURE,
                               rang_len=SLIDER_LENGTH_SCALE,
                               model_rvc=nom_rvc, index_rvc=idx_rvc.name if idx_rvc else None,
                               error_rvc=error_rvc)

    @app.route("/audio/<path:nom>")
    def audio(nom):
        """Serveix un wav de OUTPUT_DIR; amb ?download=1 força la descàrrega."""
        if not (OUTPUT_DIR / nom).is_file():
            abort(404)
        return send_from_directory(OUTPUT_DIR, nom,
                                   as_attachment=request.args.get("download") == "1")

    @app.get("/api/config")
    def api_config():
        """Pàgina de diagnòstic: rutes, si existeixen, i model RVC de cada usuari."""
        def info(p):
            return {"path": str(p), "exists": Path(p).exists()}
        usuaris = {}
        for u in sorted(USUARIS):
            nom, pth, idx, err = model_rvc(u)
            usuaris[u] = {"parlant": etiqueta(USUARI_A_PARLANT[u]) if USUARI_A_PARLANT.get(u) in PARLANTS else None,
                          "model_rvc": nom, "index": idx.name if idx else None, "error": err}
        return jsonify(
            app_py=str(Path(__file__).resolve()),
            output_dir=info(OUTPUT_DIR),
            matcha_dir=info(MATCHA_DIR), matxa_python=info(MATXA_PYTHON),
            rvc_dir=info(RVC_DIR), infer_script=info(RVC_DIR / INFER_SCRIPT),
            rvc_python=info(RVC_PYTHON),
            weights_dir=info(WEIGHTS_DIR), indices_dir=info(INDICES_DIR),
            pth_disponibles=sorted(p.name for p in WEIGHTS_DIR.glob("*.pth")),
            index_disponibles=sorted(p.name for p in INDICES_DIR.glob("*.index")),
            usuaris=usuaris,
        )

    @app.post("/api/clone")
    def api_clone():
        """Clona amb RVC el wav sintetitzat, amb el model de l'usuari (com a clonacio-web)."""
        data = request.get_json(silent=True) or {}
        fitxer = data.get("fitxer") or ""
        usuari = data.get("usuari") or ""

        # Validació: només noms de fitxer simples que existeixin a OUTPUT_DIR
        entrada = OUTPUT_DIR / fitxer
        if not fitxer or Path(fitxer).name != fitxer or not entrada.is_file():
            return jsonify(error=f"Fitxer desconegut: '{fitxer}'"), 400
        if usuari not in USUARIS:
            return jsonify(error=f"Usuari desconegut: '{usuari}'"), 400
        nom, pth, index_file, err = model_rvc(usuari)
        if err:
            return jsonify(error=err), 400

        out_name = f"{Path(fitxer).stem}-{nom}.wav"      # p.ex. jqc-h-cen-20260926_231826-trump.wav
        out_path = OUTPUT_DIR / out_name
        cmd = [str(RVC_PYTHON), INFER_SCRIPT, str(entrada), str(out_path), str(pth), str(index_file)]
        cmd_str = " ".join(cmd)

        if not clone_lock.acquire(blocking=False):
            return jsonify(error="Ja hi ha una clonació en curs. Espera que acabi."), 409
        try:
            print(f"\n>>> Executant (cwd={RVC_DIR}):\n{cmd_str}\n", flush=True)
            result = subprocess.run(cmd, cwd=RVC_DIR, capture_output=True, text=True,
                                    timeout=TIMEOUT_RVC)
        except FileNotFoundError as e:
            return jsonify(error=f"No es pot executar el Python del venv RVC: {e}", command=cmd_str), 500
        except subprocess.TimeoutExpired:
            return jsonify(error="El procés ha superat el temps màxim.", command=cmd_str), 504
        finally:
            clone_lock.release()

        print(result.stdout, result.stderr, sep="\n", flush=True)
        if result.returncode != 0 or not out_path.is_file():
            log = (result.stderr + "\n" + result.stdout)[-3000:]
            return jsonify(error=f"La clonació ha fallat (codi {result.returncode}).",
                           command=cmd_str, log=log), 500

        return jsonify(output=out_name, model=nom, index=index_file.name, command=cmd_str)

    return app


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        app = crea_app()
        comprova_usuaris()
        comprova_rvc()
        print("Carregant el model (només aquesta vegada)...")
        app.synth.assegura()
        app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
