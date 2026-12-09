"""
sintesi-web — petita web Flask per generar veu amb Matxa-TTS v2 multiaccent.

La síntesi la fa l'script que ja funciona (matxa_graphemes_alvocat_inference.py),
executat amb el Python del seu propi entorn (venv-matxa-v2). Aquest entorn
(venv-web) només necessita Flask.

Execució:
    source venv-web/bin/activate
    python app.py
    -> http://127.0.0.1:5000
"""
import datetime as dt
import shutil
import subprocess
import tempfile
from pathlib import Path

from flask import Flask, render_template, request, send_from_directory, abort

# ---------------------------------------------------------------------------
# CONFIGURACIÓ (canvia-ho aquí)
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path("/home/joan/projectes/output")                   # on es desen els .wav
MATCHA_DIR = Path("/home/joan/veu-catala/Matcha-TTS")               # projecte que ja funciona
MATXA_PYTHON = Path("/home/joan/veu-catala/venv-matxa-v2/bin/python")
SCRIPT = "matxa_graphemes_alvocat_inference.py"
MATXA_MODEL = "BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes"
VOCODER_MODEL = "projecte-aina/alvocat-vocos-22khz"
TEXT_PER_DEFECTE = "Bon dia, això és una prova de síntesi de veu en català."

# Paràmetres de síntesi (els valors per defecte de l'script)
TEMPERATURE = 0.70
LENGTH_SCALE = 0.9
N_TIMESTEPS = 20

# Parlants: id -> (nom, gènere H/D, dialecte)
# Dialectes: BAL (balear), CEN (central), NOC (nord-occidental), VAL (valencià), SEP (septentrional)
# ATENCIÓ: revisa aquests índexs; si algun no quadra, només cal canviar el número de l'esquerra.
PARLANTS = {
    0:  ("Quim",  "H", "BAL"),
    1:  ("Olga",  "D", "BAL"),
    2:  ("Grau",  "H", "CEN"),
    3:  ("Èlia",  "D", "CEN"),
    4:  ("Pere",  "H", "NOC"),
    5:  ("Emma",  "D", "NOC"),
    6:  ("Gina",  "D", "VAL"),
    7:  ("Lluc",  "H", "VAL"),
    8:  ("Arnau", "H", "VAL"),
    9:  ("Berta", "D", "VAL"),
    10: ("BM",    "H", "BAL"),
    11: ("CF",    "D", "CEN"),
    12: ("CM",    "H", "CEN"),
    13: ("Estel", "D", "NOC"),
    14: ("Laura", "D", "SEP"),
    15: ("Jordi", "H", "SEP"),
}
# ---------------------------------------------------------------------------

app = Flask(__name__, template_folder=".")   # index.html al costat d'app.py


def etiqueta(spk_id):
    nom, genere, dialecte = PARLANTS[spk_id]
    return f"{nom} ({genere}) [{dialecte}]"


def sintetitzar(text, spk_id, desti):
    """Executa l'script de Matxa i mou el wav resultant a `desti`."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            str(MATXA_PYTHON), SCRIPT, MATXA_MODEL, VOCODER_MODEL,
            "--output_path", tmp,
            "--text_input", text,
            "--speaker_id", str(spk_id),
            "--temperature", str(TEMPERATURE),
            "--length_scale", str(LENGTH_SCALE),
            "--num_timesteps_cfm", str(N_TIMESTEPS),
        ]
        res = subprocess.run(cmd, cwd=MATCHA_DIR, capture_output=True, text=True)
        wav = Path(tmp) / f"spk_{spk_id}" / "synth.wav"   # on el desa l'script
        if res.returncode != 0 or not wav.is_file():
            raise RuntimeError(res.stderr.strip().splitlines()[-1] if res.stderr.strip()
                               else f"l'script ha acabat amb codi {res.returncode}")
        desti.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(wav), desti)


@app.route("/", methods=["GET", "POST"])
def index():
    text = TEXT_PER_DEFECTE
    spk_id = 1
    fitxer = error = None

    if request.method == "POST":
        text = request.form.get("text", "").strip()
        spk_id = int(request.form.get("parlant", 1))
        if not text:
            error = "Cal escriure algun text."
        elif spk_id not in PARLANTS:
            error = "Parlant desconegut."
        else:
            nom, genere, dialecte = PARLANTS[spk_id]
            ara = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            fitxer = f"{nom}-{genere}-{dialecte}-{ara}.wav".lower()
            try:
                sintetitzar(text, spk_id, OUTPUT_DIR / fitxer)
            except Exception as e:
                error = f"Error en la síntesi: {e}"
                fitxer = None

    parlants = [(i, etiqueta(i)) for i in sorted(PARLANTS)]
    return render_template("index.html", text=text, parlants=parlants,
                           seleccionat=spk_id, fitxer=fitxer, error=error,
                           output_dir=OUTPUT_DIR)


@app.route("/audio/<path:nom>")
def audio(nom):
    if not (OUTPUT_DIR / nom).is_file():
        abort(404)
    return send_from_directory(OUTPUT_DIR, nom)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
