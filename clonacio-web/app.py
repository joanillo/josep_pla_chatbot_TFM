"""
Servidor web mínim per a la interfície de clonació de veu.

Executa'l amb:   python app.py
I obre:          http://127.0.0.1:5000
Diagnòstic:      http://127.0.0.1:5000/api/config
"""
import subprocess
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

# ---------------------------------------------------------------------------
# CONFIGURACIÓ: ajusta aquestes rutes a la teva instal·lació
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR   = Path("/home/joan/veu-catala/rvc")       # carpeta on hi ha infer_cli.py
WEIGHTS_DIR = MODEL_DIR / "assets" / "weights"        # fitxers .pth
INDICES_DIR = MODEL_DIR / "assets" / "indices"        # fitxers .index
SAMPLES_DIR = BASE_DIR / "samples"                    # wav d'entrada
OUTPUT_DIR  = BASE_DIR / "python"                     # wav de sortida

# Python del venv on funciona el script de clonació (NO el del servidor web)
RVC_PYTHON   = Path("/home/joan/veu-catala/venv-rvc/bin/python")
INFER_SCRIPT = "infer_cli.py"
TIMEOUT_SEC  = 600                                    # temps màxim per clonació
# ---------------------------------------------------------------------------

app = Flask(__name__)
clone_lock = threading.Lock()   # només una clonació alhora (GPU/CPU)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def list_samples():
    return sorted(p.name for p in SAMPLES_DIR.glob("*.wav"))


def find_index(model_name):
    """
    Troba el fitxer .index d'un model, encara que no es digui igual.
    Exemple: model 'mi-test17' -> 'added_IVF1927_Flat_nprobe_1_mi-test17_v2.index'
    Busca el nom del model envoltat de '_' per evitar confusions
    (p.ex. que 'test1' no agafi l'índex de 'test17').
    """
    for p in sorted(INDICES_DIR.glob("*.index")):
        stem = p.stem
        if (f"_{model_name}_" in stem
                or stem.endswith(f"_{model_name}")
                or stem.startswith(f"{model_name}_")
                or stem == model_name):
            return p
    return None


def list_models():
    models = []
    for p in sorted(WEIGHTS_DIR.glob("*.pth")):
        idx = find_index(p.stem)
        models.append({"name": p.stem, "index": idx.name if idx else None})
    return models


def send_wav(folder, name):
    """Serveix un wav; amb ?download=1 força la descàrrega."""
    as_attachment = request.args.get("download") == "1"
    return send_from_directory(folder, name, as_attachment=as_attachment)


# ---------------------------- Rutes ----------------------------------------

@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/api/config")
def api_config():
    """Pàgina de diagnòstic: mostra rutes i si existeixen."""
    def info(p):
        return {"path": str(p), "exists": Path(p).exists()}
    return jsonify(
        model_dir=info(MODEL_DIR),
        infer_script=info(MODEL_DIR / INFER_SCRIPT),
        rvc_python=info(RVC_PYTHON),
        weights_dir=info(WEIGHTS_DIR),
        indices_dir=info(INDICES_DIR),
        samples_dir=info(SAMPLES_DIR),
        output_dir=info(OUTPUT_DIR),
        samples=list_samples(),
        models=list_models(),
    )


@app.get("/api/samples")
def api_samples():
    return jsonify(list_samples())


@app.get("/api/models")
def api_models():
    return jsonify(list_models())


@app.get("/audio/samples/<path:name>")
def audio_sample(name):
    return send_wav(SAMPLES_DIR, name)


@app.get("/audio/outputs/<path:name>")
def audio_output(name):
    return send_wav(OUTPUT_DIR, name)


@app.post("/api/clone")
def api_clone():
    data = request.get_json(silent=True) or {}
    sample = data.get("sample") or ""
    model = data.get("model") or ""

    # Validació: només acceptem noms que existeixen realment
    if sample not in list_samples():
        return jsonify(error=f"Sample desconegut: '{sample}'"), 400
    pth = WEIGHTS_DIR / f"{model}.pth"
    if not model or not pth.is_file():
        return jsonify(error=f"Model desconegut: '{model}'"), 400

    # Primer esbrinem quin és el fitxer .index d'aquest model
    index_file = find_index(model)
    if index_file is None:
        return jsonify(error=f"No s'ha trobat cap .index per al model '{model}' a {INDICES_DIR}"), 400

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_name = f"{Path(sample).stem}-{model}-{timestamp}.wav"
    out_path = OUTPUT_DIR / out_name

    cmd = [
        str(RVC_PYTHON), INFER_SCRIPT,
        str(SAMPLES_DIR / sample), str(out_path), str(pth), str(index_file),
    ]
    cmd_str = " ".join(cmd)

    if not clone_lock.acquire(blocking=False):
        return jsonify(error="Ja hi ha una clonació en curs. Espera que acabi."), 409
    try:
        print(f"\n>>> Executant (cwd={MODEL_DIR}):\n{cmd_str}\n", flush=True)
        result = subprocess.run(
            cmd, cwd=MODEL_DIR, capture_output=True, text=True, timeout=TIMEOUT_SEC
        )
    except FileNotFoundError as e:
        return jsonify(error=f"No es pot executar el Python del venv: {e}", command=cmd_str), 500
    except subprocess.TimeoutExpired:
        return jsonify(error="El procés ha superat el temps màxim.", command=cmd_str), 504
    finally:
        clone_lock.release()

    # Mostrem la sortida del script a la consola del servidor
    print(result.stdout, result.stderr, sep="\n", flush=True)

    if result.returncode != 0 or not out_path.is_file():
        log = (result.stderr + "\n" + result.stdout)[-3000:]
        return jsonify(error=f"La clonació ha fallat (codi {result.returncode}).",
                       command=cmd_str, log=log), 500

    return jsonify(output=out_name, index=index_file.name, command=cmd_str)


if __name__ == "__main__":
    # Flask només escolta en local: l'accés de fora passa per Caddy (HTTPS + contrasenya)
    # debug=False: el mode debug no s'ha d'obrir mai a la xarxa (permet executar codi)
    app.run(host="127.0.0.1", port=5000, debug=False)
