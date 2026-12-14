"""
sintesi-web v10 — Síntesi i clonació de veu (TFM MTL - JQC): web Flask per fer síntesi (Matxa-TTS v2 multiaccent) i clonació (RVC) de veu.

Funcionament:
  * La web (Flask) s'executa amb venv-web, que només necessita Flask.
  * En arrencar, engega aquest mateix fitxer en "mode worker" amb el Python de
    venv-matxa-v2: carrega Matxa i el vocoder UNA sola vegada.
  * També engega un segon worker amb el Python del venv de RVC (com infer_server.py):
    carrega RVC una sola vegada. Si el model ja és el carregat, no el torna a carregar.
  * El botó "Síntesi i clonació" fa les dues coses seguides amb la configuració de
    el speaker triat (diccionari SPEAKERS): parlant, length_scale, pitch i model RVC.
    La síntesi és temporal (TMP_DIR, s'esborra sola); només es desa la clonació (OUTPUT_DIR).
  * A sota de la clonació es mostra l'àudio de referència del speaker: ref/<speaker>_ref.wav.
  * Estil (v10): font Figtree i un estil net; títols 'Clonació XXX' i 'Referència XXX'.
  * Permisos (v9): Caddy fa l'autenticació (basic_auth) i passa l'usuari a Flask amb la
    capçalera X-Remote-User. Cada usuari veu els SPEAKERS_PUBLICS i el speaker privat que es diu
    com ell (AOL -> AOL). Els ADMINS ho veuen tot. Vegeu la configuració de Caddy més avall.

Execució:
    source venv-web/bin/activate
    python app_v10.py
    -> http://127.0.0.1:5000   (la primera càrrega dels models triga una mica)
"""
import datetime as dt
import json
import subprocess
import tempfile
import sys
import threading
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIGURACIÓ (canvia-ho aquí)
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path("/home/joan/rvc-no-gui/resultats")                # on es desen els .wav clonats
TMP_DIR = Path(tempfile.gettempdir()) / "sintesi-web"              # wav de síntesi (temporals, no es desen)
TMP_MAX_EDAT = 3600                                                 # segons: els temporals més vells s'esborren
REF_DIR = Path(__file__).resolve().parent / "ref"                   # àudios de referència: ref/BGR_ref.wav
MATCHA_DIR = Path("/home/joan/veu-catala/Matcha-TTS")               # projecte que ja funciona
MATXA_PYTHON = Path("/home/joan/veu-catala/venv-matxa-v2/bin/python")
MATXA_MODEL = "BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes"
VOCODER_MODEL = "projecte-aina/alvocat-vocos-22khz"
TEXT_PER_DEFECTE = "Bon dia, això és una prova de síntesi de veu en català."

# Textos d'exemple de la llista de la dreta: títol -> text.
TEXTOS_EXEMPLE = {
    "Esperant l'autobús (Elèctrica Dharma)": (
        "Olor de mar fonda al mig de les cuixes, no tinguis vergonya, sortim de la nit. És el sol que xiscla damunt les teulades, salvatges albades ens obren els ulls. Esperant l'autobús!"
    ),
    "La gent que estimo (Oques Grasses)": (
        "Porto amb mi les coses que em vas dir, el teu amor, el meu verí. Una part de tu em floreix a dins. El meu amor, el meu destí. Van plorant els núvols grisos, i ens fan enyorar el bon temps."
    ),
    "Llença't (Lax'n'Busto)": (
        "Caus a terra molt avall, creus que no te'n sortiràs, però amb els mesos te n'adones que tornes a començar. I a força de molt de caure i de tornar-te aixecar, veus que les coses no canvien però ja no ets qui eres abans."
    ),
    "Corren (Gossos)": (
        "És tard, no sé quina hora és, però és fosc fa estona. És fàcil veure que no hi ets ni un paper, ja poc importa. Poso els peus a terra, vull caminar, necessito despertar en un dia radiant. Encara em queda temps per descobrir tot allò que m'he amagat i que no m'he volgut dir."
    ),
    "Viure sense tu (Antònia Font)": (
        "I arriba un dia que la vida és un teatre que es diu felicitat. Primavera i trinaranjus amb qui més has estimat. Te regal sa meva vida i sense tu ja no me val."
    ),
    "Jenifer (Els Catarres)": (
        "Les ments estretes ens intenten parar els peus i repetirem la història de Julieta i Romeu. El temps ens donarà la raó, l'amor és superior a tot això."
    ),
    "Una lluna a l'aigua (Txarango)": (
        "Puja la música, la sala crida, som una mà a la deriva. Tenim foc a la sang, puja la música, crema la vida. Vine'm a buscar!"
    ),
    "El que hem menjat (Josep Pla)": (
        "En igualtat de condicions, prefereixo els pèsols a les faves. Estic convençut que en el nostre litoral es produeixen pèsols tan excel·lents que poden competir amb els millors del continent."
    ),
    "El Quadern Gris (Josep Pla)": (
        "A Palafrugell, i a tota la comarca, hi ha un nombre determinat de persones que tenen, haven dinat o havent sopat, una irresistible tendència a cantar-ne una. L'obsessió del gran àpat acabat en cançons és permanent en el país."
    ),
    "El pagès i el seu món (Josep Pla)": (
        "Els pagesos, entre el que pensen i el que diuen, entre el que diuen i el que fan, entre el que fan i el que pretenen obtenir, hi ha una manca de paral·lelisme irreparable."
    ),
}

# Paràmetres de síntesi (els mateixos per defecte que matxa_graphemes_alvocat_inference.py)
N_TIMESTEPS = 20
TEMPERATURE = 0.67     # variabilitat/expressivitat de la veu (igual per a tots els speakers)
SWAY_SAMPLING_COEF = -1.0
DENOISE = True
DENOISE_STRENGTH = 0.0025
CLEANER = "basic_cleaners"
SAMPLE_RATE = 22050    # fix: és la freqüència amb què s'han entrenat el model i el vocoder (alvocat-vocos-22khz)

# Speakers (parlants) del model Matxa: id -> (nom, gènere H/D, dialecte).
# Dialectes: CEN (central), NOC (nord-occidental), VAL (valencià), BAL (balear), SEP (septentrional)
SPEAKERS_MATXA = {
    0:  ("Quim",  "H", "BAL"),
    1:  ("Olga",  "D", "BAL"),
    2:  ("Grau",  "H", "CEN"),
    3:  ("Èlia",  "D", "CEN"),
    4:  ("Pere",  "H", "NOC"),
    5:  ("Emma",  "D", "NOC"),
    6:  ("Lluc",  "H", "VAL"),
    7:  ("Gina",  "D", "VAL"),
    8:  ("Arnau", "H", "VAL"),
    9:  ("Berta", "D", "VAL"),
    10: ("BM",    "H", "BAL"),
    11: ("CF",    "D", "CEN"),
    12: ("CM",    "H", "CEN"),
    13: ("Estel", "D", "NOC"),
    14: ("Jordi", "H", "SEP"),
    15: ("Laura", "D", "SEP"),
}

# Speakers. Cada speaker té un model RVC que es diu igual: AOL -> AOL.pth (i el seu .index).
#   speaker:      veu base de Matxa (índex de SPEAKERS_MATXA)
#   length_scale: velocitat de la síntesi (< 1 més ràpid, > 1 més lent)
#   pitch:        to de la clonació en semitons (f0_up_key de RVC)
SPEAKERS = {
    "MIC": {"speaker": 12, "length_scale": 1.20, "pitch": 16},
    "barrufets": {"speaker": 2, "length_scale": 0.90, "pitch": 16},
    "Jordi_Pujol": {"speaker": 12, "length_scale": 1.10, "pitch": 2},
    "Carme_Arcarazo": {"speaker": 3, "length_scale": 0.8, "pitch": 2},
    "Donald_Trump": {"speaker": 2, "length_scale": 1.00, "pitch": 4},
    "Josep_Pla_1": {"speaker": 12, "length_scale": 0.90, "pitch": 0},
    "Josep_Pla_2": {"speaker": 12, "length_scale": 0.90, "pitch": 0},
    "JQC_1": {"speaker": 12, "length_scale": 0.80, "pitch": 0},
    "JQC_2": {"speaker": 2, "length_scale": 0.90, "pitch": 0},
    "AOL": {"speaker": 13, "length_scale": 0.90, "pitch": 0},
    "EVI": {"speaker": 3, "length_scale": 0.80, "pitch": 4},
    "MAC": {"speaker": 11, "length_scale": 0.90, "pitch": -4},
    "BGR": {"speaker": 2, "length_scale": 1.00, "pitch": -4},
    "AND": {"speaker": 4, "length_scale": 0.90, "pitch": -4},
    "BRE": {"speaker": 7, "length_scale": 0.90, "pitch": -6},
    "JCV": {"speaker": 7, "length_scale": 0.90, "pitch": -4},
    "MJI": {"speaker": 12, "length_scale": 0.90, "pitch": -2},
    "MLO": {"speaker": 11, "length_scale": 1.00, "pitch": -2},
    "NTA": {"speaker": 11, "length_scale": 1.00, "pitch": -4},
    "PPO": {"speaker": 4, "length_scale": 1.00, "pitch": 2},
    "TLO": {"speaker": 4, "length_scale": 1.00, "pitch": -4},
    "PMG": {"speaker": 13, "length_scale": 1.00, "pitch": -4},
    "PQV": {"speaker": 2, "length_scale": 1.00, "pitch": 0},
    "RVR": {"speaker": 11, "length_scale": 1.00, "pitch": 2},
}
# --- Permisos ---
# Speakers públics: els veu tothom. La resta són privats: només els veu l'usuari que es diu igual.
SPEAKERS_PUBLICS = ["MIC", "barrufets", "Jordi_Pujol", "Carme_Arcarazo", "Donald_Trump",
                    "Josep_Pla_1", "Josep_Pla_2", "JQC_1", "JQC_2"]
ADMINS = {"joan"}          # usuaris que veuen tots els speakers (i les pàgines /api/...)
USUARI_LOCAL = "joan"      # usuari quan s'entra sense Caddy (http://127.0.0.1:5000); None = només públics
# Caddyfile (cal el header_up perquè Flask sàpiga qui s'ha autenticat):
#   joanillo.duckdns.org {
#       basic_auth {
#           joan $2a...
#           AOL  $2a...
#       }
#       reverse_proxy 127.0.0.1:5000 {
#           header_up X-Remote-User {http.auth.user.id}
#       }
#   }

ORDENAR_SPEAKERS = False   # False: la llista surt en l'ordre d'aquí dalt; True: per ordre alfabètic

# --- Clonació de veu (RVC) ---
RVC_DIR      = Path("/home/joan/rvc-no-gui/RVC")               # carpeta del projecte RVC
RVC_PYTHON   = Path("/home/joan/rvc-no-gui/venv/bin/python")
WEIGHTS_DIR  = RVC_DIR / "assets" / "weights"                  # fitxers .pth
INDICES_DIR  = RVC_DIR / "assets" / "indices"                  # fitxers .index
CARREGAR_RVC_EN_ARRENCAR = True     # True: carrega RVC + el model del primer speaker en engegar la web

# Paràmetres de vc_single comuns a tots els speakers (el pitch el posa cada speaker)
RVC_PARAMS = {
    "f0_method": "rmvpe",
    "index_rate": 0.75,
    "filter_radius": 3,
    "resample_sr": 0,
    "rms_mix_rate": 0.25,
    "protect": 0.33,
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


def model_rvc(speaker):
    """Retorna (nom_model, pth, index, error). El model es diu igual que el speaker."""
    pth = WEIGHTS_DIR / f"{speaker}.pth"
    if not pth.is_file():
        return speaker, None, None, f"no existeix {pth}"
    idx = find_index(speaker)
    if idx is None:
        return speaker, pth, None, f"no s'ha trobat cap .index per a '{speaker}' a {INDICES_DIR}"
    return speaker, pth, idx, None


def ref_audio(speaker):
    """Retorna el fitxer de referència del speaker (ref/<speaker>_ref.wav) o None.
    Si no el troba amb el nom exacte, el busca sense distingir majúscules."""
    exacte = REF_DIR / f"{speaker}_ref.wav"
    if exacte.is_file():
        return exacte
    objectiu = f"{speaker}_ref.wav".lower()
    for f in REF_DIR.glob("*.wav"):
        if f.name.lower() == objectiu:
            return f
    return None


def comprova_configuracio():
    """Avisa (al terminal) si falta alguna cosa: parlants, rutes de RVC, .pth o .index."""
    for p in (RVC_PYTHON, RVC_DIR / "infer" / "modules" / "vc" / "modules.py", WEIGHTS_DIR, INDICES_DIR):
        if not p.exists():
            print(f"AVÍS RVC: no existeix {p}")
    for u in SPEAKERS_PUBLICS:
        if u not in SPEAKERS:
            print(f"AVÍS: el speaker públic {u} no és a SPEAKERS")
    for u, conf in SPEAKERS.items():
        if conf.get("speaker") not in SPEAKERS_MATXA:
            print(f"AVÍS: el speaker {u} té una veu base de Matxa que no existeix: {conf.get('speaker')}")
        _, _, _, err = model_rvc(u)
        if err:
            print(f"AVÍS RVC ({u}): {err}")
        if ref_audio(u) is None:
            print(f"AVÍS: no hi ha àudio de referència per a {u} ({REF_DIR / (u + '_ref.wav')})")


def neteja_temporals():
    """Esborra els wav de síntesi temporals més vells de TMP_MAX_EDAT segons."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    limit = dt.datetime.now().timestamp() - TMP_MAX_EDAT
    for f in TMP_DIR.glob("*.wav"):
        try:
            if f.stat().st_mtime < limit:
                f.unlink()
        except OSError:
            pass


def reserva_stdout():
    """
    Tot el que imprimeixin les llibreries (fins i tot a nivell de C) va a stderr, és a dir,
    al terminal. Retorna un canal propi, l'stdout original, per respondre a la web.
    """
    import os
    resposta = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return resposta


def respon(resposta, r):
    resposta.write(json.dumps(r) + "\n")
    resposta.flush()


# ===========================================================================
# WORKER DE SÍNTESI (s'executa amb el Python de venv-matxa-v2)
# ===========================================================================
def worker():
    resposta = reserva_stdout()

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
    respon(resposta, {"ok": True, "ready": True})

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
        respon(resposta, r)


# ===========================================================================
# WORKER DE CLONACIÓ (s'executa amb el Python del venv de RVC; basat en infer_server.py)
# ===========================================================================
def worker_rvc():
    resposta = reserva_stdout()

    import os
    os.chdir(RVC_DIR)
    sys.path.insert(0, str(RVC_DIR))
    os.environ["weight_root"] = str(WEIGHTS_DIR)
    os.environ["rmvpe_root"] = str(RVC_DIR / "assets" / "rmvpe")
    os.environ["index_root"] = str(RVC_DIR / "assets" / "weights")
    os.environ["outside_index_root"] = str(RVC_DIR / "assets" / "weights")
    sys.argv = sys.argv[:1]          # Config() de RVC llegeix els arguments: que no vegi "--worker-rvc"

    import soundfile as sf
    from infer.modules.vc.modules import VC
    from configs.config import Config

    print("[rvc] Carregant RVC...", flush=True)
    vc = VC(Config())
    model_actual = None
    print("[rvc] Preparat.", flush=True)
    respon(resposta, {"ok": True, "ready": True})

    for linia in sys.stdin:
        try:
            p = json.loads(linia)
            model = p["model"]
            if model != model_actual:
                print(f"[rvc] Carregant model '{model}'...", flush=True)
                vc.get_vc(f"{model}.pth")
                model_actual = model
                print(f"[rvc] Model '{model}' carregat.", flush=True)
            if "in" not in p:                       # petició només per precarregar el model
                respon(resposta, {"ok": True})
                continue
            info, wav_opt = vc.vc_single(
                sid=0,
                input_audio_path=p["in"],
                f0_file=None,
                file_index=p.get("index") or "",
                file_index2="",
                **{**RVC_PARAMS, **p.get("params", {})},
            )
            if wav_opt is None or wav_opt[1] is None:
                raise RuntimeError(f"vc_single ha fallat: {info}")
            tgt_sr, audio_opt = wav_opt
            sf.write(p["out"], audio_opt, tgt_sr)
            r = {"ok": True}
        except Exception as e:
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        respon(resposta, r)


# ===========================================================================
# CLIENTS DELS WORKERS (a la web)
# ===========================================================================
class Worker:
    """Procés de fons que es queda viu; li enviem peticions JSON, una per línia."""

    def __init__(self, python, flag, nom):
        self.python, self.flag, self.nom = python, flag, nom
        self.proc = None
        self.lock = threading.Lock()

    def _engega(self):
        self.proc = subprocess.Popen(
            [str(self.python), str(Path(__file__).resolve()), self.flag],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        r = self._llegeix()
        if not r.get("ready"):
            raise RuntimeError(f"el procés de {self.nom} no s'ha pogut engegar")

    def _llegeix(self):
        linia = self.proc.stdout.readline()
        if not linia:
            self.proc = None
            raise RuntimeError(f"el procés de {self.nom} s'ha aturat (mira el terminal)")
        return json.loads(linia)

    def _viu(self):
        return self.proc is not None and self.proc.poll() is None

    def assegura(self):
        with self.lock:
            if not self._viu():
                self._engega()

    def peticio(self, dades):
        with self.lock:
            if not self._viu():
                self._engega()
            self.proc.stdin.write(json.dumps(dades) + "\n")
            self.proc.stdin.flush()
            r = self._llegeix()
        if not r["ok"]:
            raise RuntimeError(r["error"])
        return r


class Sintetitzador(Worker):
    def __init__(self):
        super().__init__(MATXA_PYTHON, "--worker", "síntesi")

    def sintetitza(self, text, spk_id, desti, length_scale, temperature=TEMPERATURE):
        self.peticio({"text": text, "spk": spk_id, "out": str(desti),
                      "temperature": temperature, "length_scale": length_scale})


class Clonador(Worker):
    def __init__(self):
        super().__init__(RVC_PYTHON, "--worker-rvc", "clonació")

    def precarrega(self, model):
        self.peticio({"model": model})

    def clona(self, entrada, sortida, model, index, pitch=0):
        self.peticio({"model": model, "in": str(entrada), "out": str(sortida),
                      "index": str(index) if index else "",
                      "params": {"f0_up_key": int(pitch)}})


# ===========================================================================
# WEB (s'executa amb venv-web)
# ===========================================================================
def etiqueta_speaker_matxa(spk_id):
    nom, genere, dialecte = SPEAKERS_MATXA[spk_id]
    return f"{nom} ({genere}) [{dialecte}]"


def etiqueta_speaker(u):
    """P.ex. 'AOL — Estel (D) [NOC]'."""
    spk = SPEAKERS[u].get("speaker")
    return f"{u} — {etiqueta_speaker_matxa(spk)}" if spk in SPEAKERS_MATXA else f"{u} — (speaker {spk}?)"


def speakers_visibles(usuari):
    """Speakers que pot veure un usuari, en l'ordre de SPEAKERS (o alfabètic)."""
    noms = sorted(SPEAKERS, key=str.lower) if ORDENAR_SPEAKERS else list(SPEAKERS)
    if usuari in ADMINS:
        return noms
    return [s for s in noms if s in SPEAKERS_PUBLICS or s == usuari]


def fitxer_permes(nom, usuari):
    """Un fitxer d'àudio (p.ex. 'aol-d-noc-...-rvc.wav' o 'AOL_ref.wav') només es pot servir
    si comença pel nom d'un speaker que l'usuari pot veure."""
    nom = nom.lower()
    return any(nom.startswith(s.lower() + "-") or nom == f"{s.lower()}_ref.wav"
               for s in speakers_visibles(usuari))


def crea_app():
    from flask import Flask, render_template, request, send_from_directory, abort, jsonify

    app = Flask(__name__, template_folder=".")   # index.html al costat d'app_vXX.py
    synth = Sintetitzador()
    clonador = Clonador()
    app.synth = synth
    app.clonador = clonador

    def usuari_actual():
        """Usuari autenticat per Caddy. Sense Caddy (accés local), USUARI_LOCAL.
        Retorna (usuari, ve_de_caddy)."""
        u = request.headers.get("X-Remote-User")
        if not u and request.authorization:          # per si Caddy no posa X-Remote-User
            u = request.authorization.username
        if u:
            return u, True
        return USUARI_LOCAL, False

    def clona(fitxer, speaker):
        """Clona amb RVC un wav de síntesi (de TMP_DIR) amb el model i el pitch del speaker.
        El resultat es desa a OUTPUT_DIR. Retorna (fitxer_sortida, index, segons)."""
        entrada = TMP_DIR / fitxer
        if not fitxer or Path(fitxer).name != fitxer or not entrada.is_file():
            raise ValueError(f"Fitxer desconegut: '{fitxer}'")
        if speaker not in SPEAKERS:
            raise ValueError(f"Speaker desconegut: '{speaker}'")
        model, _, index_file, err = model_rvc(speaker)
        if err:
            raise ValueError(err)
        pitch = SPEAKERS[speaker].get("pitch", 0)
        out_name = f"{Path(fitxer).stem}-rvc.wav"      # p.ex. aol-d-noc-20261213_221500-rvc.wav
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        t = dt.datetime.now()
        print(f">>> Clonant {fitxer} amb '{model}' ({index_file.name}), pitch {pitch}", flush=True)
        clonador.clona(entrada, OUTPUT_DIR / out_name, model, index_file, pitch)
        segons = round((dt.datetime.now() - t).total_seconds(), 1)
        print(f">>> Fet en {segons} s: {out_name}", flush=True)
        if not (OUTPUT_DIR / out_name).is_file():
            raise RuntimeError("la clonació no ha generat cap fitxer")
        return out_name, index_file.name, segons

    @app.route("/", methods=["GET", "POST"])
    def index():
        usuari, amb_caddy = usuari_actual()
        visibles = speakers_visibles(usuari)
        text = TEXT_PER_DEFECTE
        speaker = visibles[0] if visibles else None
        fitxer = error = info = None
        clon = error_rvc = None

        if request.method == "POST":
            text = request.form.get("text", "").strip()
            speaker = request.form.get("speaker", speaker)
            conf = SPEAKERS.get(speaker)
            if not text:
                error = "Cal escriure algun text."
            elif speaker not in visibles:
                error = f"No tens permís per fer servir el parlant {speaker}."
                speaker = visibles[0] if visibles else None
            elif conf is None or conf.get("speaker") not in SPEAKERS_MATXA:
                error = f"El speaker {speaker} no existeix o té una veu base de Matxa incorrecta."
            else:
                spk = conf["speaker"]
                length_scale = float(conf.get("length_scale", 1.0))
                _, genere, dialecte = SPEAKERS_MATXA[spk]
                ara = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                fitxer = f"{speaker}-{genere}-{dialecte}-{ara}.wav".lower()
                info = (f"{speaker} té com veu base {etiqueta_speaker_matxa(spk)} · "
                        f"length_scale: {length_scale:.2f}, temperature: {TEMPERATURE:.2f}")
                neteja_temporals()
                try:
                    synth.sintetitza(text, spk, TMP_DIR / fitxer, length_scale)
                except Exception as e:
                    error = f"Error en la síntesi: {e}"
                    fitxer = None
                if fitxer:
                    try:
                        clon, _, _ = clona(fitxer, speaker)
                    except Exception as e:
                        error_rvc = str(e)

        speakers = [(u, etiqueta_speaker(u)) for u in visibles]
        ref = ref_audio(speaker) if speaker else None
        return render_template("index.html", text=text, textos=TEXTOS_EXEMPLE,
                               usuari=usuari, amb_caddy=amb_caddy,
                               ref=ref.name if ref else None, ref_esperat=f"ref/{speaker}_ref.wav",
                               speakers=speakers, speaker=speaker,
                               fitxer=fitxer, error=error, info=info,
                               clon=clon, model_rvc=speaker,
                               pitch=SPEAKERS.get(speaker, {}).get("pitch", 0),
                               error_rvc=error_rvc)

    @app.route("/audio/<path:nom>")
    def audio(nom):
        """Serveix un wav clonat de OUTPUT_DIR; amb ?download=1 força la descàrrega."""
        if not fitxer_permes(nom, usuari_actual()[0]) or not (OUTPUT_DIR / nom).is_file():
            abort(404)
        return send_from_directory(OUTPUT_DIR, nom,
                                   as_attachment=request.args.get("download") == "1")

    @app.route("/ref-audio/<path:nom>")
    def ref_audio_route(nom):
        """Serveix un àudio de referència de ref/."""
        if not fitxer_permes(nom, usuari_actual()[0]) or not (REF_DIR / nom).is_file():
            abort(404)
        return send_from_directory(REF_DIR, nom)

    @app.route("/tmp-audio/<path:nom>")
    def tmp_audio(nom):
        """Serveix un wav de síntesi temporal (només per escoltar-lo, sense descàrrega)."""
        if not fitxer_permes(nom, usuari_actual()[0]) or not (TMP_DIR / nom).is_file():
            abort(404)
        return send_from_directory(TMP_DIR, nom)

    @app.route("/logout")
    def logout():
        """Si s'arriba aquí és que no hi ha Caddy al davant (accés local): no hi ha sessió a tancar."""
        return "No hi ha cap sessió per tancar (accés local, sense Caddy).", 200

    @app.get("/api/config")
    def api_config():
        """Pàgina de diagnòstic: rutes, si existeixen, i configuració de cada speaker (només ADMINS)."""
        if usuari_actual()[0] not in ADMINS:
            abort(403)
        def info(p):
            return {"path": str(p), "exists": Path(p).exists()}
        speakers = {}
        for u, conf in SPEAKERS.items():
            _, pth, idx, err = model_rvc(u)
            spk = conf.get("speaker")
            speakers[u] = {**conf,
                          "speaker_matxa": etiqueta_speaker_matxa(spk) if spk in SPEAKERS_MATXA else None,
                          "pth": pth.name if pth else None,
                          "index": idx.name if idx else None, "error": err,
                          "ref": ref_audio(u).name if ref_audio(u) else None}
        return jsonify(
            app_py=str(Path(__file__).resolve()),
            output_dir=info(OUTPUT_DIR), tmp_dir=info(TMP_DIR), ref_dir=info(REF_DIR),
            matcha_dir=info(MATCHA_DIR), matxa_python=info(MATXA_PYTHON),
            rvc_dir=info(RVC_DIR),
            rvc_modules=info(RVC_DIR / "infer" / "modules" / "vc" / "modules.py"),
            rvc_python=info(RVC_PYTHON),
            weights_dir=info(WEIGHTS_DIR), indices_dir=info(INDICES_DIR),
            temperature=TEMPERATURE,
            pth_disponibles=sorted(p.name for p in WEIGHTS_DIR.glob("*.pth")),
            index_disponibles=sorted(p.name for p in INDICES_DIR.glob("*.index")),
            speakers_publics=SPEAKERS_PUBLICS, admins=sorted(ADMINS),
            usuari=usuari_actual()[0],
            speakers=speakers,
        )

    @app.post("/api/clone")
    def api_clone():
        """Clona un wav ja sintetitzat (no ho fa servir la pàgina; útil per a proves; només ADMINS)."""
        if usuari_actual()[0] not in ADMINS:
            abort(403)
        data = request.get_json(silent=True) or {}
        try:
            out, idx, segons = clona(data.get("fitxer") or "", data.get("speaker") or "")
        except Exception as e:
            return jsonify(error=str(e)), 400
        return jsonify(output=out, index=idx, segons=segons)

    return app


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    elif "--worker-rvc" in sys.argv:
        worker_rvc()
    else:
        app = crea_app()
        comprova_configuracio()
        print("Carregant el model de síntesi (només aquesta vegada)...")
        app.synth.assegura()
        if CARREGAR_RVC_EN_ARRENCAR:
            primer = speakers_visibles(None)[0] if speakers_visibles(None) else next(iter(SPEAKERS))
            print(f"Carregant RVC i el model '{primer}'...")
            try:
                app.clonador.precarrega(primer)
            except Exception as e:
                print(f"AVÍS RVC: no s'ha pogut precarregar ({e}); es tornarà a provar en clonar.")
        app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
