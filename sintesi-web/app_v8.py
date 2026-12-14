"""
sintesi-web v8 — Síntesi i clonació de veu (TFM MTL - JQC): web Flask per fer síntesi (Matxa-TTS v2 multiaccent) i clonació (RVC) de veu.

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

Execució:
    source venv-web/bin/activate
    python app_v8.py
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
# L'ordre d'aquí és l'ordre de la llista. Afegeix, treu o canvia el que vulguis.
# Recorda que el model no llegeix xifres: escriu els números en lletres.
TEXTOS_EXEMPLE = {
    # --- Rock català ---
    # La lletra no hi és: enganxa-hi tu el fragment de la cançó.
    "Esperant l'autobús (Elèctrica Dharma)": (
        "Text provisional: enganxa aquí el fragment de la lletra d'Esperant l'autobús."
    ),
    "Canet Rock, 1975": (
        "L'estiu del setanta-cinc, milers de joves van omplir Canet de Mar per escoltar música "
        "en català tota la nit. Allà va començar una manera nova de viure el rock."
    ),
    "Elèctrica Dharma": (
        "Els germans Fortuny van ajuntar guitarres elèctriques, gralles i melodies populars. "
        "Elèctrica Dharma va demostrar que el rock i la tradició podien ballar junts, sense demanar permís a ningú."
    ),
    "Pau Riba": (
        "Pau Riba va obrir portes que semblaven tancades. Amb la seva psicodèlia lliure i desvergonyida, "
        "va ensenyar a tota una generació que en català també es podia cantar sense manual d'instruccions."
    ),
    "Sau, Boig per tu": (
        "Quan sonen els primers acords de Boig per tu, tot el públic calla i després canta. "
        "La cançó de Sau s'ha convertit en un himne que passa de pares a fills."
    ),
    "Sopa de Cabra": (
        "Des de Girona, Sopa de Cabra va portar el rock català als grans escenaris. La veu de Gerard Quintana "
        "i les guitarres potents van fer cantar l'Empordà a tot un país."
    ),
    "Els Pets, Bon dia": (
        "Els Pets, de Constantí, sempre han tingut el do de les cançons senzilles i directes. Bon dia és una "
        "d'aquelles tornades que et desperten el somriure abans del primer cafè."
    ),
    "Sangtraït": (
        "Sangtraït va demostrar que el heavy també parlava català. Des de la Jonquera, amb guitarres afilades "
        "i històries de bruixes i llegendes, van fer vibrar els pavellons dels anys noranta."
    ),
    "Lax'n'Busto": (
        "Lax'n'Busto, del Vendrell, va fer cançons amb melodies enganxoses i lletres properes. La veu de "
        "Pemi Fortuny encara ressona en moltes festes majors quan arriba la nit."
    ),
    "Els anys noranta": (
        "A principis dels noranta, el rock català omplia pavellons i places. Els joves es sabien les cançons "
        "de memòria i les cantaven als autobusos, als instituts i a les festes de poble."
    ),
    "Gossos": (
        "Els Gossos, de Manresa, van fer de les harmonies vocals la seva marca. Amb guitarres acústiques i veus "
        "que s'entrellacen, les seves cançons sonen com una conversa entre amics."
    ),
    "Brams": (
        "Brams cantava amb ràbia i amb humor. Les seves cançons de rock combatiu omplien les festes alternatives, "
        "on la gent saltava i cridava les tornades amb el puny ben alt."
    ),
    "Obrint Pas": (
        "Des del País Valencià, Obrint Pas va barrejar ska, punk i dolçaina. Els seus concerts eren una festa "
        "enèrgica i compromesa que omplia sales molt lluny de casa."
    ),
    "La Gossa Sorda": (
        "La Gossa Sorda va fer ballar milers de persones amb ska, rock i vent. Les seves lletres parlaven de la "
        "terra, del treball i de les ganes de canviar-ho tot."
    ),
    "Antònia Font": (
        "Des de Mallorca, Antònia Font va crear un univers propi d'astronautes, ciclistes i paisatges impossibles. "
        "Les seves cançons, delicades i estranyes, sonen com somnis dits en veu baixa."
    ),
    "Manel, Al mar!": (
        "Manel va arribar amb ukulele, contrabaix i històries quotidianes explicades amb ironia. Al mar! es va "
        "convertir de seguida en una cançó que tothom cantava a les nits d'estiu."
    ),
    "Mishima": (
        "Mishima, amb David Carabén al capdavant, fa un pop elegant i melancòlic. Les seves cançons parlen de la "
        "ciutat, de l'amor i del pas del temps amb una precisió gairebé literària."
    ),
    "Txarango": (
        "Txarango va sortir del carrer amb trompetes, percussió i ganes de festa. Les seves cançons, plenes de "
        "mestissatge i optimisme, conviden a ballar i a obrir les portes al món."
    ),
    "Oques Grasses (1)": (
        "Oques Grasses barreja pop, rock i reggae amb un humor tendre i desacomplexat. Les seves cançons sonen "
        "a estiu, a colla d'amics i a carreteres secundàries amb les finestres obertes."
    ),
    "Oques Grasses (2)": (
        "Quan Oques Grasses puja a l'escenari, el públic salta des de la primera cançó. La veu de Josep Montero "
        "i els vents fan que qualsevol concert acabi semblant una festa major."
    ),
    "Oques Grasses (3)": (
        "Les lletres d'Oques Grasses parlen de coses petites: un dinar llarg, una mirada, un dilluns sense ganes. "
        "Però dites amb aquell ritme alegre, semblen les coses més importants del món."
    ),
    "Buhos": (
        "Buhos fa rock festiu pensat per a les nits de festa major. Guitarres, vents i tornades fàcils que el "
        "públic canta de dalt a baix fins que surt el sol."
    ),
    "Doctor Prats": (
        "Doctor Prats, de Terrassa, va omplir places amb una barreja de rock, rumba i vents. La seva energia "
        "contagiosa fa que ningú es quedi quiet quan comença a sonar la trompeta."
    ),
    "Zoo": (
        "Des del País Valencià, Zoo combina rock, electrònica i rap amb lletres directes i combatives. Les seves "
        "cançons parlen de la terra, de les injustícies i de l'orgull de ser d'algun lloc."
    ),
    "Rock i llengua": (
        "El rock català no va ser només música. Va ser una manera de dir que la llengua del carrer també podia "
        "sonar forta, moderna i plena d'electricitat davant de milers de persones."
    ),
    "Festa major": (
        "A la festa major de qualsevol poble, quan s'acaba l'orquestra i comença el grup de rock, els joves "
        "s'apropen a l'escenari i la plaça es transforma en un riu de salts."
    ),
    "La primera guitarra": (
        "Molts músics recorden la primera guitarra comprada amb els estalvis d'un estiu. Assajaven en garatges "
        "i masies, amb amplificadors vells, somiant tocar algun dia davant d'un pavelló ple."
    ),
    "Cintes de casset": (
        "Les cintes de casset passaven de mà en mà, gravades de la ràdio i amb el principi de les cançons tallat. "
        "Així es van escampar els grans èxits del rock català."
    ),
    "Concerts d'estiu": (
        "Les nits d'estiu són per als concerts a l'aire lliure: gespa humida, una cervesa freda i una tornada "
        "que tothom canta abraçat, com si el temps s'hagués aturat."
    ),
    "Generacions": (
        "Avui, pares i fills comparteixen concerts. Els uns canten les cançons de Sau i Sopa de Cabra, els altres "
        "les d'Oques Grasses, i tots acaben ballant la mateixa tornada."
    ),
    # --- A l'estil de Josep Pla (textos originals, no són cites de l'autor) ---
    "Estil Pla: la cuina": (
        "La cuina d'aquest país és la cuina de les àvies: pacient, endreçada i sense ostentació. Un bon suquet "
        "de peix, fet a poc a poc, val més que tots els discursos dels restaurants de moda."
    ),
    "Estil Pla: els pagesos": (
        "El pagès empordanès parla poc i observa molt. Mira el cel abans de llevar-se, desconfia dels canvis "
        "sobtats i sap, per experiència antiga, que la terra no perdona la pressa."
    ),
    "Estil Pla: el mar": (
        "El mar de Calella, a primera hora del matí, té una quietud lletosa i fina. Les barques dormen a la "
        "sorra i l'aire fa olor de sal, de pi i de fum de llenya."
    ),
    "Estil Pla: la tramuntana": (
        "La tramuntana neteja el cel i posa els nervis a flor de pell. Quan bufa tres dies seguits, a l'Empordà "
        "tothom està d'un humor estrany, i ningú no se n'estranya."
    ),
    "Estil Pla: el dinar": (
        "Un dinar de diumenge a pagès és una cosa seriosa: escudella, carn d'olla, un porró de vi negre i una "
        "conversa lenta que s'allarga fins que el sol comença a baixar."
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
    "Josep_Pla_1": {"speaker": 12, "length_scale": 1.00, "pitch": 0},
    "Josep_Pla_2": {"speaker": 12, "length_scale": 1.00, "pitch": 0},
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
ORDENAR_SPEAKERS = False   # False: la llista surt en l'ordre d'aquí dalt; True: per ordre alfabètic
SPEAKER_PER_DEFECTE = next(iter(SPEAKERS))     # el primer del diccionari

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


def crea_app():
    from flask import Flask, render_template, request, send_from_directory, abort, jsonify

    app = Flask(__name__, template_folder=".")   # index.html al costat d'app_vXX.py
    synth = Sintetitzador()
    clonador = Clonador()
    app.synth = synth
    app.clonador = clonador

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
        text = TEXT_PER_DEFECTE
        speaker = SPEAKER_PER_DEFECTE
        fitxer = error = info = None
        clon = error_rvc = None

        if request.method == "POST":
            text = request.form.get("text", "").strip()
            speaker = request.form.get("speaker", SPEAKER_PER_DEFECTE)
            conf = SPEAKERS.get(speaker)
            if not text:
                error = "Cal escriure algun text."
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

        noms = sorted(SPEAKERS, key=str.lower) if ORDENAR_SPEAKERS else list(SPEAKERS)
        speakers = [(u, etiqueta_speaker(u)) for u in noms]
        ref = ref_audio(speaker)
        return render_template("index.html", text=text, textos=TEXTOS_EXEMPLE,
                               ref=ref.name if ref else None, ref_esperat=f"ref/{speaker}_ref.wav",
                               speakers=speakers, speaker=speaker,
                               fitxer=fitxer, error=error, info=info,
                               clon=clon, model_rvc=speaker,
                               pitch=SPEAKERS.get(speaker, {}).get("pitch", 0),
                               error_rvc=error_rvc)

    @app.route("/audio/<path:nom>")
    def audio(nom):
        """Serveix un wav clonat de OUTPUT_DIR; amb ?download=1 força la descàrrega."""
        if not (OUTPUT_DIR / nom).is_file():
            abort(404)
        return send_from_directory(OUTPUT_DIR, nom,
                                   as_attachment=request.args.get("download") == "1")

    @app.route("/ref-audio/<path:nom>")
    def ref_audio_route(nom):
        """Serveix un àudio de referència de ref/."""
        if not (REF_DIR / nom).is_file():
            abort(404)
        return send_from_directory(REF_DIR, nom)

    @app.route("/tmp-audio/<path:nom>")
    def tmp_audio(nom):
        """Serveix un wav de síntesi temporal (només per escoltar-lo, sense descàrrega)."""
        if not (TMP_DIR / nom).is_file():
            abort(404)
        return send_from_directory(TMP_DIR, nom)

    @app.get("/api/config")
    def api_config():
        """Pàgina de diagnòstic: rutes, si existeixen, i configuració de cada speaker."""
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
            speakers=speakers,
        )

    @app.post("/api/clone")
    def api_clone():
        """Clona un wav ja sintetitzat (no ho fa servir la pàgina; útil per a proves)."""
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
            print(f"Carregant RVC i el model '{SPEAKER_PER_DEFECTE}'...")
            try:
                app.clonador.precarrega(SPEAKER_PER_DEFECTE)
            except Exception as e:
                print(f"AVÍS RVC: no s'ha pogut precarregar ({e}); es tornarà a provar en clonar.")
        app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
