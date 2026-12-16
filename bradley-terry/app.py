"""
Prova d'escolta per parells amb referència (reference-based paired comparison)
per avaluar models de clonació de veu de Josep Pla.

Cada assaig: referència R (veu real) + mostres A i B (dos sistemes, mateix text).
L'oient tria A, B o "són iguals". L'anàlisi fa servir Bradley-Terry amb
empats (model de Davidson) — vegeu analisi.py.

Execució:  python app.py      (o: flask --app app run --host 0.0.0.0)
"""
import csv
import io
import os
import random
import secrets
import sqlite3
import time
import uuid
from itertools import combinations
from pathlib import Path

from flask import (Flask, Response, abort, g, redirect, render_template,
                   request, send_file, session, url_for)

import analisi

# --------------------------------------------------------------------------
# Configuració (variables d'entorn)
# --------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
AUDIO_DIR = Path(os.environ.get("AUDIO_DIR", BASE / "audio")).resolve()
REF_DIR = AUDIO_DIR / "referencies"
SIS_DIR = AUDIO_DIR / "sistemes"
DB_PATH = Path(os.environ.get("DB_PATH", BASE / "instance" / "vots.sqlite3"))
ADMIN_KEY = os.environ.get("ADMIN_KEY", "pla")
# Parells diferents per oient (0 = tots els possibles)
PARELLS_PER_OIENT = int(os.environ.get("PARELLS_PER_OIENT", "30"))
PREGUNTA = os.environ.get(
    "PREGUNTA",
    "Quina de les dues mostres s'assembla més a la veu de la referència?")
EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


# --------------------------------------------------------------------------
# Catàleg d'àudios
# --------------------------------------------------------------------------
def llista_audios(d: Path) -> dict:
    return {f.stem: f for f in sorted(d.iterdir())
            if f.is_file() and f.suffix.lower() in EXT}


def carrega_cataleg() -> dict:
    if not REF_DIR.is_dir() or not SIS_DIR.is_dir():
        raise SystemExit(f"Cal crear les carpetes {REF_DIR} i {SIS_DIR} (vegeu README.md).")
    sistemes = sorted(d.name for d in SIS_DIR.iterdir()
                      if d.is_dir() and not d.name.startswith("."))
    if len(sistemes) < 2:
        raise SystemExit("Calen almenys 2 sistemes dins de audio/sistemes/.")
    per_sis = {s: llista_audios(SIS_DIR / s) for s in sistemes}
    for s, fs in per_sis.items():
        if not fs:
            raise SystemExit(f"El sistema '{s}' no té cap àudio.")

    # Àncores: carpetes que comencen per "_" (p. ex. _pla_real). No cal que
    # tinguin el mateix text; si no hi ha la frase, se n'agafa una a l'atzar.
    clons = [s for s in sistemes if not s.startswith("_")]
    if not clons:
        raise SystemExit("Cal almenys un sistema que no sigui àncora.")
    totes = set().union(*(set(per_sis[s]) for s in clons))
    frases = sorted(set.intersection(*(set(per_sis[s]) for s in clons)))
    for s in clons:
        falten = totes - set(per_sis[s])
        if falten:
            print(f"[avís] '{s}' no té {len(falten)} frase(s) que sí tenen altres "
                  f"sistemes; només s'usaran les {len(frases)} comunes.")
    if not frases:
        raise SystemExit("No hi ha cap frase (nom de fitxer) comuna a tots els sistemes.")
    refs = llista_audios(REF_DIR)
    if not refs:
        raise SystemExit("No hi ha cap àudio de referència a audio/referencies/.")
    return {"sistemes": sistemes, "frases": frases, "per_sis": per_sis,
            "refs": {f.name: f for f in refs.values()}}


# --------------------------------------------------------------------------
# Base de dades
# --------------------------------------------------------------------------
ESQUEMA = """
CREATE TABLE IF NOT EXISTS oients(
    id TEXT PRIMARY KEY,
    alies TEXT,
    creat REAL,
    acabat REAL
);
CREATE TABLE IF NOT EXISTS assajos(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    oient TEXT NOT NULL REFERENCES oients(id),
    ordre INTEGER NOT NULL,
    sis_a TEXT NOT NULL,
    sis_b TEXT NOT NULL,
    fitxer_a TEXT NOT NULL,
    fitxer_b TEXT NOT NULL,
    ref TEXT NOT NULL,
    resposta TEXT CHECK (resposta IN ('A', 'B', '=')),
    temps REAL,                       -- segons des que es mostra l'assaig fins al vot
    respost REAL
);
CREATE INDEX IF NOT EXISTS ix_assajos_oient ON assajos(oient, ordre);
"""


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(ESQUEMA)
    con.commit()
    con.close()


def clau_secreta() -> str:
    p = DB_PATH.parent / "secret_key"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(secrets.token_hex(32))
    return p.read_text().strip()


# --------------------------------------------------------------------------
# Generació del pla de proves d'un oient
# --------------------------------------------------------------------------
def cicle_barrejat(xs):
    xs = list(xs)
    while True:
        random.shuffle(xs)
        yield from xs


def tria_fitxer(sistema: str, frase: str) -> str:
    fs = CAT["per_sis"][sistema]
    return frase if frase in fs else random.choice(list(fs))


def genera_pla(db, oient: str) -> int:
    parells = list(combinations(CAT["sistemes"], 2))
    if 0 < PARELLS_PER_OIENT < len(parells):
        # Prioritza els parells amb menys assajos fins ara -> cobertura equilibrada
        comptes = {}
        for a, b, n in db.execute(
                "SELECT sis_a, sis_b, COUNT(*) FROM assajos GROUP BY sis_a, sis_b"):
            k = tuple(sorted((a, b)))
            comptes[k] = comptes.get(k, 0) + n
        random.shuffle(parells)
        parells.sort(key=lambda p: comptes.get(tuple(sorted(p)), 0))
        parells = parells[:PARELLS_PER_OIENT]

    frases = cicle_barrejat(CAT["frases"])
    refs = cicle_barrejat(CAT["refs"])
    assajos = []
    for p in parells:
        a, b = p if random.random() < 0.5 else p[::-1]   # ordre A/B aleatori
        f = next(frases)
        assajos.append({"sis_a": a, "sis_b": b,
                        "fitxer_a": tria_fitxer(a, f), "fitxer_b": tria_fitxer(b, f),
                        "ref": next(refs)})
    random.shuffle(assajos)

    for ordre, t in enumerate(assajos):
        db.execute(
            "INSERT INTO assajos(oient, ordre, sis_a, sis_b, fitxer_a, fitxer_b, ref) "
            "VALUES (?,?,?,?,?,?,?)",
            (oient, ordre, t["sis_a"], t["sis_b"], t["fitxer_a"], t["fitxer_b"], t["ref"]))
    return len(assajos)


def progres(db, oient: str):
    fets, total = db.execute(
        "SELECT COUNT(resposta), COUNT(*) FROM assajos WHERE oient=?", (oient,)).fetchone()
    return fets, total


# --------------------------------------------------------------------------
# Aplicació
# --------------------------------------------------------------------------
init_db()
CAT = carrega_cataleg()
app = Flask(__name__)
app.secret_key = clau_secreta()
app.config["PERMANENT_SESSION_LIFETIME"] = 60 * 60 * 24 * 30


@app.teardown_appcontext
def tanca_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def oient_actual():
    oid = session.get("oient")
    if not oid:
        return None
    row = get_db().execute("SELECT * FROM oients WHERE id=?", (oid,)).fetchone()
    if row is None:
        session.pop("oient", None)
    return row


def es_admin() -> bool:
    if request.args.get("clau") == ADMIN_KEY:
        session["admin"] = True
    return bool(session.get("admin"))


@app.route("/")
def inici():
    o = oient_actual()
    fets = total = 0
    if o:
        fets, total = progres(get_db(), o["id"])
    n_parells = len(list(combinations(CAT["sistemes"], 2)))
    if PARELLS_PER_OIENT:
        n_parells = min(n_parells, PARELLS_PER_OIENT)
    n_prev = n_parells
    return render_template("inici.html", oient=o, fets=fets, total=total,
                           n_prev=n_prev, minuts=max(1, round(n_prev * 25 / 60)),
                           pregunta=PREGUNTA)


@app.post("/comenca")
def comenca():
    db = get_db()
    oid = uuid.uuid4().hex[:8]
    db.execute("INSERT INTO oients(id, alies, creat) VALUES (?,?,?)",
               (oid, request.form.get("alies", "").strip()[:80], time.time()))
    genera_pla(db, oid)
    db.commit()
    session.permanent = True
    session["oient"] = oid
    return redirect(url_for("prova"))


@app.post("/reprendre")
def reprendre():
    codi = request.form.get("codi", "").strip().lower()
    if get_db().execute("SELECT 1 FROM oients WHERE id=?", (codi,)).fetchone():
        session.permanent = True
        session["oient"] = codi
        return redirect(url_for("prova"))
    return render_template("inici.html", oient=None, error="No trobo aquest codi.",
                           n_prev=0, minuts=0, pregunta=PREGUNTA, fets=0, total=0)


@app.route("/prova")
def prova():
    o = oient_actual()
    if not o:
        return redirect(url_for("inici"))
    db = get_db()
    t = db.execute("SELECT * FROM assajos WHERE oient=? AND resposta IS NULL "
                   "ORDER BY ordre LIMIT 1", (o["id"],)).fetchone()
    if t is None:
        db.execute("UPDATE oients SET acabat=? WHERE id=? AND acabat IS NULL",
                   (time.time(), o["id"]))
        db.commit()
        return redirect(url_for("fi"))
    fets, total = progres(db, o["id"])
    return render_template("prova.html", t=t, fets=fets, total=total,
                           pregunta=PREGUNTA, codi=o["id"])


@app.route("/so/<int:tid>/<slot>")
def so(tid: int, slot: str):
    """Serveix l'àudio sense revelar el nom del sistema a la URL (prova cega)."""
    t = get_db().execute("SELECT * FROM assajos WHERE id=?", (tid,)).fetchone()
    if t is None or (t["oient"] != session.get("oient") and not session.get("admin")):
        abort(404)
    if slot == "r":
        path = CAT["refs"].get(t["ref"])
    elif slot == "a":
        path = CAT["per_sis"].get(t["sis_a"], {}).get(t["fitxer_a"])
    elif slot == "b":
        path = CAT["per_sis"].get(t["sis_b"], {}).get(t["fitxer_b"])
    else:
        abort(404)
    if path is None or not path.exists():
        abort(404)
    resp = send_file(path, conditional=True, max_age=0,
                     download_name=f"mostra_{slot}{path.suffix}")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/resposta")
def resposta():
    o = oient_actual()
    if not o:
        return redirect(url_for("inici"))
    r = request.form.get("resposta")
    if r not in ("A", "B", "="):
        abort(400)
    try:
        tid = int(request.form["tid"])
        temps = float(request.form.get("temps") or "nan")
    except (KeyError, ValueError):
        abort(400)
    db = get_db()
    db.execute("UPDATE assajos SET resposta=?, temps=?, respost=? "
               "WHERE id=? AND oient=? AND resposta IS NULL",
               (r, temps, time.time(), tid, o["id"]))
    db.commit()
    return redirect(url_for("prova"))


@app.route("/fi")
def fi():
    return render_template("fi.html")


@app.route("/resultats")
def resultats():
    if not es_admin():
        abort(403)
    exclou = set(request.args.getlist("exclou"))
    n_boot = max(0, min(5000, request.args.get("bootstrap", 500, type=int)))
    vots = analisi.llegeix_vots(DB_PATH)
    res = analisi.analitza(vots, CAT["sistemes"], exclou=exclou, n_boot=n_boot)
    return render_template("resultats.html", r=res, exclou=exclou, n_boot=n_boot,
                           pregunta=PREGUNTA, grafica=analisi.grafica_svg(res["ranking"]))


@app.route("/grafica.svg")
def grafica():
    """La mateixa gràfica, per descarregar (admet ?exclou=...&bootstrap=...)."""
    if not es_admin():
        abort(403)
    exclou = set(request.args.getlist("exclou"))
    n_boot = max(0, min(5000, request.args.get("bootstrap", 500, type=int)))
    res = analisi.analitza(analisi.llegeix_vots(DB_PATH), CAT["sistemes"],
                           exclou=exclou, n_boot=n_boot)
    return Response(analisi.grafica_svg(res["ranking"]), mimetype="image/svg+xml",
                    headers={"Content-Disposition": "attachment; filename=similitud_bt.svg"})


@app.route("/resultats.csv")
def resultats_csv():
    if not es_admin():
        abort(403)
    vots = analisi.llegeix_vots(DB_PATH)
    buf = io.StringIO()
    if vots:
        w = csv.DictWriter(buf, fieldnames=list(vots[0].keys()))
        w.writeheader()
        w.writerows(vots)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=vots.csv"})


if __name__ == "__main__":
    print(f"Sistemes: {CAT['sistemes']}")
    print(f"Frases comunes: {len(CAT['frases'])} · Referències: {len(CAT['refs'])}")
    print(f"Resultats: http://localhost:5000/resultats?clau={ADMIN_KEY}")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
