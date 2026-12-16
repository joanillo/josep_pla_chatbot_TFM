"""
Anàlisi de la prova de comparació per parells amb el model de Bradley-Terry
amb empats (extensió de Davidson, 1970).

Cada sistema i té una força theta_i. Per a un parell (i, j):

    P(i guanya) = e^ti / D
    P(j guanya) = e^tj / D
    P(empat)    = nu * e^((ti+tj)/2) / D
    D = e^ti + e^tj + nu * e^((ti+tj)/2)

Si no hi ha empat, P(i guanya | no empat) = sigmoid(ti - tj): és exactament el
Bradley-Terry clàssic. El paràmetre nu mesura la tendència a dir "iguals":
entre dos sistemes idèntics, P(empat) = nu / (2 + nu).

Ús des de la línia d'ordres:
    python analisi.py [instance/vots.sqlite3] [--bootstrap 1000] [--exclou id1,id2] [--csv sortida.csv]
"""
import argparse
import sqlite3
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize

VALOR = {"A": 1.0, "B": 0.0, "=": 0.5}


def llegeix_vots(db_path):
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT a.id, a.oient, o.alies, a.ordre, "
        "a.sis_a, a.sis_b, a.fitxer_a, a.fitxer_b, a.ref, "
        "a.resposta, a.temps, a.respost "
        "FROM assajos a JOIN oients o ON o.id = a.oient "
        "WHERE a.resposta IS NOT NULL ORDER BY a.oient, a.ordre").fetchall()
    con.close()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------
# Ajust per màxima versemblança
# --------------------------------------------------------------------------
def ajusta(n, I, J, R, reg=0.01):
    """Retorna (theta centrada, nu). R: 1 = guanya i, 0 = guanya j, 0.5 = empat.
    reg: petita penalització L2 que evita divergències (p. ex. un sistema que
    no perd mai) i fixa l'escala."""
    I = np.asarray(I, int)
    J = np.asarray(J, int)
    R = np.asarray(R, float)
    T = (R == 0.5).astype(float)

    def f(x):
        th, ln = x[:n], x[n]
        a, b = th[I], th[J]
        h = 0.5 * (a + b)
        m = np.maximum(a, b)
        ea, eb, et = np.exp(a - m), np.exp(b - m), np.exp(ln + h - m)
        D = ea + eb + et
        logD = m + np.log(D)
        pa, pb, pt = ea / D, eb / D, et / D
        # log-versemblança: R*a + (1-R)*b + T*ln - logD  (val per guanys i empats)
        ll = R * a + (1 - R) * b + T * ln - logD
        nll = -ll.sum() + reg * np.dot(th, th)
        ga = R - pa - 0.5 * pt
        gb = (1 - R) - pb - 0.5 * pt
        grad = np.zeros(n + 1)
        np.add.at(grad, I, -ga)
        np.add.at(grad, J, -gb)
        grad[n] = -(T - pt).sum()
        grad[:n] += 2 * reg * th
        return nll, grad

    x0 = np.zeros(n + 1)
    x0[n] = np.log(0.5)
    res = minimize(f, x0, jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] * n + [(-12.0, 5.0)])
    th = res.x[:n] - res.x[:n].mean()
    return th, float(np.exp(res.x[n]))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------
# Anàlisi completa
# --------------------------------------------------------------------------
def analitza(vots, sistemes, exclou=(), n_boot=500, reg=0.01, seed=0):
    exclou = set(exclou)
    tots_vots = vots
    tots_oients = sorted({v["oient"] for v in vots})
    vots = [v for v in vots if v["oient"] not in exclou]
    sistemes = list(sistemes)
    idx = {s: k for k, s in enumerate(sistemes)}
    vots = [v for v in vots if v["sis_a"] in idx and v["sis_b"] in idx]
    n = len(sistemes)

    I = np.array([idx[v["sis_a"]] for v in vots], int)
    J = np.array([idx[v["sis_b"]] for v in vots], int)
    R = np.array([VALOR[v["resposta"]] for v in vots], float)
    O = np.array([v["oient"] for v in vots])

    # Recomptes per sistema i matriu de parells (perspectiva de la fila)
    G, E, P = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    mat = np.zeros((n, n, 3), int)  # [i, j] = (guanys i, empats, guanys j)
    for i, j, r in zip(I, J, R):
        if r == 1:
            G[i] += 1; P[j] += 1; mat[i, j, 0] += 1; mat[j, i, 2] += 1
        elif r == 0:
            G[j] += 1; P[i] += 1; mat[i, j, 2] += 1; mat[j, i, 0] += 1
        else:
            E[i] += 1; E[j] += 1; mat[i, j, 1] += 1; mat[j, i, 1] += 1
    N = G + E + P

    resultat = {"sistemes": sistemes, "n_vots": len(vots),
                "oients_inclosos": sorted(set(O.tolist())), "tots_oients": tots_oients,
                "taxa_empats": float((R == 0.5).mean()) if len(R) else 0.0,
                "ranking": [], "matriu": None, "per_oient": [], "nu": None,
                "p_empat_iguals": None, "n_boot_efectiu": 0}
    if len(vots) == 0:
        return resultat

    th, nu = ajusta(n, I, J, R, reg)
    resultat["nu"] = nu
    resultat["p_empat_iguals"] = nu / (2 + nu)

    # Bootstrap per oients (remostreig d'oients amb reemplaçament)
    lo = hi = np.full(n, np.nan)
    p_millor = np.full(n, np.nan)
    oients = sorted(set(O.tolist()))
    if n_boot > 0 and len(oients) >= 2:
        rng = np.random.default_rng(seed)
        grups = {o: np.flatnonzero(O == o) for o in oients}
        mostres = np.empty((n_boot, n))
        for b in range(n_boot):
            tria = rng.choice(len(oients), size=len(oients), replace=True)
            sel = np.concatenate([grups[oients[k]] for k in tria])
            mostres[b], _ = ajusta(n, I[sel], J[sel], R[sel], reg)
        lo, hi = np.percentile(mostres, [2.5, 97.5], axis=0)
        p_millor = np.bincount(mostres.argmax(axis=1), minlength=n) / n_boot
        resultat["n_boot_efectiu"] = n_boot

    ordre = np.argsort(-th)
    for rank, k in enumerate(ordre, 1):
        resultat["ranking"].append({
            "rank": rank, "nom": sistemes[k], "ancora": sistemes[k].startswith("_"),
            "theta": float(th[k]), "lo": float(lo[k]), "hi": float(hi[k]),
            "p_millor": float(p_millor[k]),
            "p_vs_mitjana": float(sigmoid(th[k])),
            "g": int(G[k]), "e": int(E[k]), "p": int(P[k]), "n": int(N[k]),
            "puntuacio": float((G[k] + 0.5 * E[k]) / N[k]) if N[k] else float("nan"),
        })
    valors = np.concatenate([th, lo[~np.isnan(lo)], hi[~np.isnan(hi)]])
    marge = 0.1 * (valors.max() - valors.min() + 1e-9)
    resultat["escala"] = (float(valors.min() - marge), float(valors.max() + marge))
    resultat["matriu"] = {
        "noms": [sistemes[k] for k in ordre],
        "files": [[tuple(int(x) for x in mat[i, j]) for j in ordre] for i in ordre],
        "p_model": [[float(sigmoid(th[i] - th[j])) for j in ordre] for i in ordre],
    }
    # Les estadístiques per oient inclouen també els exclosos
    resultat["per_oient"] = estadistiques_oients(tots_vots, exclou)
    return resultat


def guanyador(v):
    r = v["resposta"]
    return "=" if r == "=" else (v["sis_a"] if r == "A" else v["sis_b"])


def estadistiques_oients(vots, exclou=()):
    per = defaultdict(list)
    for v in vots:
        per[v["oient"]].append(v)
    sortida = []
    for oid, vs in sorted(per.items()):
        temps = [v["temps"] for v in vs if v["temps"] is not None and v["temps"] == v["temps"]]
        anc = [v for v in vs if v["sis_a"].startswith("_") != v["sis_b"].startswith("_")]
        # L'àncora "perd" quan l'oient prefereix el clon a la veu real
        anc_perd = sum(guanyador(v) != "=" and not guanyador(v).startswith("_") for v in anc)
        sortida.append({
            "id": oid, "alies": vs[0]["alies"] or "", "n": len(vs),
            "empats": sum(v["resposta"] == "=" for v in vs) / len(vs),
            "temps_mediana": float(np.median(temps)) if temps else float("nan"),
            "ancora_perd": anc_perd, "ancora_n": len(anc),
            "exclos": oid in exclou,
        })
    return sortida


# --------------------------------------------------------------------------
# Gràfica (SVG, sense dependències)
# --------------------------------------------------------------------------
def _pas_marques(amplada):
    for pas in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5):
        if amplada / pas <= 8:
            return pas
    return 10


def grafica_svg(ranking, titol="Similitud amb la veu de referència",
                etiqueta="Puntuació Bradley-Terry (θ)"):
    """Barres horitzontals amb la θ de cada sistema, de millor a pitjor.
    El millor clon en blau fosc; les àncores (_nom) en gris; IC 95 % si n'hi ha."""
    from html import escape
    if not ranking:
        return ""
    W, alt_barra, sep = 760, 30, 12
    marge_e = max(70, 8 * max(len(s["nom"]) for s in ranking) + 20)
    marge_d, dalt, baix = 30, 46, 62
    H = dalt + len(ranking) * (alt_barra + sep) + baix

    te_ic = all(s["lo"] == s["lo"] for s in ranking)
    vals = [0.0] + [s["theta"] for s in ranking]
    if te_ic:
        vals += [s["lo"] for s in ranking] + [s["hi"] for s in ranking]
    x0, x1 = min(vals), max(vals)
    marge = 0.18 * (x1 - x0 or 1)
    x0, x1 = x0 - marge, x1 + marge

    def X(v):
        return marge_e + (v - x0) / (x1 - x0) * (W - marge_e - marge_d)

    millor_clon = next((s["nom"] for s in ranking if not s["ancora"]), None)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
         f'width="100%" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#fff"/>',
         f'<text x="{W / 2}" y="28" text-anchor="middle" font-size="18" fill="#222">{escape(titol)}</text>']

    eix_y = H - baix + 6
    pas = _pas_marques(x1 - x0)
    v = np.ceil(x0 / pas) * pas
    while v <= x1 + 1e-9:
        xv = X(v)
        o.append(f'<line x1="{xv:.1f}" y1="{eix_y}" x2="{xv:.1f}" y2="{eix_y + 5}" stroke="#333"/>')
        txt = f"{v:.2f}".rstrip("0").rstrip(".") if pas < 1 else f"{v:.1f}"
        txt = txt.replace("-", "−")
        o.append(f'<text x="{xv:.1f}" y="{eix_y + 20}" text-anchor="middle" font-size="13" fill="#333">{txt}</text>')
        v += pas
    o.append(f'<line x1="{marge_e}" y1="{eix_y}" x2="{W - marge_d}" y2="{eix_y}" stroke="#333"/>')
    o.append(f'<line x1="{marge_e}" y1="{dalt - 8}" x2="{marge_e}" y2="{eix_y}" stroke="#333"/>')
    o.append(f'<text x="{(marge_e + W - marge_d) / 2}" y="{H - 14}" text-anchor="middle" '
             f'font-size="14" fill="#222">{escape(etiqueta)}</text>')
    o.append(f'<line x1="{X(0):.1f}" y1="{dalt - 8}" x2="{X(0):.1f}" y2="{eix_y}" stroke="#777"/>')

    for k, s in enumerate(ranking):
        y = dalt + k * (alt_barra + sep)
        cy = y + alt_barra / 2
        color = "#bdbdbd" if s["ancora"] else ("#2a5f8f" if s["nom"] == millor_clon else "#8aa9c8")
        xa, xb = sorted((X(0), X(s["theta"])))
        o.append(f'<rect x="{xa:.1f}" y="{y}" width="{max(xb - xa, 1):.1f}" height="{alt_barra}" fill="{color}"/>')
        o.append(f'<line x1="{marge_e - 5}" y1="{cy}" x2="{marge_e}" y2="{cy}" stroke="#333"/>')
        estil = ' font-style="italic"' if s["ancora"] else ""
        o.append(f'<text x="{marge_e - 9}" y="{cy + 5}" text-anchor="end" font-size="14" fill="#222"{estil}>'
                 f'{escape(s["nom"])}</text>')
        extrem = s["theta"]
        if te_ic:
            xl, xh = X(s["lo"]), X(s["hi"])
            o.append(f'<line x1="{xl:.1f}" y1="{cy}" x2="{xh:.1f}" y2="{cy}" stroke="#444" stroke-width="1.2"/>')
            for xc in (xl, xh):
                o.append(f'<line x1="{xc:.1f}" y1="{cy - 5}" x2="{xc:.1f}" y2="{cy + 5}" stroke="#444" stroke-width="1.2"/>')
            extrem = s["hi"] if s["theta"] >= 0 else s["lo"]
        txt = f"{s['theta']:.2f}".replace("-", "−")
        if s["theta"] >= 0:
            o.append(f'<text x="{X(extrem) + 7:.1f}" y="{cy + 4.5}" font-size="13" fill="#222">{txt}</text>')
        else:
            o.append(f'<text x="{X(extrem) - 7:.1f}" y="{cy + 4.5}" text-anchor="end" font-size="13" fill="#222">{txt}</text>')
    o.append("</svg>")
    return "\n".join(o)


# --------------------------------------------------------------------------
# Línia d'ordres
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db", nargs="?", default="instance/vots.sqlite3")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--exclou", default="", help="ids d'oients separats per comes")
    ap.add_argument("--csv", help="desa el rànquing en CSV")
    a = ap.parse_args()

    vots = llegeix_vots(a.db)
    if not vots:
        sys.exit("Encara no hi ha vots.")
    sistemes = sorted({v["sis_a"] for v in vots} | {v["sis_b"] for v in vots})
    exclou = {x for x in a.exclou.split(",") if x}
    r = analitza(vots, sistemes, exclou=exclou, n_boot=a.bootstrap)

    print(f"Vots: {r['n_vots']} · Oients: {len(r['oients_inclosos'])} · "
          f"Empats: {r['taxa_empats']:.1%} · nu = {r['nu']:.3f}\n")
    cap = f"{'#':>2}  {'sistema':<28}{'theta':>7}  {'IC 95%':>16}  {'P(millor)':>9}  {'G-E-P':>11}  {'punt.':>6}"
    print(cap)
    print("-" * len(cap))
    for s in r["ranking"]:
        ic = f"[{s['lo']:+.2f}, {s['hi']:+.2f}]" if s["lo"] == s["lo"] else "—"
        pm = f"{s['p_millor']:.1%}" if s["p_millor"] == s["p_millor"] else "—"
        print(f"{s['rank']:>2}  {s['nom']:<28}{s['theta']:>+7.2f}  {ic:>16}  {pm:>9}  "
              f"{s['g']:>3}-{s['e']:>2}-{s['p']:>3}  {s['puntuacio']:>6.1%}")

    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r["ranking"][0].keys()))
            w.writeheader()
            w.writerows(r["ranking"])
        print(f"\nDesat a {a.csv}")


if __name__ == "__main__":
    main()
