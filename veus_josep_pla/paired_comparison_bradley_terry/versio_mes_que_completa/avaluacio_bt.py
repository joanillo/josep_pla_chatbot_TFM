#!/usr/bin/env python3
"""
Avaluació de clonació de veu amb comparació per parelles amb referència
i model de Bradley-Terry.

Format del CSV d'entrada (una fila per judici):
    oient,veu_a,veu_b,guanyadora[,frase]
    O01,V1,V3,V3,frase02
    O01,V3,V1,V3,frase05
    ...
- veu_a és la que sona primer i veu_b la segona.
- guanyadora ha de ser veu_a o veu_b. Si està buida o val "empat",
  es compta com a empat (0,5 victòries per a cada veu).

Ús:
    python avaluacio_bt.py vots.csv
    python avaluacio_bt.py vots.csv --zeta-min 0.6 --bootstrap 2000
    python avaluacio_bt.py --exemple vots_exemple.csv   # genera dades de prova

Sortides (a la carpeta --sortida, per defecte "resultats/"):
    informe.txt, puntuacions_bt.csv, matriu_victories.csv,
    probabilitats_bt.csv, oients.csv, parelles.csv,
    puntuacions_bt.png, probabilitats_bt.png
"""

import argparse
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EMPAT = {"", "empat", "tie", "igual", "nan"}


# ----------------------------------------------------------------------
# Lectura de dades
# ----------------------------------------------------------------------
def llegeix_vots(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    falten = {"oient", "veu_a", "veu_b", "guanyadora"} - set(df.columns)
    if falten:
        sys.exit(f"Error: falten columnes al CSV: {', '.join(sorted(falten))}")
    for c in ["oient", "veu_a", "veu_b", "guanyadora"]:
        df[c] = df[c].str.strip()

    dolentes = df[(df.veu_a == df.veu_b)]
    if len(dolentes):
        sys.exit(f"Error: hi ha {len(dolentes)} files amb veu_a == veu_b.")
    es_empat = df.guanyadora.str.lower().isin(EMPAT)
    invalides = df[~es_empat & (df.guanyadora != df.veu_a) & (df.guanyadora != df.veu_b)]
    if len(invalides):
        print(invalides.head())
        sys.exit(f"Error: {len(invalides)} files tenen una guanyadora que no és ni veu_a ni veu_b.")

    df["empat"] = es_empat
    return df


def matriu_victories(df, veus):
    """W[i, j] = victòries de i sobre j (empats = 0,5 a cadascuna)."""
    idx = {v: k for k, v in enumerate(veus)}
    W = np.zeros((len(veus), len(veus)))
    for a, b, g, e in zip(df.veu_a, df.veu_b, df.guanyadora, df.empat):
        i, j = idx[a], idx[b]
        if e:
            W[i, j] += 0.5
            W[j, i] += 0.5
        elif g == a:
            W[i, j] += 1
        else:
            W[j, i] += 1
    return W


# ----------------------------------------------------------------------
# Model de Bradley-Terry
# ----------------------------------------------------------------------
def ajusta_bt(W, prior=0.1, max_iter=10000, tol=1e-10):
    """
    Estimació de màxima versemblança amb l'algorisme MM de Hunter (2004).
    'prior' afegeix victòries virtuals a cada parella perquè el model
    no divergeixi si una veu no guanya mai (0 = sense regularització).
    Retorna beta (escala logit, centrada a 0).
    """
    n = W.shape[0]
    Wp = W + prior * (1 - np.eye(n))
    N = Wp + Wp.T
    wins = Wp.sum(axis=1)
    p = np.ones(n)
    for _ in range(max_iter):
        denom = (N / (p[:, None] + p[None, :])).sum(axis=1)
        p_new = wins / denom
        p_new /= np.exp(np.mean(np.log(p_new)))
        if np.max(np.abs(p_new - p)) < tol:
            p = p_new
            break
        p = p_new
    beta = np.log(p)
    return beta - beta.mean()


def prob_bt(beta):
    return 1.0 / (1.0 + np.exp(-(beta[:, None] - beta[None, :])))


def log_versemblanca(W, beta):
    P = prob_bt(beta)
    mask = ~np.eye(len(beta), dtype=bool)
    return float(np.sum(W[mask] * np.log(P[mask])))


def test_rao_versemblanca(W, beta):
    """BT vs model nul (totes les veus iguals, P = 0,5)."""
    ll_bt = log_versemblanca(W, beta)
    ll_nul = float(W.sum() * np.log(0.5))
    G2 = 2 * (ll_bt - ll_nul)
    gl = len(beta) - 1
    return G2, gl, stats.chi2.sf(G2, gl)


def bootstrap_oients(df, veus, n_boot, prior, seed=0):
    """Remostreja oients amb reemplaçament i reajusta el model."""
    rng = np.random.default_rng(seed)
    oients = df.oient.unique()
    grups = {o: g for o, g in df.groupby("oient")}
    betes = np.empty((n_boot, len(veus)))
    for b in range(n_boot):
        mostra = rng.choice(oients, size=len(oients), replace=True)
        dfb = pd.concat([grups[o] for o in mostra], ignore_index=True)
        betes[b] = ajusta_bt(matriu_victories(dfb, veus), prior=prior)
    return betes


# ----------------------------------------------------------------------
# Qualitat dels oients
# ----------------------------------------------------------------------
def preferencies_oient(dfo, veus):
    """
    Matriu de preferència d'un oient: per a cada parella, 1 si prefereix i,
    0 si prefereix j, 0,5 si està empatat (p. ex. tria diferent segons l'ordre).
    Les parelles no avaluades queden com a NaN.
    """
    W = matriu_victories(dfo, veus)
    N = W + W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        F = np.where(N > 0, W / N, np.nan)
    pref = np.where(F > 0.5, 1.0, np.where(F < 0.5, 0.0, 0.5))
    pref[np.isnan(F)] = np.nan
    np.fill_diagonal(pref, np.nan)
    return pref


def zeta_kendall(pref):
    """
    Coeficient de consistència de Kendall (ζ) a partir de les tríades circulars.
    c = n(n²-1)/24 - 1/2 Σ (a_i - (n-1)/2)²   (n senar: c_max = (n³-n)/24)
    """
    n = pref.shape[0]
    if np.isnan(pref[~np.eye(n, dtype=bool)]).any():
        return np.nan, np.nan
    a = np.nansum(pref, axis=1)
    c = n * (n ** 2 - 1) / 24 - 0.5 * np.sum((a - (n - 1) / 2) ** 2)
    c = max(c, 0.0)
    cmax = (n ** 3 - n) / 24 if n % 2 == 1 else (n ** 3 - 4 * n) / 24
    return c, 1 - c / cmax


def consistencia_ordre(dfo):
    """Proporció de parelles on l'oient tria la mateixa veu en els dos ordres."""
    d = dfo[~dfo.empat].copy()
    d["parella"] = [tuple(sorted(x)) for x in zip(d.veu_a, d.veu_b)]
    iguals, total = 0, 0
    for _, g in d.groupby("parella"):
        if g.veu_a.nunique() < 2:   # cal que aparegui en tots dos ordres
            continue
        total += 1
        iguals += g.guanyadora.nunique() == 1
    return iguals / total if total else np.nan


def u_kendall(prefs, veus):
    """Coeficient d'acord de Kendall (u) entre oients."""
    m, n = len(prefs), len(veus)
    A = np.nansum(np.stack(prefs), axis=0)   # A[i,j] = nº d'oients que prefereixen i a j
    mask = ~np.eye(n, dtype=bool)
    suma = np.sum(A[mask] * (A[mask] - 1) / 2)
    return 2 * suma / ((m * (m - 1) / 2) * (n * (n - 1) / 2)) - 1


# ----------------------------------------------------------------------
# Tests per parelles
# ----------------------------------------------------------------------
def tests_parelles(df, veus):
    files = []
    for vi, vj in combinations(veus, 2):
        d = df[((df.veu_a == vi) & (df.veu_b == vj)) | ((df.veu_a == vj) & (df.veu_b == vi))]
        d = d[~d.empat]
        wi = int((d.guanyadora == vi).sum())
        wj = int((d.guanyadora == vj).sum())
        n = wi + wj
        p = stats.binomtest(wi, n, 0.5).pvalue if n else np.nan
        files.append(dict(veu_i=vi, veu_j=vj, victories_i=wi, victories_j=wj,
                          n=n, prop_i=wi / n if n else np.nan, p=p))
    t = pd.DataFrame(files)
    # Correcció de Holm
    ordre = np.argsort(t.p.values)
    m = len(t)
    padj = np.empty(m)
    acum = 0.0
    for rang, k in enumerate(ordre):
        acum = max(acum, min(1.0, (m - rang) * t.p.values[k]))
        padj[k] = acum
    t["p_holm"] = padj
    t["significatiu"] = t.p_holm < 0.05
    return t


# ----------------------------------------------------------------------
# Gràfics
# ----------------------------------------------------------------------
def grafic_puntuacions(res, path):
    r = res.sort_values("beta")
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(r) + 1.5))
    y = np.arange(len(r))
    ax.errorbar(r.beta, y, xerr=[r.beta - r.ic_inf, r.ic_sup - r.beta],
                fmt="o", color="#2a5d8f", ecolor="#8aa9c8", elinewidth=3, capsize=0, markersize=8)
    ax.axvline(0, color="#999", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(r.veu)
    ax.set_xlabel("Puntuació Bradley-Terry β (escala logit)  ·  IC 95 % bootstrap per oients")
    ax.set_title("Similitud amb la veu de referència")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grafic_probabilitats(P, veus, path):
    n = len(veus)
    fig, ax = plt.subplots(figsize=(1.1 * n + 2, 1.0 * n + 1.5))
    M = P.copy()
    np.fill_diagonal(M, np.nan)
    im = ax.imshow(M, cmap="RdBu", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="white" if abs(M[i, j] - 0.5) > 0.3 else "black", fontsize=10)
    ax.set_xticks(range(n))
    ax.set_xticklabels(veus)
    ax.set_yticks(range(n))
    ax.set_yticklabels(veus)
    ax.set_xlabel("contra la veu (columna)")
    ax.set_ylabel("Probabilitat que guanyi la veu (fila)")
    ax.set_title("Probabilitats de preferència segons el model BT")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# Dades d'exemple
# ----------------------------------------------------------------------
def genera_exemple(path, seed=42):
    rng = np.random.default_rng(seed)
    veus = ["V1", "V2", "V3", "V4", "V5"]
    beta_real = {"V1": 0.2, "V2": -0.6, "V3": 1.1, "V4": 0.5, "V5": -1.2}
    frases = [f"frase{k:02d}" for k in range(1, 11)]
    files = []
    for o in range(1, 11):
        soroll = 2.0 if o == 7 else 0.0           # l'oient O07 respon gairebé a l'atzar
        ordres = [(a, b) for a, b in combinations(veus, 2)] + [(b, a) for a, b in combinations(veus, 2)]
        rng.shuffle(ordres)
        for k, (a, b) in enumerate(ordres):
            d = beta_real[a] - beta_real[b] - 0.3  # lleuger biaix cap a la segona veu escoltada
            if soroll:
                d = d * 0.1
            p = 1 / (1 + np.exp(-d))
            g = a if rng.random() < p else b
            files.append(dict(oient=f"O{o:02d}", veu_a=a, veu_b=b, guanyadora=g,
                              frase=frases[k % len(frases)]))
    pd.DataFrame(files).to_csv(path, index=False)
    print(f"Dades d'exemple desades a {path} ({len(files)} judicis).")


# ----------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Anàlisi Bradley-Terry de proves de comparació per parelles.")
    ap.add_argument("csv", help="Fitxer CSV amb els vots")
    ap.add_argument("--sortida", default="resultats", help="Carpeta de resultats")
    ap.add_argument("--bootstrap", type=int, default=2000, help="Rèpliques bootstrap (per defecte 2000)")
    ap.add_argument("--prior", type=float, default=0.1,
                    help="Victòries virtuals per parella per estabilitzar el model (per defecte 0.1)")
    ap.add_argument("--zeta-min", type=float, default=None,
                    help="Exclou els oients amb ζ de Kendall inferior a aquest valor (p. ex. 0.6)")
    ap.add_argument("--exemple", action="store_true", help="Genera un CSV d'exemple al camí indicat i surt")
    ap.add_argument("--llavor", type=int, default=0, help="Llavor aleatòria del bootstrap")
    args = ap.parse_args()

    if args.exemple:
        genera_exemple(args.csv)
        return

    os.makedirs(args.sortida, exist_ok=True)
    df = llegeix_vots(args.csv)
    veus = sorted(set(df.veu_a) | set(df.veu_b))
    linies = []
    out = linies.append

    out("AVALUACIÓ DE CLONACIÓ DE VEU · COMPARACIÓ PER PARELLES AMB REFERÈNCIA")
    out("=" * 72)
    out(f"Fitxer: {args.csv}")
    out(f"Veus: {', '.join(veus)}   ·   Oients: {df.oient.nunique()}   ·   "
        f"Judicis: {len(df)}   ·   Empats: {int(df.empat.sum())}")

    # --- Qualitat dels oients ---------------------------------------
    files_o, prefs = [], {}
    for o, dfo in df.groupby("oient"):
        pref = preferencies_oient(dfo, veus)
        prefs[o] = pref
        c, z = zeta_kendall(pref)
        files_o.append(dict(oient=o, judicis=len(dfo), triades_circulars=c, zeta=z,
                            consistencia_ordre=consistencia_ordre(dfo)))
    oients = pd.DataFrame(files_o)

    exclosos = []
    if args.zeta_min is not None:
        exclosos = oients.loc[oients.zeta < args.zeta_min, "oient"].tolist()
        df = df[~df.oient.isin(exclosos)]
    oients["exclos"] = oients.oient.isin(exclosos)

    out("\n1. QUALITAT DELS OIENTS")
    out("-" * 72)
    out("ζ de Kendall: 1 = ordenació perfectament transitiva, 0 = màxim nombre de cicles.")
    out("Consistència d'ordre: parelles on l'oient tria la mateixa veu en A–B i en B–A.")
    out(oients.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if exclosos:
        out(f"Exclosos (ζ < {args.zeta_min}): {', '.join(exclosos)}")
    restants = [prefs[o] for o in df.oient.unique()]
    if len(restants) >= 2:
        u = u_kendall(restants, veus)
        m = len(restants)
        out(f"\nCoeficient d'acord de Kendall u = {u:.3f}  "
            f"(rang: {-1/(m-1) if m % 2 == 0 else -1/m:.3f} a 1; 0 ≈ cap acord)")

    # Efecte d'ordre global
    d = df[~df.empat]
    segona = int((d.guanyadora == d.veu_b).sum())
    p_ordre = stats.binomtest(segona, len(d), 0.5).pvalue
    out(f"Efecte d'ordre: la segona veu escoltada guanya el {segona/len(d):.1%} de les vegades "
        f"(test binomial p = {p_ordre:.3f})")

    # --- Matriu de victòries ----------------------------------------
    W = matriu_victories(df, veus)
    N = W + W.T
    taxa = W.sum(axis=1) / N.sum(axis=1)
    pd.DataFrame(W, index=veus, columns=veus).to_csv(os.path.join(args.sortida, "matriu_victories.csv"))

    out("\n2. MATRIU DE VICTÒRIES (fila guanya columna)")
    out("-" * 72)
    out(pd.DataFrame(W, index=veus, columns=veus).to_string(float_format=lambda x: f"{x:g}"))

    # --- Bradley-Terry ------------------------------------------------
    beta = ajusta_bt(W, prior=args.prior)
    G2, gl, p_lr = test_rao_versemblanca(W, beta)
    betes = bootstrap_oients(df, veus, args.bootstrap, args.prior, seed=args.llavor)
    ic_inf, ic_sup = np.percentile(betes, [2.5, 97.5], axis=0)
    p_millor = np.bincount(np.argmax(betes, axis=1), minlength=len(veus)) / len(betes)
    P = prob_bt(beta)
    p_vs_mitjana = 1 / (1 + np.exp(-beta))

    res = pd.DataFrame(dict(
        veu=veus, beta=beta, ic_inf=ic_inf, ic_sup=ic_sup,
        taxa_victories=taxa, p_vs_veu_mitjana=p_vs_mitjana, p_ser_la_millor=p_millor,
    )).sort_values("beta", ascending=False).reset_index(drop=True)
    res.insert(0, "posicio", np.arange(1, len(res) + 1))
    res.to_csv(os.path.join(args.sortida, "puntuacions_bt.csv"), index=False)
    pd.DataFrame(P, index=veus, columns=veus).to_csv(os.path.join(args.sortida, "probabilitats_bt.csv"))

    out("\n3. MODEL DE BRADLEY-TERRY")
    out("-" * 72)
    out("β: puntuació en escala logit (centrada a 0). IC 95 %: bootstrap per oients "
        f"({args.bootstrap} rèpliques).")
    out("p_vs_veu_mitjana: probabilitat de guanyar una veu hipotètica de β = 0.")
    out("p_ser_la_millor: proporció de rèpliques bootstrap en què la veu queda primera.")
    out(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out(f"\nTest de raó de versemblança (BT vs totes iguals): "
        f"G² = {G2:.2f}, gl = {gl}, p = {p_lr:.4g}")

    # --- Tests per parelles ------------------------------------------
    t = tests_parelles(df, veus)
    t.to_csv(os.path.join(args.sortida, "parelles.csv"), index=False)
    out("\n4. TESTS BINOMIALS PER PARELLES (correcció de Holm, sense empats)")
    out("-" * 72)
    out(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # --- Veredicte ----------------------------------------------------
    millor, segona_v = res.iloc[0], res.iloc[1]
    fila = t[((t.veu_i == millor.veu) & (t.veu_j == segona_v.veu)) |
             ((t.veu_i == segona_v.veu) & (t.veu_j == millor.veu))].iloc[0]
    dif = betes[:, veus.index(millor.veu)] - betes[:, veus.index(segona_v.veu)]
    dif_inf, dif_sup = np.percentile(dif, [2.5, 97.5])

    out("\n5. VEREDICTE")
    out("-" * 72)
    if p_lr >= 0.05:
        out("No hi ha prou evidència que les veus siguin diferents entre elles (p ≥ 0,05).")
    out(f"Millor veu: {millor.veu} (β = {millor.beta:.2f}, "
        f"probabilitat de ser la millor = {millor.p_ser_la_millor:.0%}).")
    out(f"Diferència amb la segona ({segona_v.veu}): Δβ = {millor.beta - segona_v.beta:.2f}, "
        f"IC 95 % [{dif_inf:.2f}, {dif_sup:.2f}] → "
        f"{millor.veu} guanyaria {segona_v.veu} el {1/(1+np.exp(-(millor.beta-segona_v.beta))):.0%} de les vegades.")
    if dif_inf > 0:
        out("L'interval de la diferència no inclou el 0: la victòria és clara.")
    else:
        out("L'interval de la diferència inclou el 0: no es pot descartar un empat "
            "amb la segona. Considera més oients o més judicis per parella.")
    out(f"Test binomial directe {fila.veu_i}–{fila.veu_j}: "
        f"{fila.victories_i}-{fila.victories_j}, p = {fila.p:.3f}")

    # --- Desa -------------------------------------------------------
    oients.to_csv(os.path.join(args.sortida, "oients.csv"), index=False)
    grafic_puntuacions(res, os.path.join(args.sortida, "puntuacions_bt.png"))
    grafic_probabilitats(P, veus, os.path.join(args.sortida, "probabilitats_bt.png"))
    text = "\n".join(linies)
    with open(os.path.join(args.sortida, "informe.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nResultats desats a: {os.path.abspath(args.sortida)}/")


if __name__ == "__main__":
    main()
