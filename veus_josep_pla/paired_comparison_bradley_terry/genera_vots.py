#!/usr/bin/env python3
"""
Genera un disseny equilibrat de comparacions per parelles i (opcionalment)
vots simulats amb el model de Bradley-Terry.

- Cada parella de veus apareix el mateix nombre de vegades (± 1).
- Cada parella es presenta en els dos ordres (A–B i B–A) de manera equilibrada.
- Cap oient escolta la mateixa parella dues vegades.
- L'ordre dels tests de cada oient és aleatori.

Ús:
    python genera_vots.py                       # 15 oients, 10 veus, 20 tests
    python genera_vots.py --oients 15 --veus 10 --tests 20 --sortida vots.csv
"""

import argparse
from itertools import combinations
import numpy as np
import pandas as pd


def disseny(n_oients, n_veus, n_tests, rng):
    veus = [f"V{k:02d}" for k in range(1, n_veus + 1)]
    parelles = list(combinations(veus, 2))
    rng.shuffle(parelles)
    # Llista circular de parelles amb ordre alternat a cada volta
    files, k = [], 0
    for o in range(1, n_oients + 1):
        assignades = []
        for _ in range(n_tests):
            a, b = parelles[k % len(parelles)]
            volta = k // len(parelles)
            if volta % 2 == 1:
                a, b = b, a
            assignades.append((a, b))
            k += 1
        rng.shuffle(assignades)
        for t, (a, b) in enumerate(assignades, 1):
            files.append(dict(oient=f"O{o:02d}", test=t, veu_a=a, veu_b=b))
    return pd.DataFrame(files), veus


def simula_vots(df, beta_real, rng, sd_oient=0.3):
    """Cada oient té la seva pròpia percepció: β_real + soroll individual."""
    guanyadores = []
    percepcio = {}
    for o in df.oient.unique():
        percepcio[o] = {v: b + rng.normal(0, sd_oient) for v, b in beta_real.items()}
    for o, a, b in zip(df.oient, df.veu_a, df.veu_b):
        p = 1 / (1 + np.exp(-(percepcio[o][a] - percepcio[o][b])))
        guanyadores.append(a if rng.random() < p else b)
    df = df.copy()
    df["guanyadora"] = guanyadores
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oients", type=int, default=15)
    ap.add_argument("--veus", type=int, default=10)
    ap.add_argument("--tests", type=int, default=20)
    ap.add_argument("--sortida", default="vots_15oients_10veus.csv")
    ap.add_argument("--llavor", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.llavor)
    df, veus = disseny(args.oients, args.veus, args.tests, rng)
    # Qualitat "real" inventada per a la simulació (ordre aleatori)
    beta_real = dict(zip(veus, np.linspace(-1.2, 1.0, len(veus))))
    beta_real = dict(zip(veus, rng.permutation(list(beta_real.values()))))
    df = simula_vots(df, beta_real, rng)
    df[["oient", "veu_a", "veu_b", "guanyadora"]].to_csv(args.sortida, index=False)

    n_par = df.apply(lambda r: tuple(sorted((r.veu_a, r.veu_b))), axis=1).value_counts()
    print(f"Desat {args.sortida}: {len(df)} judicis")
    print(f"Judicis per parella: mín {n_par.min()}, màx {n_par.max()}  ({len(n_par)} parelles)")
    print("Qualitat real simulada:", {v: round(b, 2) for v, b in sorted(beta_real.items(), key=lambda x: -x[1])})


if __name__ == "__main__":
    main()
