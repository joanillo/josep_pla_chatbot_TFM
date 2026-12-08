#!/usr/bin/env python3
"""
Avaluació de clonació de veu amb el model de Bradley-Terry.

CSV d'entrada (una fila per judici):
    oient,veu_a,veu_b,guanyadora
    O01,V1,V3,V3

Ús:
    python avaluacio_bt_simple.py vots.csv
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ajusta_bradley_terry(df, veus, iteracions=1000):
    """Estima la força de cada veu amb l'algorisme MM de Hunter (2004)."""
    n = len(veus)
    idx = {v: k for k, v in enumerate(veus)}

    # W[i, j] = vegades que la veu i ha guanyat la veu j
    W = np.zeros((n, n))
    for a, b, g in zip(df.veu_a, df.veu_b, df.guanyadora):
        perdedora = b if g == a else a
        W[idx[g], idx[perdedora]] += 1

    N = W + W.T                  # comparacions entre cada parella
    victories = W.sum(axis=1)
    p = np.ones(n)
    for _ in range(iteracions):
        p = victories / (N / (p[:, None] + p[None, :])).sum(axis=1)
        p = p / p.sum()

    beta = np.log(p)
    return beta - beta.mean(), victories, N.sum(axis=1)


def main():
    if len(sys.argv) < 2:
        sys.exit("Ús: python avaluacio_bt_simple.py vots.csv")

    df = pd.read_csv(sys.argv[1], dtype=str)
    veus = sorted(set(df.veu_a) | set(df.veu_b))
    beta, victories, comparacions = ajusta_bradley_terry(df, veus)

    res = pd.DataFrame({
        "veu": veus,
        "beta": beta.round(3),
        "victories": victories.astype(int),
        "comparacions": comparacions.astype(int),
    }).sort_values("beta", ascending=False).reset_index(drop=True)
    res.insert(0, "posicio", range(1, len(res) + 1))

    millor, segona = res.iloc[0], res.iloc[1]
    prob = 1 / (1 + np.exp(-(millor.beta - segona.beta)))

    informe = [
        "AVALUACIÓ DE LA CLONACIÓ DE VEU · MODEL DE BRADLEY-TERRY",
        "=" * 60,
        f"Veus: {len(veus)}   Oients: {df.oient.nunique()}   Judicis: {len(df)}",
        "",
        "Puntuació β: com més alta, més s'assembla a la veu de referència.",
        "",
        res.to_string(index=False),
        "",
        f"Millor veu: {millor.veu} (β = {millor.beta:.2f})",
        f"Segons el model, {millor.veu} guanyaria {segona.veu} "
        f"el {prob:.0%} de les vegades.",
    ]
    text = "\n".join(informe)
    print(text)
    with open("informe.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    res.to_csv("puntuacions_bt.csv", index=False)

    # Gràfica
    r = res.sort_values("beta")
    colors = ["#2a5d8f" if v == millor.veu else "#8aa9c8" for v in r.veu]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(r.veu, r.beta, color=colors)
    ax.axvline(0, color="#666", lw=0.8)
    for y, b in enumerate(r.beta):
        ax.text(b + (0.03 if b >= 0 else -0.03), y, f"{b:.2f}",
                va="center", ha="left" if b >= 0 else "right", fontsize=9)
    ax.set_xlabel("Puntuació Bradley-Terry (β)")
    ax.set_title("Similitud amb la veu de referència")
    ax.margins(x=0.15)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig("similitud_bt.png", dpi=150)
    print("\nDesats: informe.txt, puntuacions_bt.csv, similitud_bt.png")


if __name__ == "__main__":
    main()
