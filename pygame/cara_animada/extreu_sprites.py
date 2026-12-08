"""
Extreu d'una sola imatge (retrat + tira de boques + tira d'ulls) els fitxers
que fa servir main.py:

    <SORTIDA>/cara.png               retrat, a mida de pantalla
    <SORTIDA>/ulls_spritesheet.png   frames d'ulls amb transparència real
    <SORTIDA>/boca_spritesheet.png   frames de boca amb transparència real
    <SORTIDA>/cara_layout.json       mides, posicions i com animar-los

Com funciona:
  1. Separa cada peça del fons de quadres (que és part de la imatge, no
     transparència real) pel color de la pell.
  2. Troba on va cada peça sobre el retrat (escala, rotació, posició) buscant
     punts característics comuns (SIFT). Primer alinea cada frame amb el primer
     del seu grup i després el grup sencer amb el retrat.
  3. Deforma cada frame a les coordenades del retrat, li fa una vora suau i
     n'ajusta lleugerament el color perquè s'integri.

Ús:  python extreu_sprites.py            (requereix opencv-python, numpy, scipy, pillow)
"""
import json
import os

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

ORIGINAL = "original.png"
SORTIDA = "img_retrat"
ESCALA = 1.35                     # retrat de 614x713 -> 829x963 (cap a 1080 amb la barra de controls)

# Zones de la imatge original (x0, y0, x1, y1)
ZONA_RETRAT = (0, 0, 625, 724)
ZONA_BOQUES = (634, 92, 2152, 314)
ZONA_ULLS = (634, 407, 2158, 676)
N_BOQUES, N_ULLS = 13, 5

NOMS_BOCA = ["repos", "petita", "A", "O", "U", "A_gran", "E", "mbp", "I", "S",
             "entreoberta", "mbp_b", "mitjana"]
NOMS_ULLS = ["obert", "mig", "tancat", "mig_b", "obert_b"]

# Quina part de cada peça es pinta (fracció de l'alçada de la peça):
# rampa (inici, final) de transparent a opac per dalt.
# Boca: comença sota el nas (així el nas del retrat no es mou mai).
# Ulls: comença a mig front (inclou celles, que baixen una mica en parpellejar).
RAMPA_DALT = {"boca": (0.36, 0.47), "ulls": (0.22, 0.34)}
# i per baix (de opac a transparent): la boca s'esvaeix abans de la barbeta
RAMPA_BAIX = {"boca": (0.80, 0.93), "ulls": (0.88, 0.98)}
EROSIO = 9                        # px que es retallen de la vora (restes del fons de quadres)
VORA = 16                         # amplada (px de la peça) de la transició suau als costats

# Com s'anima (ho llegeix main.py)
ANIMACIO = {
    "parpelleig": [["mig", 40], ["tancat", 80], ["mig_b", 45], ["obert_b", 40]],
    "mirades": [],
    "boca": {
        "repos": "repos",
        "inici": "entreoberta",
        "fluix": {"petita": 4, "entreoberta": 3, "U": 2, "mbp": 2, "S": 2, "mbp_b": 1},
        "mig": {"mitjana": 5, "E": 3, "O": 3, "I": 2, "petita": 1},
        "fort": {"A": 5, "A_gran": 3, "mitjana": 2, "O": 2, "I": 1},
    },
}

IMG = cv2.imread(ORIGINAL)
GRIS = cv2.cvtColor(IMG, cv2.COLOR_BGR2GRAY)
sift = cv2.SIFT_create(nfeatures=10000)
bf = cv2.BFMatcher()


# ---------------------------------------------------------------------------
# 1) Segmentació
# ---------------------------------------------------------------------------
def mascara_pell(zona):
    x0, y0, x1, y1 = zona
    im = IMG[y0:y1, x0:x1].astype(np.int16)
    B, G, R = im[..., 0], im[..., 1], im[..., 2]
    sat = im.max(2) - im.min(2)
    m = (sat > 28) & (R > G) & (G >= B - 5)          # càlid i saturat = pell (quadres són grisos)
    return ndi.binary_opening(m, iterations=2)


def peca(m, x_off, y_off):
    m = ndi.binary_closing(m, iterations=6)
    m = ndi.binary_fill_holes(m)
    lab, k = ndi.label(m)
    i = 1 + int(np.argmax(ndi.sum(m, lab, range(1, k + 1))))
    sl = ndi.find_objects((lab == i).astype(int))[0]
    return dict(x=x_off + sl[1].start, y=y_off + sl[0].start,
                w=sl[1].stop - sl[1].start, h=sl[0].stop - sl[0].start, mask=(lab == i)[sl])


def separa(zona, n):
    """Talla la tira per les columnes buides entre peces."""
    x0, y0, x1, y1 = zona
    m = mascara_pell(zona)
    perfil = ndi.uniform_filter1d(m.mean(0), 5)
    buits, _ = find_peaks(-perfil, distance=m.shape[1] // (n + 2), prominence=0.1)
    buits = sorted(buits, key=lambda b: perfil[b])[: n - 1]
    talls = [0] + sorted(buits) + [m.shape[1]]
    assert len(talls) == n + 1, f"s'esperaven {n} peces i se n'han trobat {len(talls) - 1}"
    return [peca(m[:, a:b], x0 + a, y0) for a, b in zip(talls, talls[1:])]


# ---------------------------------------------------------------------------
# 2) Registre sobre el retrat
# ---------------------------------------------------------------------------
def retall(p, img=GRIS):
    return img[p["y"]:p["y"] + p["h"], p["x"]:p["x"] + p["w"]]


def mascara_estable(p, fraccio):
    m = cv2.erode((p["mask"] * 255).astype(np.uint8), np.ones((7, 7), np.uint8))
    m[int(m.shape[0] * fraccio):] = 0              # la part de dalt no canvia entre frames
    return m


def aparella(kp1, d1, kp2, d2, ratio):
    ms = bf.knnMatch(d1, d2, k=2)
    good = [a for a, b in (m for m in ms if len(m) == 2) if a.distance < ratio * b.distance]
    return (np.float32([kp1[g.queryIdx].pt for g in good]),
            np.float32([kp2[g.trainIdx].pt for g in good]))


def m3(M):
    return np.vstack([M, [0, 0, 1]])


def registra(peces, fraccio_estable=0.45):
    kp0, d0 = sift.detectAndCompute(retall(peces[0]), mascara_estable(peces[0], fraccio_estable))
    a_ref = [np.eye(3)]
    for p in peces[1:]:
        kp, d = sift.detectAndCompute(retall(p), mascara_estable(p, fraccio_estable))
        s, t = aparella(kp, d, kp0, d0, 0.75)
        M, _ = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=2)
        a_ref.append(m3(M))
    x0, y0, x1, y1 = ZONA_RETRAT
    kr, dr = sift.detectAndCompute(GRIS[y0:y1, x0:x1], None)
    S, T = [], []
    for p, A in zip(peces, a_ref):
        kp, d = sift.detectAndCompute(retall(p), mascara_estable(p, fraccio_estable))
        s, t = aparella(kp, d, kr, dr, 0.8)
        if len(s):
            S.append(cv2.transform(s[None], A[:2])[0])
            T.append(t + np.float32([x0, y0]))            # coordenades de la imatge original
    S, T = np.concatenate(S), np.concatenate(T)
    M, inl = cv2.estimateAffinePartial2D(S, T, method=cv2.RANSAC, ransacReprojThreshold=4,
                                         maxIters=20000, confidence=0.999)
    print(f"   {int(inl.sum())}/{len(S)} punts coincidents, escala {np.hypot(M[0, 0], M[1, 0]):.3f}, "
          f"rotació {np.degrees(np.arctan2(M[1, 0], M[0, 0])):.1f}°")
    return [m3(M) @ A for A in a_ref]


# ---------------------------------------------------------------------------
# 3) Composició dels sprites
# ---------------------------------------------------------------------------
def suavitza(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def alfa_peca(p, dalt, baix):
    m = cv2.erode((p["mask"] * 255).astype(np.uint8), np.ones((EROSIO, EROSIO), np.uint8))
    # rampa des de la vora cap a dins (distància a la vora)
    alfa = suavitza(ndi.distance_transform_edt(m > 0) / VORA).astype(np.float32)
    h = m.shape[0]
    y = np.arange(h, dtype=np.float32)[:, None] / h
    alfa *= suavitza((y - dalt[0]) / (dalt[1] - dalt[0]))
    alfa *= suavitza((baix[1] - y) / (baix[1] - baix[0]))
    return alfa


def mitjana_local(valors, pes, sigma):
    """Mitjana ponderada i difuminada: estén cap a dins els valors de la vora."""
    num = cv2.GaussianBlur(valors * pes[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(pes, (0, 0), sigma)[..., None]
    return num / np.maximum(den, 1e-4)


def sprites(peces, transf, nom, base):
    """Retorna frames RGBA (en coordenades de la cara escalada) i la caixa comuna."""
    H, W = base.shape[:2]
    Sc = np.diag([ESCALA, ESCALA, 1.0])
    x0, y0 = ZONA_RETRAT[:2]
    T0 = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    capes = []
    for p, A in zip(peces, transf):
        M = (Sc @ T0 @ A)[:2]
        rgb = cv2.warpAffine(retall(p, IMG).astype(np.float32), M, (W, H),
                             flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        alfa = cv2.warpAffine(alfa_peca(p, RAMPA_DALT[nom], RAMPA_BAIX[nom]), M, (W, H),
                              flags=cv2.INTER_LINEAR)
        capes.append([rgb, alfa])

    # correcció de to local, calculada amb el primer frame a la franja de transició
    # i aplicada igual a tots els frames (així no hi ha salts de color entre frames)
    rgb0, alfa0 = capes[0]
    franja = ((alfa0 > 0.02) & (alfa0 < 0.9)).astype(np.float32)
    dif = mitjana_local(base - rgb0, franja, sigma=18 * ESCALA)
    dins = cv2.GaussianBlur((alfa0 > 0.02).astype(np.float32), (0, 0), 3)[..., None]
    for c in capes:
        c[0] = np.clip(c[0] + dif * dins, 0, 255)
    tot = np.max([a for _, a in capes], axis=0) > 0.01
    ys, xs = np.where(tot)
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    frames = []
    for rgb, alfa in capes:
        f = np.dstack([rgb[..., ::-1], alfa * 255])[by0:by1, bx0:bx1]   # BGR -> RGB
        frames.append(np.round(f).astype(np.uint8))
    return frames, (int(bx0), int(by0))


def desa_spritesheet(frames, fitxer):
    full = np.concatenate(frames, axis=1)
    cv2.imwrite(fitxer, cv2.cvtColor(full, cv2.COLOR_RGBA2BGRA))


def main():
    os.makedirs(SORTIDA, exist_ok=True)
    x0, y0, x1, y1 = ZONA_RETRAT
    retrat = IMG[y0:y1, x0:x1]
    # retallem les vores blanques del retrat
    no_blanc = (retrat.min(2) < 235)
    ys, xs = np.where(ndi.binary_opening(no_blanc, iterations=3))
    m = 4                                             # traiem també la línia fina del marge
    ZONA_RETRAT_R = (x0 + xs.min() + m, y0 + ys.min() + m, x0 + xs.max() + 1 - m, y0 + ys.max() + 1 - m)
    globals()["ZONA_RETRAT"] = ZONA_RETRAT_R
    rx0, ry0, rx1, ry1 = ZONA_RETRAT_R
    cara = cv2.resize(IMG[ry0:ry1, rx0:rx1], None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(os.path.join(SORTIDA, "cara.png"), cara)
    base = cara.astype(np.float32)
    print(f"retrat: {rx1 - rx0}x{ry1 - ry0} -> {cara.shape[1]}x{cara.shape[0]}")

    # color de fons del retrat (cantonada superior esquerra), per pintar la resta de la pantalla
    fons = [int(v) for v in np.median(cara[5:40, 5:40].reshape(-1, 3), axis=0)[::-1]]
    layout = {"cara": {"fitxer": "cara.png", "w": cara.shape[1], "h": cara.shape[0], "fons": fons},
              "animacio": ANIMACIO}
    for nom, zona, n, noms, fitxer in [
        ("boca", ZONA_BOQUES, N_BOQUES, NOMS_BOCA, "boca_spritesheet.png"),
        ("ulls", ZONA_ULLS, N_ULLS, NOMS_ULLS, "ulls_spritesheet.png"),
    ]:
        print(f"{nom}:")
        peces = separa(zona, n)
        transf = registra(peces)
        frames, pos = sprites(peces, transf, nom, base)
        desa_spritesheet(frames, os.path.join(SORTIDA, fitxer))
        layout[nom] = {"fitxer": fitxer, "frame_w": frames[0].shape[1], "frame_h": frames[0].shape[0],
                       "frames": noms, "pos": list(pos)}
        print(f"   {n} frames de {frames[0].shape[1]}x{frames[0].shape[0]} a la posició {pos}")

    with open(os.path.join(SORTIDA, "cara_layout.json"), "w", encoding="utf-8") as f:
        json.dump(layout, f, indent=2, ensure_ascii=False)
    print(f"fet: {SORTIDA}/")


if __name__ == "__main__":
    main()
