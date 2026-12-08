"""
Genera la cara (fons), l'spritesheet dels ulls i l'spritesheet de la boca
en estil còmic, i un fitxer cara_layout.json amb les mides i posicions.

Tot es dibuixa en "unitats de disseny" (llenç de 512x560) i després s'escala.
Es renderitza a mida gran (supersampling) i es redueix per tenir vores suaus.

Ús:  python genera_sprites.py
Requereix: pillow, numpy, scipy
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

# ---------------------------------------------------------------
# Configuració general
# ---------------------------------------------------------------
DESIGN_W, DESIGN_H = 512, 560      # llenç de disseny
OUT = 1.5                          # escala final  -> cara de 768x840 px
SS = 3                             # supersampling (antialiasing)
R = OUT * SS                       # escala de renderitzat

OUT_DIR = "img"

# Colors
NEGRE = (25, 20, 25)
PELL = (250, 212, 172)
CABELL = (95, 58, 32)
CAMISA = (60, 110, 200)
BLANC = (255, 255, 255)
IRIS = (70, 140, 95)
BOCA_INT = (105, 22, 38)
LLENGUA = (232, 100, 112)
GALTES = (240, 130, 130, 105)

OUTLINE = 6                        # gruix del contorn (unitats de disseny)

# Zones dels sprites (en unitats de disseny; múltiples de 2 perquè OUT=1.5 dóna enters)
ULLS_BOX = (150, 204, 212, 108)    # x, y, amplada, alçada
BOCA_BOX = (180, 340, 152, 100)
ULL_E = (206, 258)                 # centre ull esquerre (coordenades de la cara)
ULL_D = (306, 258)
ULL_RX, ULL_RY = 34, 42
BOCA_C = (256, 390)                # centre de la boca


# ---------------------------------------------------------------
# Eines de dibuix
# ---------------------------------------------------------------
class Llenç:
    """Llenç RGBA d'alta resolució que treballa en coordenades de disseny."""

    def __init__(self, w, h, origen=(0, 0)):
        self.w, self.h = w, h
        self.ox, self.oy = origen
        self.W, self.H = round(w * R), round(h * R)
        self.img = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))

    # conversió de coordenades
    def p(self, x, y):
        return ((x - self.ox) * R, (y - self.oy) * R)

    def mascara(self):
        return Image.new("L", (self.W, self.H), 0)

    def el(self, m, cx, cy, rx, ry, fill=255):
        x0, y0 = self.p(cx - rx, cy - ry)
        x1, y1 = self.p(cx + rx, cy + ry)
        ImageDraw.Draw(m).ellipse((x0, y0, x1, y1), fill=fill)
        return m

    def poly(self, m, punts, fill=255):
        ImageDraw.Draw(m).polygon([self.p(*q) for q in punts], fill=fill)
        return m

    def linia(self, m, punts, gruix, fill=255):
        # traç amb "pinzell" rodó: cercles molt junts al llarg del camí
        d = ImageDraw.Draw(m)
        pts = [self.p(*q) for q in punts]
        r = gruix * R / 2
        pas = max(1.0, r / 4)
        for (x0, y0), (x1, y1) in zip(pts, pts[1:] or pts):
            n = max(1, int(np.hypot(x1 - x0, y1 - y0) / pas))
            for i in range(n + 1):
                x, y = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
                d.ellipse((x - r, y - r, x + r, y + r), fill=fill)
        return m

    # composició
    def pinta(self, m, color, contorn=0):
        """Pinta la màscara amb un color; opcionalment amb contorn negre."""
        if contorn:
            a = np.array(m) > 127
            dist = distance_transform_edt(~a)
            dil = Image.fromarray(((dist <= contorn * R) * 255).astype(np.uint8))
            self.img.paste(Image.new("RGBA", self.img.size, NEGRE + (255,)), (0, 0), dil)
        if len(color) == 4:  # color semitransparent
            alpha = Image.fromarray((np.array(m) * (color[3] / 255)).astype(np.uint8))
            capa = Image.new("RGBA", self.img.size, color[:3] + (255,))
            capa.putalpha(alpha)
            self.img.alpha_composite(capa)
        else:
            self.img.paste(Image.new("RGBA", self.img.size, color + (255,)), (0, 0), m)

    def resultat(self):
        return self.img.resize((round(self.w * OUT), round(self.h * OUT)), Image.LANCZOS)


def interseccio(a, b):
    return Image.fromarray(np.minimum(np.array(a), np.array(b)))


def unio(a, b):
    return Image.fromarray(np.maximum(np.array(a), np.array(b)))


def corba(f, x0, x1, n=60):
    return [(x0 + (x1 - x0) * i / n, f(-1 + 2 * i / n)) for i in range(n + 1)]


# ---------------------------------------------------------------
# Cara (fons sense ulls ni boca)
# ---------------------------------------------------------------
def dibuixa_cara():
    c = Llenç(DESIGN_W, DESIGN_H)

    # camisa
    c.pinta(c.poly(c.mascara(), [(40, 575), (95, 505), (190, 482), (322, 482),
                                  (417, 505), (472, 575)]), CAMISA, OUTLINE)
    # coll
    c.pinta(c.poly(c.mascara(), [(212, 400), (300, 400), (304, 492), (208, 492)]), PELL, OUTLINE)
    # coll de la camisa (V)
    c.pinta(c.poly(c.mascara(), [(200, 482), (256, 530), (312, 482), (300, 478),
                                  (256, 505), (212, 478)]), BLANC, 4)
    # orelles
    for x in (94, 418):
        c.pinta(c.el(c.mascara(), x, 290, 26, 38), PELL, OUTLINE)
        s = -1 if x < 256 else 1
        c.pinta(c.linia(c.mascara(), [(x + 8 * s, 272), (x - 4 * s, 285), (x + 6 * s, 305)], 4), NEGRE)
    # cap
    cap = c.el(c.mascara(), 256, 275, 165, 195)
    c.pinta(cap, PELL, OUTLINE)

    # cabell: part de dalt del cap tallada per un serrell ondulat + punxes
    serrell = [(90, 262), (104, 215), (122, 182), (148, 172), (172, 142), (208, 162),
               (240, 126), (274, 156), (306, 124), (338, 158), (366, 140), (392, 172),
               (408, 184), (420, 225), (424, 262)]
    zona = c.poly(c.mascara(), [(0, 0), (0, 262)] + serrell + [(512, 262), (512, 0)])
    cabell = interseccio(zona, c.el(c.mascara(), 256, 272, 172, 202))
    punxes = c.mascara()
    for tri in ([(160, 100), (170, 36), (215, 80)],
                [(205, 80), (248, 18), (282, 76)],
                [(262, 76), (318, 30), (320, 92)],
                [(310, 90), (366, 62), (350, 118)]):
        c.poly(punxes, tri)
    c.pinta(unio(cabell, punxes), CABELL, OUTLINE)
    # reflexos del cabell
    c.pinta(c.linia(c.mascara(), [(205, 95), (232, 70)], 5), (140, 95, 60))
    c.pinta(c.linia(c.mascara(), [(290, 92), (310, 72)], 5), (140, 95, 60))

    # celles (fixes a la cara)
    c.pinta(c.linia(c.mascara(), corba(lambda t: 196 - 10 * (1 - t * t) + 3 * t, 176, 232), 11), CABELL)
    c.pinta(c.linia(c.mascara(), corba(lambda t: 196 - 10 * (1 - t * t) - 3 * t, 280, 336), 11), CABELL)

    # galtes
    for x in (170, 342):
        c.pinta(c.el(c.mascara(), x, 340, 28, 16), GALTES)
    # nas
    c.pinta(c.linia(c.mascara(), [(260, 292), (250, 330), (256, 340), (270, 336)], 5), NEGRE)
    return c.resultat()


# ---------------------------------------------------------------
# Ulls
# ---------------------------------------------------------------
def ull(c, cx, cy, tancat=0.0, mira=(0, 0)):
    """tancat: 0 = obert ... 1 = tancat del tot. mira: desplaçament de la pupil·la."""
    rx, ry = ULL_RX, ULL_RY
    if tancat >= 1:
        # ull tancat: corba cap avall + pestanyes
        f = lambda t: cy + 6 + 10 * (1 - t * t)
        c.pinta(c.linia(c.mascara(), corba(f, cx - rx + 4, cx + rx - 4), 6), NEGRE)
        for dx in (-18, 0, 18):
            y = f(dx / (rx - 4))
            c.pinta(c.linia(c.mascara(), [(cx + dx, y + 2), (cx + dx * 1.2, y + 11)], 4), NEGRE)
        return

    blanc = c.el(c.mascara(), cx, cy, rx, ry)
    c.pinta(blanc, BLANC, OUTLINE)
    px, py = cx + mira[0], cy + 6 + mira[1]
    c.pinta(interseccio(c.el(c.mascara(), px, py, 20, 20), blanc), IRIS)
    c.pinta(interseccio(c.el(c.mascara(), px, py, 11, 11), blanc), NEGRE)
    c.pinta(interseccio(c.el(c.mascara(), px - 7, py - 8, 6, 6), blanc), BLANC)

    if tancat > 0:
        lim = cy - ry + tancat * 2 * ry
        vora = lambda t: lim + 5 * (1 - t * t)
        punts = corba(vora, cx - rx - 2, cx + rx + 2)
        parpella = c.poly(c.mascara(), [(cx - rx - 10, cy - ry - 10)] + punts +
                          [(cx + rx + 10, cy - ry - 10)])
        c.pinta(interseccio(parpella, blanc), PELL)
        c.pinta(interseccio(c.linia(c.mascara(), punts, 6), blanc), NEGRE)


ULLS_FRAMES = [
    ("obert", dict()),
    ("mig", dict(tancat=0.4)),
    ("gairebe", dict(tancat=0.75)),
    ("tancat", dict(tancat=1)),
    ("mira_esq", dict(mira=(-12, 2))),
    ("mira_dre", dict(mira=(12, 2))),
    ("mira_amunt", dict(mira=(0, -14))),
]


def dibuixa_ulls():
    x, y, w, h = ULLS_BOX
    frames = []
    for _, kw in ULLS_FRAMES:
        c = Llenç(w, h, (x, y))
        ull(c, *ULL_E, **kw)
        ull(c, *ULL_D, **kw)
        frames.append(c.resultat())
    return frames


# ---------------------------------------------------------------
# Boca
# ---------------------------------------------------------------
def boca_oberta(c, w, hu, hl, lift=0.0, p=0.7, dents_dalt=True, dents_baix=False,
                llengua=True):
    cx, cy = BOCA_C
    dalt = lambda t: cy - hu * (1 - t * t) ** p + lift * t * t
    baix = lambda t: cy + hl * (1 - t * t) ** p + lift * t * t
    contorn = corba(dalt, cx - w, cx + w) + corba(baix, cx - w, cx + w)[::-1]
    forat = c.poly(c.mascara(), contorn)
    c.pinta(forat, BOCA_INT, OUTLINE)
    if llengua:
        c.pinta(interseccio(c.el(c.mascara(), cx, cy + hl * 0.95, w * 0.55, hl * 0.55), forat), LLENGUA)
    if dents_dalt:
        m = c.poly(c.mascara(), [(cx - w - 5, cy - hu - 20)] +
                   corba(lambda t: dalt(t) + 7, cx - w - 5, cx + w + 5) + [(cx + w + 5, cy - hu - 20)])
        c.pinta(interseccio(m, forat), BLANC)
    if dents_baix:
        m = c.poly(c.mascara(), [(cx - w - 5, cy + hl + 20)] +
                   corba(lambda t: baix(t) - 6, cx - w - 5, cx + w + 5) + [(cx + w + 5, cy + hl + 20)])
        c.pinta(interseccio(m, forat), BLANC)
    # tornem a passar el contorn per damunt de les dents
    c.pinta(c.linia(c.mascara(), contorn + [contorn[0]], 5), NEGRE)


def fossetes(c, w, y):
    cx, _ = BOCA_C
    for s in (-1, 1):
        c.pinta(c.linia(c.mascara(), [(cx + s * (w - 3), y - 6), (cx + s * (w + 5), y + 3)], 4), NEGRE)


def b_repos(c):
    cx, cy = BOCA_C
    c.pinta(c.linia(c.mascara(), corba(lambda t: cy - 4 + 8 * (1 - t * t), cx - 42, cx + 42), 6), NEGRE)
    fossetes(c, 44, cy - 4)


def b_mbp(c):
    cx, cy = BOCA_C
    c.pinta(c.linia(c.mascara(), corba(lambda t: cy + 2 * (1 - t * t), cx - 34, cx + 34), 8), NEGRE)
    c.pinta(c.linia(c.mascara(), corba(lambda t: cy + 16 - 3 * (1 - t * t), cx - 14, cx + 14, 10), 4), NEGRE)


def b_fv(c):
    boca_oberta(c, 40, 6, 9, lift=-2, llengua=False)
    cx, cy = BOCA_C
    c.pinta(c.linia(c.mascara(), corba(lambda t: cy + 18 - 3 * (1 - t * t), cx - 22, cx + 22, 10), 4), NEGRE)


BOCA_FRAMES = [
    ("repos", b_repos),
    ("mbp", b_mbp),
    ("petita", lambda c: boca_oberta(c, 34, 4, 10, lift=-2, llengua=False)),
    ("mitjana", lambda c: boca_oberta(c, 42, 8, 22, lift=-3)),
    ("A", lambda c: boca_oberta(c, 50, 12, 38, lift=-4)),
    ("E", lambda c: boca_oberta(c, 54, 6, 14, lift=-6, dents_baix=True, llengua=False)),
    ("O", lambda c: boca_oberta(c, 24, 18, 26, p=0.5, dents_dalt=False)),
    ("U", lambda c: boca_oberta(c, 15, 11, 13, p=0.5, dents_dalt=False, llengua=False)),
    ("FV", b_fv),
]


def dibuixa_boca():
    x, y, w, h = BOCA_BOX
    frames = []
    for _, fn in BOCA_FRAMES:
        c = Llenç(w, h, (x, y))
        fn(c)
        frames.append(c.resultat())
    return frames


# ---------------------------------------------------------------
# Spritesheets i layout
# ---------------------------------------------------------------
def spritesheet(frames):
    fw, fh = frames[0].size
    full = Image.new("RGBA", (fw * len(frames), fh), (0, 0, 0, 0))
    for i, f in enumerate(frames):
        full.paste(f, (i * fw, 0))
    return full


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cara = dibuixa_cara()
    cara.save(os.path.join(OUT_DIR, "cara.png"))

    ulls = dibuixa_ulls()
    spritesheet(ulls).save(os.path.join(OUT_DIR, "ulls_spritesheet.png"))
    boca = dibuixa_boca()
    spritesheet(boca).save(os.path.join(OUT_DIR, "boca_spritesheet.png"))

    def info(fitxer, box, frames, noms):
        return {
            "fitxer": fitxer,
            "frame_w": frames[0].size[0],
            "frame_h": frames[0].size[1],
            "frames": noms,
            "pos": [round(box[0] * OUT), round(box[1] * OUT)],  # relativa a la cara
        }

    layout = {
        "cara": {"fitxer": "cara.png", "w": cara.size[0], "h": cara.size[1]},
        "ulls": info("ulls_spritesheet.png", ULLS_BOX, ulls, [n for n, _ in ULLS_FRAMES]),
        "boca": info("boca_spritesheet.png", BOCA_BOX, boca, [n for n, _ in BOCA_FRAMES]),
    }
    with open(os.path.join(OUT_DIR, "cara_layout.json"), "w", encoding="utf-8") as f:
        json.dump(layout, f, indent=2, ensure_ascii=False)
    print(json.dumps(layout, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
