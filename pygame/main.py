import json
import math
import os
import random
import wave

import numpy as np
import pygame

from audio_veu import AnalisiVeu, Parametres, Reproductor

# -----------------------------
# Configuració
# -----------------------------
WIDTH, HEIGHT = 1920, 1080
FPS = 60
FONS = (38, 44, 60)         # color de fons si el personatge no en defineix cap
IMG_DIR = "img_retrat"      # carpeta del personatge ("img" = la cara de còmic)
# AUDIO = "audio/xgr-h-cen-20260930_201949-josep_pla.wav" # "audio/gravacio_joan_260923.wav"
AUDIO = "audio/us4_bal_jp2-h-bal-20261001_125753-5-josep-pla-2.wav"
PANTALLA_COMPLETA = True
BALANCEIG = True            # petit moviment del cap mentre parla
DESFASAMENT_MS = 0          # + si la boca va endarrerida respecte el so, - si va avançada

# Detecció de silencis (si els canvies, l'anàlisi es refà automàticament)
Parametres.LLINDAR = 0.28         # puja'l si la boca s'obre amb soroll; baixa'l si no s'obre amb veu fluixa
Parametres.HISTERESI_DB = 5.0
Parametres.SILENCI_MIN_MS = 150   # silencis més curts no tanquen la boca
Parametres.VEU_MIN_MS = 70        # sorolls més curts no obren la boca

# Mixer a la mateixa freqüència que el fitxer (sense remostreig)
with wave.open(AUDIO, "rb") as _w:
    _freq = _w.getframerate()
pygame.mixer.pre_init(_freq, -16, 2, 1024)
pygame.init()
flags = pygame.SCALED | (pygame.FULLSCREEN if PANTALLA_COMPLETA else 0)
screen = pygame.display.set_mode((WIDTH, HEIGHT), flags)
pygame.display.set_caption("Cara animada")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 34)
font_petita = pygame.font.Font(None, 26)

ACCENT = (90, 170, 255)
GRIS = (120, 128, 150)
TEXT = (230, 232, 240)


# -----------------------------
# Spritesheets
# -----------------------------
class SpriteSheet:
    """Talla un spritesheet horitzontal en frames i permet accedir-hi per nom."""

    def __init__(self, info):
        full = pygame.image.load(os.path.join(IMG_DIR, info["fitxer"])).convert_alpha()
        w, h = info["frame_w"], info["frame_h"]
        self.frames = [full.subsurface((i * w, 0, w, h)) for i in range(full.get_width() // w)]
        self.index = {nom: i for i, nom in enumerate(info["frames"])}
        self.pos = tuple(info["pos"])        # posició relativa a la cara

    def __getitem__(self, nom):
        return self.frames[self.index[nom]]


with open(os.path.join(IMG_DIR, "cara_layout.json"), encoding="utf-8") as f:
    layout = json.load(f)

cara = pygame.image.load(os.path.join(IMG_DIR, layout["cara"]["fitxer"])).convert_alpha()
ulls = SpriteSheet(layout["ulls"])
boca = SpriteSheet(layout["boca"])
if "fons" in layout["cara"]:
    FONS = tuple(layout["cara"]["fons"])


# -----------------------------
# Animador genèric: reprodueix una seqüència [(frame, ms), ...]
# -----------------------------
class Sequencia:
    def __init__(self, repos):
        self.repos = repos
        self.passos = []
        self.t = 0

    def reprodueix(self, passos):
        self.passos = list(passos)
        self.t = 0

    @property
    def activa(self):
        return bool(self.passos)

    def update(self, dt):
        if not self.passos:
            return
        self.t += dt
        while self.passos and self.t >= self.passos[0][1]:
            self.t -= self.passos[0][1]
            self.passos.pop(0)

    @property
    def frame(self):
        return self.passos[0][0] if self.passos else self.repos


# -----------------------------
# Ulls: parpelleig natural + mirades
# -----------------------------
# Configuració de l'animació: ve del cara_layout.json de cada personatge.
# Si no n'hi ha, es fan servir aquests valors (els de la cara de còmic).
ANIM_PER_DEFECTE = {
    "parpelleig": [["mig", 35], ["gairebe", 30], ["tancat", 70], ["gairebe", 35], ["mig", 40]],
    "mirades": ["mira_esq", "mira_dre", "mira_amunt"],
    "boca": {
        "repos": "repos",
        "inici": "petita",
        "fluix": {"petita": 4, "U": 2, "mbp": 2, "E": 2, "FV": 1},
        "mig": {"mitjana": 5, "E": 3, "O": 3, "petita": 1},
        "fort": {"A": 5, "mitjana": 2, "O": 2},
    },
}
ANIM = {**ANIM_PER_DEFECTE, **layout.get("animacio", {})}

# comprovem que tots els noms de frames existeixen als spritesheets
_falten = [n for n, _ in ANIM["parpelleig"] if n not in ulls.index]
_b = ANIM["boca"]
_falten += [n for n in [_b["repos"], _b["inici"], *_b["fluix"], *_b["mig"], *_b["fort"]] if n not in boca.index]
if _falten:
    raise SystemExit(f"cara_layout.json fa servir frames que no existeixen: {sorted(set(_falten))}")


class Ulls:
    def __init__(self):
        self.obert = layout["ulls"]["frames"][0]           # el primer frame = ulls oberts
        self.parpelleig = [tuple(p) for p in ANIM["parpelleig"]]
        self.mirades = [m for m in ANIM["mirades"] if m in ulls.index]
        self.seq = Sequencia(self.obert)
        self.mirada = self.obert
        self.proper_parpelleig = random.randint(2000, 5000)
        self.proper_mirada = random.randint(3000, 7000)
        self.fi_mirada = 0

    def update(self, dt):
        self.seq.update(dt)
        self.proper_parpelleig -= dt
        self.proper_mirada -= dt

        if self.proper_parpelleig <= 0 and not self.seq.activa:
            passos = list(self.parpelleig)
            if random.random() < 0.2:                       # de tant en tant, doble parpelleig
                passos += [(self.obert, 90)] + self.parpelleig
            self.seq.reprodueix(passos)
            self.proper_parpelleig = random.randint(2000, 5500)

        if not self.mirades:
            return
        if self.mirada != self.obert:
            self.fi_mirada -= dt
            if self.fi_mirada <= 0:
                self.mirada = self.obert
        elif self.proper_mirada <= 0:
            self.mirada = random.choice(self.mirades)
            self.fi_mirada = random.randint(600, 1600)
            self.proper_mirada = random.randint(4000, 9000)

    @property
    def frame(self):
        return self.seq.frame if self.seq.activa else self.mirada


# -----------------------------
# Boca sincronitzada amb l'àudio
# -----------------------------
class Boca:
    def __init__(self):
        cfg = ANIM["boca"]
        self.repos, self.inici = cfg["repos"], cfg["inici"]
        # formes segons el volum del moment
        self.FLUIX, self.MIG, self.FORT = cfg["fluix"], cfg["mig"], cfg["fort"]
        self.frame = self.repos
        self.temps_frame = 0
        self.grup = None
        self.parlava = False

    def update(self, dt, veu, nivell):
        if not veu:
            self.frame, self.grup, self.parlava = self.repos, None, False
            return
        grup = self.FLUIX if nivell < 0.3 else self.MIG if nivell < 0.65 else self.FORT
        self.temps_frame -= dt
        if not self.parlava:                              # inici de frase
            self.frame, self.temps_frame = self.inici, 50
            self.parlava = True
        elif grup is not self.grup or self.temps_frame <= 0:
            noms, pesos = zip(*grup.items())
            nou = random.choices(noms, pesos)[0]
            if nou == self.frame and len(noms) > 1:
                nou = random.choices(noms, pesos)[0]
            self.frame = nou
            self.temps_frame = random.randint(70, 130)
        self.grup = grup


# -----------------------------
# Control d'àudio (barra inferior)
# -----------------------------
ALT_PANELL = 110


def mmss(ms):
    s = int(ms // 1000)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class Panell:
    def __init__(self, repr_, analisi):
        self.r, self.a = repr_, analisi
        y = HEIGHT - ALT_PANELL
        self.rect = pygame.Rect(0, y, WIDTH, ALT_PANELL)
        self.b_play = pygame.Rect(40, y + 25, 60, 60)
        self.b_stop = pygame.Rect(115, y + 25, 60, 60)
        self.barra = pygame.Rect(210, y + 30, WIDTH - 210 - 220, 50)
        self.ona = self._dibuixa_ona()
        self.arrossegant = False

    def _dibuixa_ona(self):
        """Resum de tota la gravació: blau = veu detectada, gris = silenci."""
        s = pygame.Surface(self.barra.size, pygame.SRCALPHA)
        w, h = self.barra.size
        n = len(self.a.veu)
        for x in range(w):
            i0 = int(x * n / w)
            i1 = max(int((x + 1) * n / w), i0 + 1)
            niv = float(self.a.nivell[i0:i1].max())
            veu = float(self.a.veu[i0:i1].mean())
            alt = max(2, int(niv * (h - 6)))
            col = tuple(int(g + (a - g) * min(1, veu * 2)) for a, g in zip(ACCENT, GRIS))
            pygame.draw.line(s, col, (x, (h - alt) // 2), (x, (h + alt) // 2))
        return s

    def gestiona(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.b_play.collidepoint(event.pos):
                self.r.play_pausa()
            elif self.b_stop.collidepoint(event.pos):
                self.r.stop()
            elif self.barra.collidepoint(event.pos):
                self.arrossegant = True
                self._salta(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.arrossegant = False
        elif event.type == pygame.MOUSEMOTION and self.arrossegant:
            self._salta(event.pos[0])

    def _salta(self, x):
        f = (x - self.barra.x) / self.barra.w
        self.r.salta(max(0, min(1, f)) * self.r.durada_ms)

    def dibuixa(self, surf):
        pygame.draw.rect(surf, (22, 26, 38), self.rect)
        pygame.draw.line(surf, (60, 68, 90), self.rect.topleft, self.rect.topright, 2)

        b = self.b_play
        pygame.draw.circle(surf, ACCENT, b.center, 30)
        cx, cy = b.center
        if self.r.estat == "play":
            pygame.draw.rect(surf, (20, 24, 34), (cx - 11, cy - 13, 8, 26))
            pygame.draw.rect(surf, (20, 24, 34), (cx + 3, cy - 13, 8, 26))
        else:
            pygame.draw.polygon(surf, (20, 24, 34), [(cx - 8, cy - 14), (cx - 8, cy + 14), (cx + 15, cy)])
        b = self.b_stop
        pygame.draw.circle(surf, (70, 78, 100), b.center, 30)
        pygame.draw.rect(surf, TEXT, (b.centerx - 11, b.centery - 11, 22, 22))

        surf.blit(self.ona, self.barra.topleft)
        f = self.r.pos_ms / self.r.durada_ms if self.r.durada_ms else 0
        xh = self.barra.x + int(f * self.barra.w)
        if xh > self.barra.x:
            tint = pygame.Surface((xh - self.barra.x, self.barra.h), pygame.SRCALPHA)
            tint.fill((255, 255, 255, 28))
            surf.blit(tint, self.barra.topleft)
        pygame.draw.line(surf, (255, 255, 255), (xh, self.barra.y - 6), (xh, self.barra.bottom + 6), 3)

        t = f"{mmss(self.r.pos_ms)} / {mmss(self.r.durada_ms)}"
        surf.blit(font.render(t, True, TEXT), (self.barra.right + 25, self.barra.y + 4))
        ajuda = ("ESPAI play/pausa  ·  S stop  ·  fletxes: -5 s / +5 s  ·  clic a l'ona: saltar  ·  "
                 "D depuració  ·  H amagar controls  ·  F11 pantalla completa  ·  ESC sortir")
        surf.blit(font_petita.render(ajuda, True, GRIS), (self.barra.x, self.barra.bottom + 6))


# -----------------------------
# Vista de depuració (tecla D): ±4 s al voltant del moment actual
# -----------------------------
class Depuracio:
    FINESTRA_MS = 4000

    def __init__(self, analisi):
        self.a = analisi
        valid = analisi.db[analisi.db > analisi.db.max() - 110]     # sense silenci digital
        self.db_min, self.db_max = (float(v) for v in np.percentile(valid, [2, 99.9]))
        self.db_min -= 3
        self.rect = pygame.Rect(210, HEIGHT - ALT_PANELL - 210, WIDTH - 210 - 220, 190)

    def dibuixa(self, surf, pos_ms, veu_ara):
        r = self.rect
        fons = pygame.Surface(r.size, pygame.SRCALPHA)
        fons.fill((15, 18, 28, 225))
        surf.blit(fons, r.topleft)
        pas = self.a.PAS_MS
        i_c = int(pos_ms // pas)
        n_mig = self.FINESTRA_MS // pas
        i0, i1 = i_c - n_mig, i_c + n_mig
        escala_x = r.w / (i1 - i0)

        def y_de(db):
            f = (float(db) - self.db_min) / (self.db_max - self.db_min)
            return float(r.bottom - 10 - max(0.0, min(1.0, f)) * (r.h - 40))

        # zones on hi ha veu
        for i in range(max(i0, 0), min(i1, len(self.a.veu))):
            if self.a.veu[i]:
                x = r.x + (i - i0) * escala_x
                pygame.draw.line(surf, (40, 80, 130), (x, r.y + 30), (x, r.bottom - 5), max(1, int(escala_x + 1)))
        punts_db, punts_ll = [], []
        for i in range(max(i0, 0), min(i1, len(self.a.db))):
            x = r.x + (i - i0) * escala_x
            punts_db.append((x, y_de(self.a.db[i])))
            punts_ll.append((x, y_de(self.a.llindar[i])))
        if len(punts_db) > 1:
            pygame.draw.lines(surf, TEXT, False, punts_db, 2)
            pygame.draw.lines(surf, (255, 110, 110), False, punts_ll, 2)
        pygame.draw.line(surf, (255, 255, 255), (r.centerx, r.y + 30), (r.centerx, r.bottom), 2)

        txt = (f"nivell (blanc)  ·  llindar (vermell)  ·  veu detectada (blau)      "
               f"ara: {'VEU' if veu_ara else 'silenci'}   ·   LLINDAR={Parametres.LLINDAR}")
        surf.blit(font_petita.render(txt, True, TEXT), (r.x + 10, r.y + 8))


# -----------------------------
# Pantalla de càrrega mentre s'analitza l'àudio (només la primera vegada)
# -----------------------------
def mostra_progres(fraccio):
    pygame.event.pump()
    screen.fill(FONS)
    msg = font.render(f"Analitzant l'àudio… {int(fraccio * 100)} %", True, TEXT)
    screen.blit(msg, msg.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 30)))
    barra = pygame.Rect(WIDTH // 2 - 300, HEIGHT // 2 + 10, 600, 16)
    pygame.draw.rect(screen, (60, 68, 90), barra, border_radius=8)
    pygame.draw.rect(screen, ACCENT, (barra.x, barra.y, int(barra.w * fraccio), barra.h), border_radius=8)
    pygame.display.flip()


# -----------------------------
# Inicialització
# -----------------------------
mostra_progres(0)
analisi = AnalisiVeu(AUDIO, progres=mostra_progres)
reproductor = Reproductor(AUDIO)
panell = Panell(reproductor, analisi)
depuracio = Depuracio(analisi)
ulls_anim = Ulls()
boca_anim = Boca()
mostra_panell = True
mostra_depuracio = False
temps = 0


def posicio_cara():
    baix = HEIGHT - (ALT_PANELL if mostra_panell else 0)
    return (WIDTH - cara.get_width()) // 2, baix - cara.get_height() + 6


pygame.mouse.set_visible(True)

running = True
while running:
    dt = clock.tick(FPS)
    temps += dt

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE:
                reproductor.play_pausa()
            elif event.key == pygame.K_s:
                reproductor.stop()
            elif event.key == pygame.K_RIGHT:
                reproductor.salta(reproductor.pos_ms + 5000)
            elif event.key == pygame.K_LEFT:
                reproductor.salta(reproductor.pos_ms - 5000)
            elif event.key == pygame.K_d:
                mostra_depuracio = not mostra_depuracio
            elif event.key == pygame.K_h:
                mostra_panell = not mostra_panell
                pygame.mouse.set_visible(mostra_panell or not PANTALLA_COMPLETA)
            elif event.key == pygame.K_F11:
                PANTALLA_COMPLETA = not PANTALLA_COMPLETA
                try:
                    pygame.display.toggle_fullscreen()
                except pygame.error:
                    flags = pygame.SCALED | (pygame.FULLSCREEN if PANTALLA_COMPLETA else 0)
                    screen = pygame.display.set_mode((WIDTH, HEIGHT), flags)
        if mostra_panell:
            panell.gestiona(event)

    reproductor.update()
    pos = reproductor.pos_ms
    if reproductor.estat == "play":
        veu, nivell = analisi.a(pos - DESFASAMENT_MS)
    else:
        veu, nivell = False, 0.0          # en pausa o stop, boca tancada
    boca_anim.update(dt, veu, nivell)
    ulls_anim.update(dt)

    dx = dy = 0
    if BALANCEIG and veu:
        dy = round(3 * math.sin(temps / 260))
        dx = round(2 * math.sin(temps / 610))
    x, y = posicio_cara()
    x, y = x + dx, y + dy

    screen.fill(FONS)
    screen.blit(cara, (x, y))
    screen.blit(ulls[ulls_anim.frame], (x + ulls.pos[0], y + ulls.pos[1]))
    screen.blit(boca[boca_anim.frame], (x + boca.pos[0], y + boca.pos[1]))
    if mostra_panell:
        panell.dibuixa(screen)
        if mostra_depuracio:
            depuracio.dibuixa(screen, pos, veu)
    pygame.display.flip()

pygame.quit()
