import json
import math
import os
import random

import numpy as np
import pygame

# -----------------------------
# Configuració
# -----------------------------
WIDTH, HEIGHT = 1920, 1080
FPS = 60
FONS = (38, 44, 60)
IMG_DIR = "img"
AUDIO = "audio/gravacio_joan_260923.wav" # "audio/gravacio2.wav"
PANTALLA_COMPLETA = True
BALANCEIG = True           # petit moviment del cap mentre parla

# Detecció de silencis (ajusta-ho si cal per a cada gravació)
LLINDAR = 0.30             # 0..1: entre el soroll de fons (0) i la veu forta (1)
HISTERESI_DB = 4           # per tancar la boca cal baixar aquests dB sota el llindar
SILENCI_MIN_MS = 160       # silencis més curts no tanquen la boca
VEU_MIN_MS = 60            # sorolls més curts no obren la boca
DESFASAMENT_MS = 0         # + si la boca va avançada respecte el so, - si va endarrerida

pygame.mixer.pre_init(44100, -16, 2, 512)     # buffer petit = menys retard
pygame.init()
flags = pygame.SCALED | (pygame.FULLSCREEN if PANTALLA_COMPLETA else 0)
screen = pygame.display.set_mode((WIDTH, HEIGHT), flags)
pygame.display.set_caption("Cara animada")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 34)
font_petita = pygame.font.Font(None, 26)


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
class Ulls:
    PARPELLEIG = [("mig", 35), ("gairebe", 30), ("tancat", 70), ("gairebe", 35), ("mig", 40)]

    def __init__(self):
        self.seq = Sequencia("obert")
        self.mirada = "obert"
        self.proper_parpelleig = random.randint(2000, 5000)
        self.proper_mirada = random.randint(3000, 7000)
        self.fi_mirada = 0

    def update(self, dt):
        self.seq.update(dt)
        self.proper_parpelleig -= dt
        self.proper_mirada -= dt

        if self.proper_parpelleig <= 0 and not self.seq.activa:
            passos = list(self.PARPELLEIG)
            if random.random() < 0.2:                       # de tant en tant, doble parpelleig
                passos += [("obert", 90)] + self.PARPELLEIG
            self.seq.reprodueix(passos)
            self.proper_parpelleig = random.randint(2000, 5500)

        if self.mirada != "obert":
            self.fi_mirada -= dt
            if self.fi_mirada <= 0:
                self.mirada = "obert"
        elif self.proper_mirada <= 0:
            self.mirada = random.choice(["mira_esq", "mira_dre", "mira_amunt"])
            self.fi_mirada = random.randint(600, 1600)
            self.proper_mirada = random.randint(4000, 9000)

    @property
    def frame(self):
        return self.seq.frame if self.seq.activa else self.mirada


# -----------------------------
# Anàlisi de l'àudio: on hi ha veu i amb quina intensitat
# -----------------------------
class AnalisiVeu:
    """Precalcula, cada 10 ms, si hi ha veu (True/False) i el nivell (0..1)."""
    PAS_MS = 10

    def __init__(self, mostres, freq):
        mono = mostres.astype(np.float32)
        if mono.ndim == 2:
            mono = mono.mean(axis=1)
        pas = int(freq * self.PAS_MS / 1000)
        n = len(mono) // pas
        blocs = mono[: n * pas].reshape(n, pas)
        rms = np.sqrt((blocs ** 2).mean(axis=1)) + 1e-6
        db = 20 * np.log10(rms)
        db = np.convolve(db, np.ones(3) / 3, mode="same")           # suavitzat

        fons = np.percentile(db, 10)                                # soroll de fons
        fort = np.percentile(db, 98)                                # veu forta
        obre = fons + LLINDAR * (fort - fons)
        tanca = obre - HISTERESI_DB

        # llindar amb histèresi
        veu = np.zeros(n, dtype=bool)
        actiu = False
        for i, d in enumerate(db):
            actiu = d > (tanca if actiu else obre)
            veu[i] = actiu

        # omplim silencis curts i eliminem veu massa curta
        veu = self._neteja(veu, False, SILENCI_MIN_MS // self.PAS_MS)
        veu = self._neteja(veu, True, VEU_MIN_MS // self.PAS_MS)

        self.veu = veu
        self.nivell = np.clip((db - tanca) / max(fort - tanca, 1e-6), 0, 1)
        self.durada_ms = n * self.PAS_MS

    @staticmethod
    def _neteja(v, valor, minim):
        """Converteix trams de 'valor' més curts que 'minim' al valor contrari."""
        v = v.copy()
        i, n = 0, len(v)
        while i < n:
            if v[i] == valor:
                j = i
                while j < n and v[j] == valor:
                    j += 1
                if j - i < minim and i > 0 and j < n:   # no toquem els extrems
                    v[i:j] = not valor
                i = j
            else:
                i += 1
        return v

    def a(self, ms):
        i = int(ms // self.PAS_MS)
        if 0 <= i < len(self.veu):
            return bool(self.veu[i]), float(self.nivell[i])
        return False, 0.0


# -----------------------------
# Reproductor: play / pause / stop / saltar
# -----------------------------
class Reproductor:
    def __init__(self, fitxer):
        self.so = pygame.mixer.Sound(fitxer)
        self.mostres = pygame.sndarray.array(self.so)   # ja en el format del mixer
        self.freq = pygame.mixer.get_init()[0]
        self.durada_ms = len(self.mostres) * 1000 / self.freq
        self.canal = None
        self.estat = "stop"          # "play" | "pausa" | "stop"
        self.pos_ms = 0.0

    def _arrenca(self, des_de_ms):
        inici = int(des_de_ms * self.freq / 1000)
        so = self.so if inici == 0 else pygame.sndarray.make_sound(
            np.ascontiguousarray(self.mostres[inici:]))
        self.canal = so.play()

    def play(self):
        if self.estat == "play":
            return
        if self.estat == "pausa" and self.canal:
            self.canal.unpause()
        else:
            if self.pos_ms >= self.durada_ms:
                self.pos_ms = 0
            self._arrenca(self.pos_ms)
        self.estat = "play"

    def pausa(self):
        if self.estat == "play":
            self.canal.pause()
            self.estat = "pausa"

    def play_pausa(self):
        self.pausa() if self.estat == "play" else self.play()

    def stop(self):
        if self.canal:
            self.canal.stop()
        self.canal = None
        self.estat = "stop"
        self.pos_ms = 0

    def salta(self, ms):
        ms = max(0.0, min(ms, self.durada_ms))
        estava = self.estat
        if self.canal:
            self.canal.stop()
        self.canal = None
        self.pos_ms = ms
        self.estat = "stop"
        if estava == "play":
            self.play()
        elif estava == "pausa":
            self.estat = "pausa_sense_canal"

    def update(self, dt):
        if self.estat == "play":
            self.pos_ms += dt
            if self.canal is None or not self.canal.get_busy():
                self.stop()                              # ha arribat al final


# -----------------------------
# Boca sincronitzada amb l'àudio
# -----------------------------
class Boca:
    # formes segons el volum del moment
    FLUIX = {"petita": 4, "U": 2, "mbp": 2, "E": 2, "FV": 1}
    MIG = {"mitjana": 5, "E": 3, "O": 3, "petita": 1}
    FORT = {"A": 5, "mitjana": 2, "O": 2}

    def __init__(self):
        self.frame = "repos"
        self.temps_frame = 0
        self.grup = None
        self.parlava = False

    def update(self, dt, veu, nivell):
        if not veu:
            self.frame, self.grup, self.parlava = "repos", None, False
            return
        grup = self.FLUIX if nivell < 0.3 else self.MIG if nivell < 0.65 else self.FORT
        self.temps_frame -= dt
        if not self.parlava:                              # inici de frase
            self.frame, self.temps_frame = "petita", 50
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
ACCENT = (90, 170, 255)
GRIS = (120, 128, 150)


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
        """Forma d'ona de la gravació: blau = veu detectada, gris = silenci."""
        s = pygame.Surface(self.barra.size, pygame.SRCALPHA)
        w, h = self.barra.size
        n = len(self.a.veu)
        for x in range(w):
            i0, i1 = int(x * n / w), max(int((x + 1) * n / w), int(x * n / w) + 1)
            niv = float(self.a.nivell[i0:i1].max()) if i1 > i0 else 0
            veu = bool(self.a.veu[i0:i1].any())
            alt = max(2, int(niv * (h - 6)))
            col = ACCENT if veu else GRIS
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

        # botó play / pausa
        b = self.b_play
        pygame.draw.circle(surf, ACCENT, b.center, 30)
        cx, cy = b.center
        if self.r.estat == "play":
            pygame.draw.rect(surf, (20, 24, 34), (cx - 11, cy - 13, 8, 26))
            pygame.draw.rect(surf, (20, 24, 34), (cx + 3, cy - 13, 8, 26))
        else:
            pygame.draw.polygon(surf, (20, 24, 34), [(cx - 8, cy - 14), (cx - 8, cy + 14), (cx + 15, cy)])
        # botó stop
        b = self.b_stop
        pygame.draw.circle(surf, (70, 78, 100), b.center, 30)
        pygame.draw.rect(surf, (230, 232, 240), (b.centerx - 11, b.centery - 11, 22, 22))

        # forma d'ona + part reproduïda + capçal
        surf.blit(self.ona, self.barra.topleft)
        f = self.r.pos_ms / self.r.durada_ms if self.r.durada_ms else 0
        xh = self.barra.x + int(f * self.barra.w)
        tint = pygame.Surface((xh - self.barra.x, self.barra.h), pygame.SRCALPHA)
        tint.fill((255, 255, 255, 28))
        surf.blit(tint, self.barra.topleft)
        pygame.draw.line(surf, (255, 255, 255), (xh, self.barra.y - 6), (xh, self.barra.bottom + 6), 3)

        # temps
        t = f"{self._mmss(self.r.pos_ms)} / {self._mmss(self.r.durada_ms)}"
        surf.blit(font.render(t, True, (230, 232, 240)), (self.barra.right + 25, self.barra.y + 4))
        ajuda = ("ESPAI play/pausa  ·  S stop  ·  fletxes: -5 s / +5 s  ·  clic a l'ona: saltar  ·  "
                 "H amagar controls  ·  F11 pantalla completa  ·  ESC sortir")
        surf.blit(font_petita.render(ajuda, True, GRIS), (self.barra.x, self.barra.bottom + 6))

    @staticmethod
    def _mmss(ms):
        s = int(ms // 1000)
        return f"{s // 60}:{s % 60:02d}"


# -----------------------------
# Inicialització
# -----------------------------
reproductor = Reproductor(AUDIO)
analisi = AnalisiVeu(reproductor.mostres, reproductor.freq)
panell = Panell(reproductor, analisi)
ulls_anim = Ulls()
boca_anim = Boca()
mostra_panell = True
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

    reproductor.update(dt)
    if reproductor.estat == "play":
        veu, nivell = analisi.a(reproductor.pos_ms + DESFASAMENT_MS)
    else:
        veu, nivell = False, 0.0          # en pausa o stop, boca tancada
    boca_anim.update(dt, veu, nivell)
    ulls_anim.update(dt)

    # petit balanceig del cap mentre parla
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
    pygame.display.flip()

pygame.quit()
