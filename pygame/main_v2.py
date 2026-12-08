import json
import math
import os
import random

import pygame

# -----------------------------
# Configuració
# -----------------------------
WIDTH, HEIGHT = 1920, 1080
FPS = 60
FONS = (38, 44, 60)
IMG_DIR = "img"
BALANCEIG = True          # petit moviment del cap mentre parla

PANTALLA_COMPLETA = True

pygame.init()
# SCALED: treballem sempre a 1920x1080 i pygame ho escala a la resolució real
# de la pantalla (mantenint la proporció), sigui quina sigui.
flags = pygame.SCALED | (pygame.FULLSCREEN if PANTALLA_COMPLETA else 0)
screen = pygame.display.set_mode((WIDTH, HEIGHT), flags)
pygame.display.set_caption("Cara animada  —  ESPAI: parlar / callar   F11: pantalla completa   ESC: sortir")
pygame.mouse.set_visible(not PANTALLA_COMPLETA)
clock = pygame.time.Clock()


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

# La cara centrada i recolzada a baix (la camisa toca la vora inferior).
# Ulls i boca ja venen posicionats respecte la cara (cara_layout.json).
POS_CARA = ((WIDTH - cara.get_width()) // 2, HEIGHT - cara.get_height() + 6)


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

        # mirar cap a un costat una estona i tornar al centre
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
# Boca: síl·labes aleatòries amb pauses entre paraules
# -----------------------------
class Boca:
    # formes de boca i quantes vegades surten (pes)
    VISEMES = {"A": 5, "mitjana": 6, "E": 4, "O": 3, "petita": 5, "U": 2, "mbp": 3, "FV": 1}

    def __init__(self):
        self.seq = Sequencia("repos")
        self.parlant = False

    def update(self, dt):
        self.seq.update(dt)
        if self.parlant and not self.seq.activa:
            self.seq.reprodueix(self.paraula())

    def paraula(self):
        noms, pesos = zip(*self.VISEMES.items())
        passos, anterior = [], None
        for _ in range(random.randint(2, 6)):               # síl·labes de la paraula
            v = random.choices(noms, pesos)[0]
            while v == anterior:
                v = random.choices(noms, pesos)[0]
            anterior = v
            passos.append((v, random.randint(70, 140)))
            if random.random() < 0.3:                       # transició suau
                passos.append(("petita", 40))
        pausa = random.choice(["repos", "mbp"])
        passos.append((pausa, random.randint(90, 350)))     # pausa entre paraules
        return passos

    @property
    def frame(self):
        return self.seq.frame


ulls_anim = Ulls()
boca_anim = Boca()
boca_anim.parlant = True
temps = 0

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
                boca_anim.parlant = not boca_anim.parlant
            elif event.key == pygame.K_F11:
                PANTALLA_COMPLETA = not PANTALLA_COMPLETA
                try:
                    pygame.display.toggle_fullscreen()
                except pygame.error:
                    # alguns sistemes no ho suporten: tornem a crear la finestra
                    flags = pygame.SCALED | (pygame.FULLSCREEN if PANTALLA_COMPLETA else 0)
                    screen = pygame.display.set_mode((WIDTH, HEIGHT), flags)
                pygame.mouse.set_visible(not PANTALLA_COMPLETA)

    ulls_anim.update(dt)
    boca_anim.update(dt)

    # petit balanceig del cap mentre parla
    dx = dy = 0
    if BALANCEIG and boca_anim.parlant:
        dy = round(3 * math.sin(temps / 260))
        dx = round(2 * math.sin(temps / 610))
    x, y = POS_CARA[0] + dx, POS_CARA[1] + dy

    screen.fill(FONS)
    screen.blit(cara, (x, y))
    screen.blit(ulls[ulls_anim.frame], (x + ulls.pos[0], y + ulls.pos[1]))
    screen.blit(boca[boca_anim.frame], (x + boca.pos[0], y + boca.pos[1]))
    pygame.display.flip()

pygame.quit()
