import pygame
import random

pygame.init()

# -----------------------------
# Configuració
# -----------------------------
WIDTH, HEIGHT = 1920, 1080
FPS = 30

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Cara animada")

clock = pygame.time.Clock()

# -----------------------------
# Carreguem les imatges
# -----------------------------
cara = pygame.image.load("img/cara.png").convert_alpha()


ulls = [
    pygame.image.load("img/boca/ulls_01.png").convert_alpha(),
    pygame.image.load("img/boca/ulls_02.png").convert_alpha(),
    pygame.image.load("img/boca/ulls_03.png").convert_alpha(),
    pygame.image.load("img/boca/ulls_04.png").convert_alpha(),
    pygame.image.load("img/boca/ulls_05.png").convert_alpha(),
    pygame.image.load("img/boca/ulls_06.png").convert_alpha(),
    pygame.image.load("img/boca/ulls_07.png").convert_alpha(),
    pygame.image.load("img/boca/ulls_08.png").convert_alpha(),
    pygame.image.load("img/boca/ulls_09.png").convert_alpha(),
    pygame.image.load("img/boca/ulls_10.png").convert_alpha(),
]

llavis = [
    pygame.image.load("img/boca/boca_01.png").convert_alpha(),
    pygame.image.load("img/boca/boca_02.png").convert_alpha(),
    pygame.image.load("img/boca/boca_03.png").convert_alpha(),
    pygame.image.load("img/boca/boca_04.png").convert_alpha(),
    pygame.image.load("img/boca/boca_05.png").convert_alpha(),
    pygame.image.load("img/boca/boca_06.png").convert_alpha(),
    pygame.image.load("img/boca/boca_07.png").convert_alpha(),
    pygame.image.load("img/boca/boca_08.png").convert_alpha(),
    pygame.image.load("img/boca/boca_09.png").convert_alpha(),
    pygame.image.load("img/boca/boca_10.png").convert_alpha(),
    pygame.image.load("img/boca/boca_11.png").convert_alpha(),
    pygame.image.load("img/boca/boca_12.png").convert_alpha(),
    pygame.image.load("img/boca/boca_13.png").convert_alpha(),
    pygame.image.load("img/boca/boca_14.png").convert_alpha(),
    pygame.image.load("img/boca/boca_15.png").convert_alpha(),
    pygame.image.load("img/boca/boca_16.png").convert_alpha(),
    pygame.image.load("img/boca/boca_17.png").convert_alpha(),
    pygame.image.load("img/boca/boca_18.png").convert_alpha(),
    pygame.image.load("img/boca/boca_19.png").convert_alpha(),
    pygame.image.load("img/boca/boca_20.png").convert_alpha(),
]

# Posició de les capes
POS_CARA = (0, 0)
POS_ULlS = (300, 500)
POS_LLAVIS = (500, 800)

# -----------------------------
# Estat de l'animació
# -----------------------------
ull_index = 0
llavi_index = 0

temps_parpelleig = 0
temps_llavis = 0

# Cada quant canvien els llavis
INTERVAL_LLAVIS = 120       # mil·lisegons (temps entre frames)

# Parpelleig
parpelleig_proper = random.randint(2000, 5000)
parpellejant = False
temps_tancats = 0

running = True

while running:

    # -------------------------
    # Esdeveniments
    # -------------------------
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        # ESC per sortir
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False

    # Temps des de l'últim frame
    dt = clock.tick(FPS)
    temps_parpelleig += dt
    temps_llavis += dt

    # -------------------------
    # Animació dels llavis
    # -------------------------
    if temps_llavis >= INTERVAL_LLAVIS:
        temps_llavis = 0

        # Només animem si està "parlant"
        llavi_index += 1
        if llavi_index >= len(llavis):
            llavi_index = 1

    # -------------------------
    # Parpelleig
    # -------------------------
    if not parpellejant:
        if temps_parpelleig >= parpelleig_proper:
            parpellejant = True
            temps_tancats = 0
            ull_index = 1

    else:
        temps_tancats += dt

        # Manté els ulls tancats 120 ms
        if temps_tancats >= 120:
            parpellejant = False
            ull_index = 0
            temps_parpelleig = 0
            parpelleig_proper = random.randint(2000, 5000)

    # -------------------------
    # Dibuixem la cara
    # -------------------------
    screen.fill((0, 0, 0))

    screen.blit(cara, POS_CARA)
    screen.blit(ulls[ull_index], POS_ULlS)
    screen.blit(llavis[llavi_index], POS_LLAVIS)

    pygame.display.flip()

pygame.quit()
