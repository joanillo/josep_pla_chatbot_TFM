"""
Anàlisi de veu i reproductor d'àudio per a la cara animada.

- AnalisiVeu: llegeix el WAV per blocs (no el carrega sencer a memòria), mesura
  l'energia a la banda de la veu (250-3500 Hz, així ignora brunzits i soroll greu)
  i decideix, cada 10 ms, si hi ha veu. El llindar és ADAPTATIU: es calcula per
  a cada tros de la gravació segons el soroll de fons del voltant, de manera que
  funciona encara que el volum o el soroll canviïn al llarg de 30 minuts.
  El resultat es desa en un fitxer .veu.npz al costat del WAV, i la propera
  vegada l'arrencada és immediata.

- Reproductor: reprodueix amb pygame.mixer.music (streaming des del disc) i
  obté la posició del rellotge real de l'àudio, així la boca no es desquadra.
"""
import hashlib
import json
import os
import wave

import numpy as np
import pygame


class Parametres:
    LLINDAR = 0.28          # 0..1: on posem el tall entre soroll de fons (0) i veu (1)
    HISTERESI_DB = 5.0      # per tancar la boca cal baixar aquests dB sota el llindar
    RANG_MIN_DB = 18.0      # separació mínima que suposem entre soroll i veu
    FINESTRA_S = 8          # segons al voltant per calcular el soroll de fons local
    SILENCI_MIN_MS = 150    # silencis més curts no tanquen la boca
    VEU_MIN_MS = 70         # sorolls més curts no obren la boca
    BANDA_HZ = (200, 6000)  # banda de freqüències de la veu (inclou les "s")

    @classmethod
    def clau(cls):
        d = {k: getattr(cls, k) for k in dir(cls) if k.isupper()}
        return json.dumps(d, sort_keys=True)


# ---------------------------------------------------------------------------
# Lectura del WAV per blocs
# ---------------------------------------------------------------------------
def llegeix_wav_per_blocs(fitxer, segons_bloc=30):
    """Retorna (freq, durada_s, generador de blocs mono float32)."""
    w = wave.open(fitxer, "rb")
    freq, canals, amplada, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()

    def converteix(raw):
        if amplada == 1:
            x = np.frombuffer(raw, np.uint8).astype(np.float32) - 128
        elif amplada == 2:
            x = np.frombuffer(raw, "<i2").astype(np.float32)
        elif amplada == 3:
            b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
            x = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
                 | (b[:, 2].astype(np.int8).astype(np.int32) << 16)).astype(np.float32)
        else:
            x = np.frombuffer(raw, "<i4").astype(np.float32)
        return x.reshape(-1, canals).mean(axis=1) if canals > 1 else x

    def blocs():
        with w:
            while True:
                raw = w.readframes(int(freq * segons_bloc))
                if not raw:
                    break
                yield converteix(raw)

    return freq, n / freq, blocs()


# ---------------------------------------------------------------------------
# Anàlisi
# ---------------------------------------------------------------------------
class AnalisiVeu:
    PAS_MS = 10

    def __init__(self, fitxer, progres=None):
        """progres(fraccio) es crida durant l'anàlisi (per mostrar una barra)."""
        self.fitxer = fitxer
        cache = fitxer + ".veu.npz"
        clau = self._clau_fitxer(fitxer)
        if os.path.exists(cache):
            try:
                d = np.load(cache)
                if str(d["clau"]) == clau:
                    self._carrega(d)
                    return
            except Exception:
                pass
        self.db = self._energia(fitxer, progres)
        self._decideix()
        np.savez_compressed(cache, clau=clau, db=self.db, llindar=self.llindar,
                            veu=self.veu, nivell=self.nivell)

    # --- dades ---------------------------------------------------------------
    def _clau_fitxer(self, fitxer):
        st = os.stat(fitxer)
        txt = f"{st.st_size}-{int(st.st_mtime)}-{Parametres.clau()}"
        return hashlib.md5(txt.encode()).hexdigest()

    def _carrega(self, d):
        self.db, self.llindar = d["db"], d["llindar"]
        self.veu, self.nivell = d["veu"], d["nivell"]
        self.durada_ms = len(self.veu) * self.PAS_MS

    # --- 1) energia a la banda de veu, cada 10 ms ----------------------------
    def _energia(self, fitxer, progres):
        freq, durada, blocs = llegeix_wav_per_blocs(fitxer)
        pas = int(freq * self.PAS_MS / 1000)
        N = 2 * pas                                         # finestra de 20 ms
        finestra = np.hanning(N).astype(np.float32)
        f = np.fft.rfftfreq(N, 1 / freq)
        banda = (f >= Parametres.BANDA_HZ[0]) & (f <= Parametres.BANDA_HZ[1])

        resultat, resta, llegit = [], np.zeros(0, np.float32), 0
        total = durada * freq
        for bloc in blocs:
            x = np.concatenate([resta, bloc])
            n = (len(x) - N) // pas + 1
            if n > 0:
                idx = np.arange(N)[None, :] + pas * np.arange(n)[:, None]
                espectre = np.abs(np.fft.rfft(x[idx] * finestra, axis=1)) ** 2
                e = espectre[:, banda].sum(axis=1) / N
                resultat.append(10 * np.log10(e + 1e-3))
                resta = x[n * pas:]
            else:
                resta = x
            llegit += len(bloc)
            if progres:
                progres(min(1.0, llegit / total))
        return np.concatenate(resultat).astype(np.float32)

    # --- 2) llindar adaptatiu + histèresi + neteja ----------------------------
    def _decideix(self):
        P = Parametres
        db = np.convolve(self.db, np.ones(3) / 3, mode="same")
        n = len(db)
        valid = db > (db.max() - 110)                        # fora silenci digital (zeros)
        if valid.sum() < 100:
            valid[:] = True
        g_fons, g_fort = np.percentile(db[valid], [15, 97])

        # soroll de fons i veu forta locals, calculats cada segon amb una finestra al voltant
        per_seg = 1000 // self.PAS_MS
        meitat = P.FINESTRA_S * per_seg // 2
        centres = np.arange(0, n, per_seg)
        fons_l, fort_l = [], []
        for c in centres:
            a, b = max(0, c - meitat), min(n, c + meitat)
            v = db[a:b][valid[a:b]]
            if len(v) < per_seg:                             # quasi tot silenci digital
                fons_l.append(g_fons); fort_l.append(g_fort)
                continue
            fo, fa = np.percentile(v, [15, 97])
            fons_l.append(min(fo, g_fons + 12))              # si tot és veu, no pugem massa
            fort_l.append(fa)
        fons = np.interp(np.arange(n), centres, fons_l)
        fort = np.maximum(np.interp(np.arange(n), centres, fort_l), fons + P.RANG_MIN_DB)

        obre = fons + P.LLINDAR * (fort - fons)
        tanca = obre - P.HISTERESI_DB

        veu = np.zeros(n, dtype=bool)
        actiu = False
        for i in range(n):
            actiu = db[i] > (tanca[i] if actiu else obre[i])
            veu[i] = actiu
        veu[~valid] = False

        veu = self._neteja(veu, False, P.SILENCI_MIN_MS // self.PAS_MS)
        veu = self._neteja(veu, True, P.VEU_MIN_MS // self.PAS_MS)

        self.llindar = obre.astype(np.float32)
        self.veu = veu
        self.nivell = np.clip((db - tanca) / np.maximum(fort - tanca, 1e-6), 0, 1).astype(np.float32)
        self.durada_ms = n * self.PAS_MS

    @staticmethod
    def _neteja(v, valor, minim):
        """Converteix trams de 'valor' més curts que 'minim' al valor contrari."""
        d = np.diff(np.r_[0, (v == valor).astype(np.int8), 0])
        inicis, finals = np.where(d == 1)[0], np.where(d == -1)[0]
        v = v.copy()
        for a, b in zip(inicis, finals):
            if b - a < minim and a > 0 and b < len(v):
                v[a:b] = not valor
        return v

    # --- consulta -------------------------------------------------------------
    def a(self, ms):
        i = int(ms // self.PAS_MS)
        if 0 <= i < len(self.veu):
            return bool(self.veu[i]), float(self.nivell[i])
        return False, 0.0


# ---------------------------------------------------------------------------
# Reproductor
# ---------------------------------------------------------------------------
class Reproductor:
    """Play / pausa / stop / saltar, amb la posició presa del rellotge de l'àudio."""

    def __init__(self, fitxer):
        with wave.open(fitxer, "rb") as w:
            self.durada_ms = w.getnframes() * 1000 / w.getframerate()
        pygame.mixer.music.load(fitxer)
        self.estat = "stop"          # "play" | "pausa" | "stop"
        self.inici_ms = 0.0          # des d'on hem començat a sonar
        self._pos_aturada = 0.0      # posició quan no sona

    @property
    def pos_ms(self):
        if self.estat == "play":
            p = pygame.mixer.music.get_pos()             # ms reals d'àudio sonat des del play
            return min(self.inici_ms + max(p, 0), self.durada_ms)
        return self._pos_aturada

    def _sona_des_de(self, ms):
        self.inici_ms = ms
        pygame.mixer.music.play(start=ms / 1000)

    def play(self):
        if self.estat == "play":
            return
        if self.estat == "pausa":
            pygame.mixer.music.unpause()
        else:
            if self._pos_aturada >= self.durada_ms - 50:
                self._pos_aturada = 0
            self._sona_des_de(self._pos_aturada)
        self.estat = "play"

    def pausa(self):
        if self.estat == "play":
            self._pos_aturada = self.pos_ms
            pygame.mixer.music.pause()
            self.estat = "pausa"

    def play_pausa(self):
        self.pausa() if self.estat == "play" else self.play()

    def stop(self):
        pygame.mixer.music.stop()
        self.estat = "stop"
        self._pos_aturada = 0.0

    def salta(self, ms):
        ms = max(0.0, min(ms, self.durada_ms - 100))
        if self.estat == "play":
            self._sona_des_de(ms)
        else:
            # en pausa o stop: quedem aturats a la nova posició
            pygame.mixer.music.stop()
            self._pos_aturada = ms
            self.estat = "stop" if ms == 0 else "pausa_sense_so"

    def update(self):
        if self.estat == "play" and not pygame.mixer.music.get_busy():
            self.stop()                                   # ha arribat al final
