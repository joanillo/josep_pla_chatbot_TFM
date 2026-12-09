# STT_input-RAGLLM-TTS_output

Conversa amb el RAG de Josep Pla, amb entrada i sortida a triar:

    entrada (text o veu) → RAG + LLM (Qdrant + Ollama) → sortida (text, veu o totes dues)

## Fitxers

| Fitxer | Corre amb | Què fa |
|---|---|---|
| `conversa_v3.py` | `venv` d'aquest projecte | Entrada (micròfon + Whisper, o teclat), RAG, sortida per pantalla i/o veu |
| `rag_josep_pla.py` (v6) | `venv` d'aquest projecte | El RAG; classe `PlaRag` |
| `tts_worker.py` | `~/veu-catala/venv-matxa-v2` | Servei de síntesi: carrega Matxa un cop i va dient les frases que rep |

Els dos processos es comuniquen per una pipe (JSON per línies). `tts_worker.py`
importa la classe `Sintetitzador` de `~/veu-catala/Matcha-TTS/sintesi_catala.py`.

## Instal·lació

```bash
mkdir -p ~/STT_input-RAGLLM-TTS_output
cd ~/STT_input-RAGLLM-TTS_output
# copia-hi conversa_v3.py, rag_josep_pla.py, tts_worker.py i requirements.txt

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Biblioteques CUDA per a faster-whisper, cada cop que s'activa el venv
cat >> venv/bin/activate <<'EOF'

# --- cuBLAS i cuDNN 9 per a faster-whisper ---
_NV=$(python -c 'import nvidia.cublas.lib as a, nvidia.cudnn.lib as b; print(a.__path__[0] + ":" + b.__path__[0])' 2>/dev/null)
[ -n "$_NV" ] && export LD_LIBRARY_PATH="$_NV${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset _NV
EOF
deactivate && source venv/bin/activate
```

## Proves per parts

```bash
# 1. La veu sola (amb el Python de Matxa)
echo "Bon dia, sóc en Josep Pla." | ~/veu-catala/venv-matxa-v2/bin/python tts_worker.py --speaker 2

# 2. El RAG sol (text)
python rag_josep_pla.py "Què pensava de Palafrugell?" --model qwen3:8b --mode first_person
```

## Execució

```bash
cd ~/STT_input-RAGLLM-TTS_output
source venv/bin/activate

python conversa_v3.py --mic 6                          # veu  -> text + veu
python conversa_v3.py --mic 6 --output voice           # veu  -> veu
python conversa_v3.py --mic 6 --output text            # veu  -> text
python conversa_v3.py --input text                     # text -> text + veu
python conversa_v3.py --input text --output voice      # text -> veu
python conversa_v3.py --input text --output text       # text -> text

python conversa_v3.py --mic 6 --rag-model gemma3:12b --rag-mode mixed
python conversa_v3.py --mic 6 --speaker 3 --speed 1.0 --alsa-device plughw:1,0
python conversa_v3.py --mic 6 --verbose --log conversa.txt
python conversa_v3.py --input text --sources 1         # referències [n] i títols de les fonts
python conversa_v3.py --input text --sources 2         # referències [n] i fonts amb detall
```

Mentre respon: **Enter**, **Esc** o **espai** (o Ctrl+C) tallen la resposta i torna
a esperar una pregunta. Ctrl+C mentre espera la pregunta surt del programa.
Amb `--input text`, `/quit` o Ctrl+D surten.

Opcions principals:

| Opció | Valors | Per defecte |
|---|---|---|
| `--input` | `voice`, `text` | `voice` |
| `--output` | `text`, `voice`, `both` | `both` |
| `--rag-model` | qualsevol model d'Ollama (`ollama list`) | `qwen3:8b` |
| `--rag-mode` | `strict`, `mixed`, `first_person` | `first_person` |
| `--rag-top` | nombre de chunks | 8 |
| `--think` | raonament de Qwen3 | no |
| `--sources` | `0`, `1`, `2` (vegeu més avall) | `0` |
| `--speaker` | 0–15 (vegeu `--list-speakers`) | 2 (Grau, central) |
| `--list-speakers` | mostra les veus de Matxa v2 i surt | — |
| `--speed` | length_scale (més gran = més lent) | 0.9 |
| `--silence` / `--turn` | segons de silenci: fi de frase / fi de pregunta | 0.7 / 1.5 |
| `--echo` | segons descartats després de parlar | 0.4 |
| `--log` | fitxer on desar la conversa | — |
| `--no-color`, `-v` | sense colors, mode detallat | — |

Colors: resposta del LLM en groc, sistema en cian, pregunta en verd, errors en
vermell, fonts en blau (amb `-v`, també chunks i temps en blau).

### Veus de Matxa v2 (`--speaker`, `--list-speakers`)

`python conversa_v3.py --list-speakers` mostra les 16 veus i surt, sense carregar cap model.
Correspondència comprovada escoltant el model `BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes`
(la fitxa de Hugging Face té intercanviades les parelles 0/1, 2/3, 4/5, 6/7 i 14/15).
Els noms no són els dels locutors reals.

| Dialecte | Veus | Corpus |
|---|---|---|
| balear | 0 Quim, 1 Olga · 10 BM | LaFresCat · EnVeuAlta |
| central | 2 Grau, 3 Elia · 11 CF, 12 CM | LaFresCat · EnVeuAlta |
| nord-occidental | 4 Pere, 5 Emma · 13 Estel | LaFresCat · ReFresCat |
| valencià | 6 Lluc, 7 Gina · 8 Arnau, 9 Berta | LaFresCat · ReFresCat |
| septentrional | 14 Jordi, 15 Laura | ReFresCat |

### Fonts documentals (`--sources`)

| Valor | Al text de la resposta | Al final de la resposta |
|---|---|---|
| `0` | sense referències | res |
| `1` | referències `[n]` | el títol de cada obra citada; si se'n citen diversos fragments, s'agrupen: `[1][3] El quadern gris` |
| `2` | referències `[n]` | cada fragment citat: títol, secció, URL (si n'hi ha) i un tros del fragment (300 caràcters) |

Exemple amb `--sources 2`:

```
Vaig néixer a Palafrugell [1]. Fumo molt [2][3].

Fonts:
  [1] El quadern gris — 1918
      https://...
      «Palafrugell és un poble de l'Empordà on vaig néixer, i cada vegada que hi
       torno trobo la mateixa llum, el …»
  [2] Coses vistes
      «El tabac és una companyia.»
```

- Només es llisten les fonts que la resposta cita, no tots els chunks recuperats
  (per veure'ls tots, amb la puntuació, fes servir `--verbose`).
- La veu **mai** llegeix les referències `[n]`.
- Amb `--output voice` no s'escriu la resposta, però la llista de fonts sí que surt
  en pantalla si s'ha demanat `--sources 1` o `2`.
- El nombre de cada font és el del fragment al prompt; depèn del LLM que les citi
  bé (els prompts li demanen que ho faci).
- `rag_josep_pla.py` sol també accepta `--sources`.

## Com funciona

- **Streaming**: el LLM escriu la resposta a trossos; quan una frase és completa,
  s'envia a la veu. Pla comença a parlar abans que el LLM acabi, i mentre diu una
  frase ja se sintetitza la següent.
- **Text per a la veu**: es treuen les referències [n], el markdown, les cometes i
  l'avís "(coneixement general, no verificat als textos)". Les xifres passen a
  lletres amb `num2words`.
- **Eco**: amb entrada per veu, el que capta el micròfon mentre la màquina parla es
  descarta.
- **CUDA**: el procés de veu treu de `LD_LIBRARY_PATH` les biblioteques NVIDIA d'altres
  venvs, perquè el torch de Matxa faci servir les seves.
