# Prova d'escolta per parells amb referència · Josep Pla

Aplicació Flask per avaluar models de clonació de veu amb una prova
**reference-based paired comparison** i una anàlisi de **Bradley-Terry amb empats**
(model de Davidson).

## Instal·lació

```bash
pip install -r requirements.txt
python app.py
```

- Prova per als oients: http://localhost:5000
- Resultats: http://localhost:5000/resultats?clau=pla (canvia la clau amb `ADMIN_KEY`)

## Estructura dels àudios

```
audio/
├── referencies/              ← fragments reals de Pla (qualsevol nom)
│   ├── pla_ref_01.wav
│   └── pla_ref_02.wav
└── sistemes/
    ├── rvc_ep200_idx075/     ← una carpeta per model (el nom surt als resultats)
    │   ├── frase01.wav
    │   └── frase02.wav
    ├── rvc_ep400_idx050/
    │   ├── frase01.wav       ← MATEIX nom = mateix text en tots els models
    │   └── frase02.wav
    └── _pla_real/            ← opcional: àncora (carpeta que comença per "_")
        └── pla_altre_fragment.wav
```

- **Mateix nom de fitxer = mateixa frase.** A i B sempre diuen el mateix text (la
  mateixa frase d'origen convertida amb cada model). Només s'usen les frases que
  tenen tots els models (no comptes les àncores).
- **Referències**: posa-hi diversos fragments; es van rotant. Que no siguin els
  mateixos fragments que l'àncora ni dades d'entrenament.
- **Àncores** (`_nom`): no cal que tinguin el mateix text. `_pla_real`, amb un
  fragment real diferent de la referència, et dona el sostre i serveix com a
  control d'atenció. També pots afegir una àncora baixa (una altra veu).
- Formats: wav, mp3, flac, ogg, m4a. Convé normalitzar el volum (loudness) de
  tots els fitxers perquè el volum no condicioni el vot.

## Configuració (variables d'entorn)

| Variable | Per defecte | Què fa |
|---|---|---|
| `ADMIN_KEY` | `pla` | Clau per veure `/resultats` |
| `PARELLS_PER_OIENT` | `30` | Parells per oient (`0` = tots); es trien els menys coberts fins al moment |
| `PREGUNTA` | «Quina de les dues mostres s'assembla més a la veu de la referència?» | Text de la pregunta |
| `AUDIO_DIR`, `DB_PATH`, `PORT` | `audio/`, `instance/vots.sqlite3`, `5000` | Rutes i port |

Exemple: `ADMIN_KEY=secret PARELLS_PER_OIENT=25 python app.py`

Per defecte cada oient fa 30 comparacions (uns 12 minuts).
Amb 10 models + 1 àncora hi ha 55 parells possibles: amb uns quants oients tots
queden coberts, perquè cada nou oient rep primer els parells menys votats.

## Com funciona la prova

- L'ordre dels parells, quin sistema va a A o a B, la frase i la referència es
  trien a l'atzar per a cada oient.
- Els àudios se serveixen amb URLs opaques (`/so/<id>/a`), de manera que l'oient
  no pot veure el nom del model.
- No es pot votar fins que s'han escoltat els tres àudios sencers. Es desa el
  temps de resposta.
- Cada oient té un codi de 8 caràcters per reprendre la prova en un altre dispositiu.

## Anàlisi

Model de Davidson (Bradley-Terry amb empats):

- P(i guanya) = e^θi / D,  P(empat) = ν·e^((θi+θj)/2) / D
- Sense empats, P(i guanya j) = sigmoid(θi − θj): és el Bradley-Terry clàssic.
- ν mesura la tendència a dir "iguals".

La pàgina de resultats mostra:

- Rànquing amb θ, interval de confiança del 95 % (bootstrap remostrejant oients) i
  P(millor), la proporció de rèpliques en què el sistema surt primer.
- Guanys · empats · pèrdues i una puntuació simple (G + 0,5·E) / N.
- Matriu de parells amb els recomptes i la probabilitat del model.
- Taula d'oients: % d'empats, temps mitjà i
  vegades que ha preferit un clon a la veu real. Es poden **excloure** oients
  poc fiables i recalcular.
- Descàrrega de tots els vots en CSV.

Des de la línia d'ordres:

```bash
python analisi.py instance/vots.sqlite3 --bootstrap 1000 --csv ranking.csv
python analisi.py instance/vots.sqlite3 --exclou a1b2c3d4,e5f6a7b8
```

## Fer-la accessible a oients remots

Executa l'app en un servidor, o exposa el teu ordinador temporalment amb un túnel
(p. ex. `cloudflared tunnel --url http://localhost:5000` o `ngrok http 5000`).
Per a més de 5–10 oients simultanis, fes servir un servidor WSGI:
`pip install waitress && waitress-serve --port 5000 app:app`.
