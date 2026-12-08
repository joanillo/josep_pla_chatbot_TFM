# Conversant amb Josep Pla

### Chatbot conversacional sobre l’obra de Josep Pla. TFM de Joan Quintana. Curs 2026-2027.
### Un assistent conversacional sobre la vida i l'obra de l'escriptor de Palafrugell

<p align="center">
  <img src="imatges_josep_pla/josep_pla_1.jpg" alt="Josep Pla, amb boina, aixecant la mà davant d'un paisatge" width="380">
</p>

> *«Contra la literatura d'imaginació, jo he fet sempre la literatura d'observació.»*
> — Josep Pla, entrevista a *A fondo* (1976)

---

## Què és aquest projecte?

Aquest repositori recull el **Treball Final de Màster (TFM)** del *Màster en Tecnologies del Llenguatge* de la UNED. L'objectiu és fer possible una cosa senzilla de dir i força complicada de fer: **conversar amb l'obra de Josep Pla**.

El resultat és un assistent al qual es poden fer preguntes en català, escrites o en veu alta, com ara:

- *Com descriu Pla Palafrugell?*
- *De què parla El carrer Estret?*
- *Com s'han de cuinar les faves, segons Pla?*
- *Què en penseu vós, de Tarradellas?*

És un sistema RAG (*Retrieval-Augmented Generation*). Primer es busca en una biblioteca de textos sobre Pla (base de dades semàntica) els fragments que tenen relació amb la pregunta. Després, amb l'ajuda d'un LLM local, es redacta una resposta basada en aquests fragments, indicant d'on ha tret cada informació.

## Per què Josep Pla?

Josep Pla (Palafrugell, 1897 – Llofriu, 1981) és una de les veus més importants de la literatura i del periodisme catalans del segle XX. La seva obra completa és immensa: dietaris, cròniques, retrats, llibres de viatges i de cuina, novel·les... Nosaltres ens centrem en l'obra més costumista, antropològica, paisatgística i gastronòmica.

Pla és un bon candidat per a aquest experiment. És un autor molt llegit i estimat, amb molt material escrit sobre ell, amb una veu molt personal i amb un vocabulari ple de noms propis, topònims i paraules de l'Empordà. És un repte interessant per a la tecnologia del llenguatge en català.

## Com funciona un RAG (sense tecnicismes)

Imagineu-vos un **bibliotecari** i un **escriptor** que treballen junts.

1. **La biblioteca.** Primer s'ha reunit una col·lecció de textos sobre Pla i de Pla mateix. S'ha tallat en fragments petits, com si fossin fitxes, i s'ha endreçat de manera que es pugui buscar *pel significat* i no només per les paraules exactes. Si es pregunta per «conreus de raïm», el sistema troba un text que parla de «vinyes».

2. **El bibliotecari.** Quan arriba una pregunta, el bibliotecari busca les fitxes que hi tenen més relació i les posa damunt la taula.

3. **L'escriptor.** Un model de llenguatge llegeix la pregunta i les fitxes, i redacta una resposta clara. Cita les fitxes que ha fet servir, perquè es pugui comprovar d'on surt cada afirmació.

Aquesta tècnica es coneix com a **RAG** (*Retrieval-Augmented Generation*, generació augmentada amb recuperació). El seu gran avantatge és que l'assistent **es recolza en documents reals** en lloc de dependre només del que el model recorda o coneix (la informació amb la que es va entrenar el model, el seu coneixement del *món*).

## Què hi ha a la biblioteca?

La col·lecció de documents ha anat creixent al llarg del projecte. Ara mateix inclou:

- **Entrevistes i documentals** sobre Pla (TV3, RTVE, *A fondo*, *Miramar*, pòdcasts, conferències...). S'han transcrit a partir de l'àudio i, quan eren en castellà, s'han traduït al català amb models automàtics de traducció.
- **Articles i entrevistes escrites**, com la de Montserrat Roig a *Destino* (1972) o la de Mary Mérida a *ABC* (1975).
- **Assaigs i estudis acadèmics** sobre la seva obra, el seu periodisme, el paisatge, Cadaqués, la seva biografia...
- **Resums i comentaris de text** d'una vintena d'obres, com *El quadern gris*, *El carrer Estret*, *Les hores*, *Cadaqués*, *Homenots*, *Coses vistes*...
- **Obres digitalitzades a partir de l'escaneig i procés OCR**, com *El pagès i el seu món* i *El que hem menjat*. Això permet fer preguntes molt concretes i trobar frases exactes de Pla.

## Com s'hi pot parlar?

- **Des de l'ordinador**, amb la interfície text (*input*)-text (*output*), text-veu, veu-text i veu-veu.
- **Per Telegram.** El bot [@josep_pla_bot](https://t.me/josep_pla_bot) permet fer preguntes des del mòbil, escrites o amb una **nota de veu**.

## Tres maneres de respondre

L'assistent té tres «personalitats», que es poden triar en cada moment:

| Mode | Com respon |
|---|---|
| **Estricte** | Només diu el que apareix als textos. Si no hi troba la resposta, ho reconeix. |
| **Mixt** | Es basa en els textos, però hi pot afegir coneixement general que coneix el LLM. |
| **Primera persona** | Respon **com si fos el mateix Josep Pla**, tractant l'usuari de vostè. És el mode més divertit per conversar. |

Un exemple del mode en primera persona:

> **Pregunta:** Vostè fuma?
>
> **Resposta:** *Penso que sí, fumo. I encara que se m'apagui moltes vegades la cigarreta, crec que això fa part del ritu. M'agrada fumar mentre escric, perquè mentre les lio, em van venint les coses al cap...*

## Un projecte local i en català

Tot el sistema funciona amb una màquina local (NVidia RTX5060 Ti 16GB), sense dependre de serveis al núvol. Les preguntes no surten del sistema, i el projecte demostra que avui és possible construir eines de llenguatge de qualitat en català i amb mitjans modestos.

## Estat del projecte

El sistema ja funciona de punta a punta: recull de documents, cerca, generació de respostes, bot de Telegram i conversa per veu. La continuació de la feina s'ha de centrar a:

- ampliar la biblioteca amb més obres digitalitzades;
- avaluar la qualitat de les respostes i comparar diferents models;
- fer la conversa més fluida disminuint la latència.

El procés de construcció està documentat pas a pas a la [wiki del projecte](https://vps-9108d4b0.vps.ovh.net/wiki).

## Autor

**Joan Quintana Compte**
Treball Final de Màster · Màster en Tecnologies del Llenguatge (UNED) · 2026-2027

---

*Els textos de Josep Pla i dels altres autors citats pertanyen als seus titulars de drets i s'utilitzen exclusivament amb finalitats de recerca acadèmica.*
