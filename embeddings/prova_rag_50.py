"""
Prova de recuperació semàntica amb 50 fragments i 18 preguntes.

Els fragments són TEXTOS INVENTATS d'estil i temàtica planiana (no són de
Josep Pla). Així sabem amb certesa quin fragment respon cada pregunta i
podem mesurar si el sistema l'encerta.

Les preguntes estan redactades amb paraules DIFERENTS de les del fragment,
per demostrar que la cerca és per significat i no per coincidència de mots.
"""
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from sentence_transformers import SentenceTransformer

COLLECTION = "prova_pla_50"
TOP_K = 5

# --------------------------------------------------------------------------
# 1. Corpus: 50 fragments en 10 temes
# --------------------------------------------------------------------------
TEXTOS = {
    "paisatge": [
        "La tramuntana neteja el cel de l'Empordà i deixa les muntanyes retallades amb una nitidesa gairebé dolorosa.",
        "A l'hivern, quan bufa el vent del nord durant dies seguits, la gent de la plana es torna irritable i dorm malament.",
        "La plana empordanesa és un mosaic de camps de blat, rengles de xiprers i masos escampats entre turons suaus.",
        "Els aiguamolls prop de la desembocadura del Fluvià s'omplen d'ocells migratoris a la primavera.",
        "La llum de setembre té una qualitat daurada i serena que fa semblar els pobles més antics del que són.",
    ],
    "palafrugell": [
        "Al poble, el mercat del diumenge era el centre de la vida social: s'hi venia de tot i s'hi comentaven totes les notícies.",
        "Les fàbriques de suro donaven feina a gran part de la població i l'olor de l'escorça bullida impregnava els carrers.",
        "A Calella, les barques es varaven a la sorra i els pescadors reparaven les xarxes asseguts a l'ombra de les voltes.",
        "Les havaneres es cantaven a la taverna del port amb rom cremat, recordant els viatges a Cuba.",
        "El casino del poble era el lloc on els senyors jugaven a cartes i discutien de política fins a la matinada.",
    ],
    "cuina": [
        "La cuina empordanesa combina el mar i la muntanya: el pollastre amb llagosta n'és l'exemple més conegut.",
        "Un bon suquet de peix necessita peix de roca fresc, patates tallades a rodanxes i una picada d'all i ametlla.",
        "L'arròs a la cassola s'ha de fer amb paciència i sense remenar-lo massa perquè el gra quedi solt.",
        "Les anxoves de l'Escala, salades a casa i conservades en oli, són un menjar humil i extraordinari.",
        "A la tardor, els bolets omplen les cuines: rovellons a la brasa amb all i julivert.",
    ],
    "mar": [
        "Els pescadors coneixen el temps que farà mirant el color del mar i la forma dels núvols a l'horitzó.",
        "La pesca de l'encesa es feia de nit amb llums que atreien les sardines cap a les xarxes.",
        "Quan entrava un temporal de llevant, les barques no sortien i el port quedava en silenci durant dies.",
        "Navegar a vela al llarg de la costa permet descobrir cales amagades que no es veuen des de terra.",
        "Els contrabandistes aprofitaven les nits sense lluna per desembarcar tabac a les cales més solitàries.",
    ],
    "periodisme": [
        "Com a corresponsal a l'estranger, enviava cròniques sobre la política europea dels anys vint.",
        "A París, passava les tardes als cafès observant la gent i prenent notes en una llibreta.",
        "Els viatges en vaixell de càrrega eren lents però permetien conèixer ports llunyans i mariners de tot el món.",
        "Un periodista ha d'escriure amb claredat, perquè el lector del diari no té temps per a frases enrevessades.",
        "A Rússia li va sorprendre la immensitat del paisatge i la pobresa dels pobles que travessava el tren.",
    ],
    "barcelona": [
        "A Barcelona, la biblioteca de l'Ateneu era un refugi silenciós per llegir i escriure lluny del soroll.",
        "Les tertúlies literàries a la ciutat reunien escriptors, pintors i polítics al voltant d'una taula de cafè.",
        "Els estudis de dret a la universitat li van semblar avorrits i va preferir la lectura i el periodisme.",
        "La Rambla era un espectacle permanent de venedors, flors, ocells engabiats i passejants de tota mena.",
        "Les pensions barates del barri antic acollien estudiants vinguts de comarques amb poca cosa a la butxaca.",
    ],
    "pagesia": [
        "El pagès empordanès és desconfiat, estalviador i molt arrelat a la terra que ha heretat dels avis.",
        "Les feines del camp segueixen el ritme de les estacions: sembrar a la tardor, segar a l'estiu.",
        "El mas era una unitat autosuficient amb horta, bestiar, celler i forn de pa.",
        "Les fires de bestiar eren ocasions per tancar tractes amb una encaixada de mans, sense papers.",
        "La sequera d'aquell estiu va arruïnar la collita i molts joves van marxar a treballar a la ciutat.",
    ],
    "escriptura": [
        "Escriure és difícil perquè cal trobar l'adjectiu exacte, aquell que defineix una cosa sense que en sobri cap.",
        "Portar un dietari permet fixar les impressions del dia abans que la memòria les deformi.",
        "L'estil ha de ser senzill i precís; la retòrica i els adorns només amaguen la manca d'idees.",
        "Rellegir els propis textos al cap dels anys és una experiència humiliant però molt instructiva.",
        "Els escriptors que més admirava eren els que descrivien la realitat a partir de l'observació directa.",
    ],
    "cadaques": [
        "Cadaqués, aïllat per les muntanyes, va viure durant segles mirant més el mar que la terra.",
        "Les roques del Cap de Creus, modelades pel vent, prenen formes que semblen animals i figures fantàstiques.",
        "Les vinyes en terrasses dels vessants de la costa van quedar abandonades després de la fil·loxera.",
        "El far del cap guia els vaixells en una de les costes més perilloses de la Mediterrània.",
        "Pintors de tot arreu arribaven al poble atrets per la llum i el blanc de les cases.",
    ],
    "vida_quotidiana": [
        "Fumar una cigarreta després de dinar, mirant el mar, era un dels petits plaers de la jornada.",
        "La conversa a la sobretaula podia allargar-se hores sense que ningú tingués pressa per marxar.",
        "Al cafè del poble, els vells jugaven a la botifarra i comentaven el temps i les collites.",
        "Les festes majors d'estiu omplien les places de sardanes, envelats i balls fins a la matinada.",
        "La vellesa porta una certa serenitat i fa veure les ambicions de joventut amb ironia.",
    ],
}

chunks = []
for tema, textos in TEXTOS.items():
    for t in textos:
        chunks.append({"id": len(chunks), "tema": tema, "text": t})

# --------------------------------------------------------------------------
# 2. Preguntes amb el fragment (o fragments) correctes
# --------------------------------------------------------------------------
PREGUNTES = [
    ("Quin efecte té el vent del nord sobre l'estat d'ànim de la gent?", [1]),
    ("Quina indústria donava treball a Palafrugell?", [6]),
    ("Quin plat barreja carn i marisc?", [10]),
    ("Com es pescaven les sardines de nit?", [16]),
    ("Què feia quan era a la capital francesa?", [21]),
    ("On anava a llegir tranquil·lament a Barcelona?", [25]),
    ("Com es tancaven els negocis a les fires de pagès?", [33]),
    ("Quina és la principal dificultat de l'ofici d'escriure?", [35]),
    ("Per què és útil escriure un diari personal?", [36]),
    ("Què va passar amb els conreus de raïm a la costa?", [42]),
    ("Per què venien artistes a Cadaqués?", [44]),
    ("Quines cançons se sentien a la taverna dels mariners?", [8]),
    ("Com endevinen els pescadors si farà mal temps?", [15]),
    ("Què en pensava, de la carrera universitària?", [27]),
    ("Què hi havia a les places durant les festes d'estiu?", [48]),
    ("Qui entrava mercaderia d'amagat per les cales?", [19]),
    ("Per què els joves abandonaven el camp?", [34]),
    ("Com es miren els vells els somnis que tenien de joves?", [49]),
]

# --------------------------------------------------------------------------
# 3. Model i col·lecció
# --------------------------------------------------------------------------
model = SentenceTransformer(
    "BAAI/bge-m3",
    device="cuda",
    model_kwargs={"torch_dtype": torch.float16},
)
dim = model.get_sentence_embedding_dimension()

client = QdrantClient("localhost", port=6333)

# Recreem la col·lecció cada vegada perquè la prova sigui neta
if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)
client.create_collection(
    collection_name=COLLECTION,
    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
)

vectors = model.encode(
    [c["text"] for c in chunks],
    batch_size=64,
    normalize_embeddings=True,
)
client.upsert(
    collection_name=COLLECTION,
    points=[
        PointStruct(id=c["id"], vector=v.tolist(), payload=c)
        for c, v in zip(chunks, vectors)
    ],
)
print(f"Indexats {len(chunks)} fragments a '{COLLECTION}'.\n")

# --------------------------------------------------------------------------
# 4. Consultes i avaluació
# --------------------------------------------------------------------------
q_vectors = model.encode([p for p, _ in PREGUNTES], normalize_embeddings=True)

encerts_top1 = 0
encerts_top3 = 0
suma_rr = 0.0

for (pregunta, correctes), qv in zip(PREGUNTES, q_vectors):
    hits = client.query_points(COLLECTION, query=qv.tolist(), limit=TOP_K).points
    ids = [h.id for h in hits]

    # Posició (1-based) del primer fragment correcte dins el top-K
    rang = next((i + 1 for i, pid in enumerate(ids) if pid in correctes), None)

    if rang == 1:
        encerts_top1 += 1
    if rang is not None and rang <= 3:
        encerts_top3 += 1
    suma_rr += 1 / rang if rang else 0

    estat = "✓" if rang == 1 else (f"~ (posició {rang})" if rang else "✗")
    print(f"{estat}  {pregunta}")
    for h in hits[:3]:
        marca = "→" if h.id in correctes else " "
        print(f"   {marca} {h.score:.3f}  [{h.payload['tema']}] {h.payload['text'][:85]}")
    print()

n = len(PREGUNTES)
print("=" * 60)
print(f"Preguntes:        {n}")
print(f"Encert al top-1:  {encerts_top1}/{n}  ({encerts_top1 / n:.0%})")
print(f"Recall@3:         {encerts_top3}/{n}  ({encerts_top3 / n:.0%})")
print(f"MRR@{TOP_K}:           {suma_rr / n:.3f}")