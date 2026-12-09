import torch
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from sentence_transformers import SentenceTransformer

COLLECTION = "josep_pla"

# Model a la GPU en fp16
model = SentenceTransformer(
    "BAAI/bge-m3",
    device="cuda",
    model_kwargs={"torch_dtype": torch.float16},
)
dim = model.get_sentence_embedding_dimension()

client = QdrantClient("localhost", port=6333)

if not client.collection_exists(COLLECTION):
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

# Substitueix-ho pels teus chunks reals
chunks = [
    {"text": "Palafrugell és un poble de la costa empordanesa...", "obra": "El quadern gris"},
    {"text": "El vent de tramuntana bufa amb força tot l'hivern...", "obra": "Les hores"},
]

vectors = model.encode(
    [c["text"] for c in chunks],
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True,
)

client.upsert(
    collection_name=COLLECTION,
    points=[
        PointStruct(id=i, vector=v.tolist(), payload=c)
        for i, (v, c) in enumerate(zip(vectors, chunks))
    ],
)

print()

# Consulta de prova
pregunta = "Què diu Pla de Palafrugell?"
q = model.encode(pregunta, normalize_embeddings=True)
hits = client.query_points(COLLECTION, query=q.tolist(), limit=5).points

for h in hits:
    print(f"{h.score:.3f}  [{h.payload['obra']}]  {h.payload['text'][:80]}")
