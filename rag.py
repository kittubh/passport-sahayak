from pathlib import Path
import csv
import faiss
from sentence_transformers import SentenceTransformer

TITLES = {
    "documents": "Passport required documents",
    "fees": "Urgent passport fees, Department of Passports",
    "service_types": "Regular and urgent passport service",
}

def make_chunks(text, size=600):
    chunks, current = [], ""
    for line in text.splitlines():
        if current and len(current) + len(line) > size:
            chunks.append(current)
            current = ""
        current += line + "\n"
    if current:
        chunks.append(current)
    return chunks

docs = []
for path in Path("data/clean").glob("*.txt"):
    for chunk in make_chunks(path.read_text(encoding="utf-8")):
        docs.append((path.name, TITLES.get(path.stem, path.stem) + "\n" + chunk))

model = SentenceTransformer("intfloat/multilingual-e5-small")
vectors = model.encode(["passage: " + text for _, text in docs], normalize_embeddings=True)
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)

with open("test_questions.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        query = model.encode(["query: " + row["question"]], normalize_embeddings=True)
        _, ids = index.search(query, 3)
        found = [docs[i][0] for i in ids[0] if i >= 0]
        print(row["id"], row["question"])
        print("   chahiyeko:", row["source_file"], "| bhetiyeko:", found)