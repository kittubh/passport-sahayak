from pathlib import Path
import faiss
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

URLS = {
    "documents": "https://nepalpassport.gov.np/en/process/process-23",
    "fees": "https://nepalpassport.gov.np/en/process/process-25",
    "service_types": "https://nepalpassport.gov.np/en/process/process-20",
}

RULES = (
    "Answer only from the sources, in the user's language, and give the source URL. "
    "For total fee amounts, use only the fees table, which is for urgent service at the Department of Passports. "
    "The amounts in the service types page are additional charges, not totals. "
    "Match age, page count and passport type exactly. "
    "If the answer is not in the sources, say you do not have that information. "
    "Users may write Romanized Nepali: 'muni' means under or below, 'bachha' means child, 'barsa' means years. "
    "So '10 barsa muni' means under 10 years: use the minors under 10 rows."
)


docs = []
for p in Path("data/clean").glob("*.txt"):
    text = p.read_text(encoding="utf-8")
    if p.stem == "service_types":
        text = text.split("For urgent service additional fees")[0]
    if p.stem == "fees":
        text = ("Every amount below is the FINAL TOTAL fee for urgent service. "
                "Never add anything to it. For children under 10, use only the rows for minors.\n" + text)
    docs.append((p.stem, text))

model = SentenceTransformer("intfloat/multilingual-e5-small")
vectors = model.encode(["passage: " + t for _, t in docs], normalize_embeddings=True)
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)

client = Groq()

while True:
    question = input("\nPrashna (banda garna q): ")
    if question == "q":
        break
    query = model.encode(["query: " + question], normalize_embeddings=True)
    _, ids = index.search(query, len(docs))
    print("Bhetiyeko:", [docs[i][0] for i in ids[0]])
    context = "\n\n".join(f"Source: {URLS.get(docs[i][0])}\n{docs[i][1][:5000]}" for i in ids[0])
    reply = client.chat.completions.create(
                model="openai/gpt-oss-120b", temperature=0,
        messages=[
            {"role": "system", "content": RULES},
            {"role": "user", "content": context + "\n\nQuestion: " + question},
        ],
    )
    print(reply.choices[0].message.content)