from pathlib import Path
import faiss
import streamlit as st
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
    "Answer only from the sources and give the source URL. "
    "Reply in the user's language; if they write Romanized Nepali, reply in Romanized Nepali. "
    "For total fee amounts, use only the fees table, which is for urgent service at the Department of Passports. "
    "Match age, page count and passport type exactly. "
    "If the answer is not in the sources, say you do not have that information. "
    "'muni' means under, 'bachha' means child, 'barsa' means years. "
    "So '10 barsa muni' means under 10 years: use the minors under 10 rows."
)


@st.cache_resource
def load_data():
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
    return docs, model, index


st.title("🛂 Passport Sahayak")
st.caption("Student project. Official sources are used, but please verify before applying.")

docs, model, index = load_data()
question = st.text_input("Passport ko prashna sodhnus (English / नेपाली / Romanized)")

if question:
    with st.spinner("Khojdai..."):
        query = model.encode(["query: " + question], normalize_embeddings=True)
        _, ids = index.search(query, len(docs))
        context = "\n\n".join(f"Source: {URLS.get(docs[i][0])}\n{docs[i][1][:5000]}" for i in ids[0])
        reply = Groq().chat.completions.create(
            model="openai/gpt-oss-120b",
            temperature=0,
            messages=[
                {"role": "system", "content": RULES},
                {"role": "user", "content": context + "\n\nQuestion: " + question},
            ],
        )
    st.write(reply.choices[0].message.content)