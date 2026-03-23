import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

texts = np.load("texts.npy", allow_pickle=True)
meta = np.load("meta.npy", allow_pickle=True)
index = faiss.read_index("vector.index")


def retrieve(query, k=8):
    q_emb = embed_model.encode(query)
    D, I = index.search(np.array([q_emb]), k)

    results = []
    for i in I[0]:
        results.append({
            "text": texts[i],
            "source": meta[i]
        })

    return results


def rerank(query, docs):
    pairs = [[query, d["text"]] for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for s, d in ranked]