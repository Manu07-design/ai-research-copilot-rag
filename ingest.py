import os
import numpy as np
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------
# 1. LOAD DOCUMENTS (TXT + PDF)
# -----------------------------
def load_docs(folder="data"):
    docs = []

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        # TXT files
        if file.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

            docs.append({
                "text": text,
                "source": file
            })

        # PDF files
        elif file.endswith(".pdf"):
            reader = PdfReader(path)

            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"

            docs.append({
                "text": text,
                "source": file
            })

    return docs


# -----------------------------
# 2. CHUNKING (WITH OVERLAP)
# -----------------------------
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []

    step = chunk_size - overlap

    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]

        # Skip empty / tiny chunks
        if len(chunk.strip()) > 50:
            chunks.append(chunk)

    return chunks


# -----------------------------
# 3. BUILD KNOWLEDGE BASE
# -----------------------------
def build_index(folder="data"):

    print("Loading documents...")
    docs = load_docs(folder)

    all_chunks = []
    metadata = []

    print(" Chunking documents...")
    for doc in docs:
        chunks = chunk_text(doc["text"])

        for chunk in chunks:
            all_chunks.append(chunk)
            metadata.append(doc["source"])

    print(f"Total chunks created: {len(all_chunks)}")

    print("Generating embeddings...")
    embeddings = model.encode(all_chunks, show_progress_bar=True)

    embeddings = np.array(embeddings).astype("float32")

    print("Building FAISS index...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    print("Saving files...")

    np.save("texts.npy", np.array(all_chunks, dtype=object))
    np.save("meta.npy", np.array(metadata, dtype=object))
    faiss.write_index(index, "vector.index")

    print("\n Ingestion complete!")
    print(f"Saved: {len(all_chunks)} chunks")


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    build_index()