import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DOC_PATH = "data/documents"
EMB_PATH = "embeddings"

def load_documents():
    docs = []
    for fname in os.listdir(DOC_PATH):
        with open(os.path.join(DOC_PATH, fname), "r", encoding="utf-8") as f:
            docs.append(f.read())
    return docs

def main():
    os.makedirs(EMB_PATH, exist_ok=True)

    docs = load_documents()
    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(docs, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, os.path.join(EMB_PATH, "docs.index"))
    np.save(os.path.join(EMB_PATH, "docs.npy"), embeddings)

    print(f"Indexed {len(docs)} documents.")

if __name__ == "__main__":
    main()
