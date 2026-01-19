import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMB_PATH = "embeddings"

class Retriever:
    def __init__(self, top_k=2):
        self.top_k = top_k
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.index = faiss.read_index(f"{EMB_PATH}/docs.index")
        self.embeddings = np.load(f"{EMB_PATH}/docs.npy")

    def retrieve(self, query):
        query_emb = self.model.encode([query]).astype("float32")
        distances, indices = self.index.search(query_emb, self.top_k)
        return indices[0], distances[0]
