import os

DOC_PATH = "data/documents"

def load_documents():
    docs = []
    filenames = sorted(os.listdir(DOC_PATH))
    for fname in filenames:
        with open(os.path.join(DOC_PATH, fname), "r", encoding="utf-8") as f:
            docs.append(f.read())
    return docs
