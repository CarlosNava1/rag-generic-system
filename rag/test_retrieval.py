from rag.retriever import Retriever
from rag.document_store import load_documents

def main():
    docs = load_documents()
    retriever = Retriever(top_k=2)

    query = "What is retrieval augmented generation?"
    indices, distances = retriever.retrieve(query)

    print("Query:", query)
    print("\nRetrieved documents:\n")

    for idx, dist in zip(indices, distances):
        print(f"Score: {dist:.4f}")
        print(docs[idx])
        print("-" * 40)

if __name__ == "__main__":
    main()
