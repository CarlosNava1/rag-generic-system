from rag.retriever import Retriever
from rag.document_store import load_documents
from rag.generator import Generator

def main():
    docs = load_documents()
    retriever = Retriever(top_k=2)
    generator = Generator()

    question = "What is retrieval augmented generation?"

    indices, _ = retriever.retrieve(question)
    context = "\n".join([docs[i] for i in indices])

    answer = generator.generate(question, context)

    print("Question:")
    print(question)
    print("\nAnswer:")
    print(answer)

if __name__ == "__main__":
    main()
