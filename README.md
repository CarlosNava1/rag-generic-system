# Generic Retrieval-Augmented Generation (RAG) System

This project implements a complete **Retrieval-Augmented Generation (RAG)**
pipeline designed to generate grounded and factual answers based on external
documents. The system separates retrieval and generation stages to reduce
hallucinations and ensure that responses are strictly based on retrieved context.

The project is fully local, reproducible, and intended as a reference
implementation of a clean RAG architecture.

---

## Problem Description

Large Language Models (LLMs) are prone to hallucinations when answering questions
outside their training data or when precise factual grounding is required.
Retrieval-Augmented Generation (RAG) addresses this limitation by augmenting the
generation process with relevant external documents retrieved at query time.

This project demonstrates how to build a RAG system from scratch, without relying
on black-box abstractions, emphasizing transparency and modularity.

---

## System Architecture

The RAG pipeline follows a standard and interpretable architecture:

User Question
↓
Query Embedding
↓
Vector Database (FAISS)
↓
Top-k Relevant Documents
↓
Context Construction
↓
LLM Generation (Grounded Answer)


Each component is implemented as an independent module.

---

## Document Ingestion and Embeddings

- Input documents are stored as plain text files
- Documents are embedded using a sentence-transformer model
- Embeddings are indexed in a FAISS vector database for efficient similarity search

This process enables semantic retrieval rather than keyword-based matching.

---

## Retrieval Module

The retrieval component:
- Encodes user queries into vector embeddings
- Performs similarity search over the FAISS index
- Returns the top-k most relevant document chunks

This ensures that only semantically relevant context is passed to the language
model.

---

## Generation Module

The generation component:
- Constructs a constrained prompt using the retrieved context
- Instructs the language model to answer **using only the provided context**
- Uses a lightweight local LLM (`google/flan-t5-small`) for reproducibility

This design enforces grounded generation and minimizes hallucinations.

---

## Example

**Question:**
What is retrieval augmented generation?

**Answer:**
Combines information retrieval with large language models to generate grounded and factual responses.

The answer is derived exclusively from retrieved documents, demonstrating correct
RAG behavior.

---

---

## Reproducibility

To reproduce the full pipeline:

```bash
pip install -r requirements.txt
python data/ingest.py
python -m rag.test_retrieval
python -m rag.pipeline

Technologies Used

Python

SentenceTransformers

FAISS

Hugging Face Transformers

PyTorch

Vector Search

Retrieval-Augmented Generation (RAG)

Conclusions

This project demonstrates how a clean separation between retrieval and generation
can significantly improve the reliability of language model outputs. By grounding
responses in retrieved documents, the system avoids hallucinations and provides
transparent, explainable answers.

The modular design allows easy extension to larger document collections, more
advanced retrievers, or different language models.

Author

Carlos Navarro
M.Sc. Artificial Intelligence
Polytechnic University of Madrid
