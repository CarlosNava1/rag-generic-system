from transformers import pipeline

class Generator:
    def __init__(self):
        self.generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-small",
            max_length=200
        )

    def generate(self, question, context):
        prompt = (
            "Answer the question using ONLY the context below.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
        result = self.generator(prompt)
        return result[0]["generated_text"]
