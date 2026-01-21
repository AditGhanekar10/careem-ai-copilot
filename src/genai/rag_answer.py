from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline

def main():
    # Resolve paths
    current_file_path = Path(__file__).resolve()
    project_root = current_file_path.parent.parent.parent
    vector_store_path = project_root / "vector_store"

    # Load embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load vector store
    vector_store = FAISS.load_local(
        str(vector_store_path),
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Question
    question = "Why are ride cancellations high in Karachi?"

    # Retrieve relevant docs
    docs = vector_store.similarity_search(question, k=2)

    context = "\n\n".join([doc.page_content for doc in docs])

    # Load a lightweight LLM
    llm = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        max_length=256
    )

    # Prompt
    prompt = f"""
You are a data analyst at a ride-hailing company.

Context:
{context}

Question:
{question}

Answer in clear, business-friendly language.
"""

    # Generate answer
    response = llm(prompt)

    print("\n--- GENAI ANSWER ---\n")
    print(response[0]["generated_text"])

if __name__ == "__main__":
    main()
