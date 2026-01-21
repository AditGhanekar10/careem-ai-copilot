from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def main():
    # Resolve paths
    current_file_path = Path(__file__).resolve()
    project_root = current_file_path.parent.parent.parent
    vector_store_path = project_root / "vector_store"

    # Load embeddings model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load vector store
    vector_store = FAISS.load_local(
        str(vector_store_path),
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Query
    query = "Why are ride cancellations high in Karachi?"

    # Retrieve documents
    docs = vector_store.similarity_search(query, k=2)

    print("\nRetrieved documents:\n")
    for i, doc in enumerate(docs, 1):
        print(f"--- Document {i} ---")
        print(doc.page_content)
        print()

if __name__ == "__main__":
    main()
