from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def main():
    # Resolve paths
    current_file_path = Path(__file__).resolve()
    project_root = current_file_path.parent.parent.parent
    knowledge_base_path = project_root / "knowledge_base"

    # Load documents
    documents = []
    for file_path in knowledge_base_path.glob("*.txt"):
        loader = TextLoader(str(file_path))
        documents.extend(loader.load())

    # Create embeddings model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Build FAISS vector store
    vector_store = FAISS.from_documents(documents, embeddings)

    # Save vector store
    vector_store_path = project_root / "vector_store"
    vector_store.save_local(str(vector_store_path))

    print("Vector store created successfully ✅")
    print(f"Documents indexed: {len(documents)}")

if __name__ == "__main__":
    main()
