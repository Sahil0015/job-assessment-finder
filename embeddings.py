from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from config import EMBEDDING_MODEL, ASSESSMENTS_CSV


class EmbeddingManager:
    """Manages embeddings and vector store"""
    
    def __init__(self):
        """Initialize embedding model"""
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    
    def create_and_save_vector_store(self, documents, path="faiss_index"):
        """Create FAISS vector store from documents and save it"""
        print(f"Creating vector store with {len(documents)} documents...")
        vector_store = FAISS.from_documents(documents, self.embeddings)
        vector_store.save_local(path)
        print(f"Vector store saved to {path}")
        return vector_store
    
    def load_vector_store(self, path="faiss_index"):
        """Load vector store from disk"""
        vector_store = FAISS.load_local(path, self.embeddings, allow_dangerous_deserialization=True)
        print(f"Vector store loaded from {path}")
        return vector_store


if __name__ == "__main__":
    from data_loader import DataLoader
    
    print("Loading assessments...")
    df = DataLoader.load_assessments(ASSESSMENTS_CSV)
    
    print("Preparing documents...")
    documents = DataLoader.prepare_documents(df)
    
    print(f"Loaded embedding model: {EMBEDDING_MODEL}")
    manager = EmbeddingManager()
    manager.create_and_save_vector_store(documents)
    
    print("\n✓ Embeddings generated and saved successfully!")
