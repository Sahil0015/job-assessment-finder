"""Script to regenerate FAISS index with enriched document content"""
import sys
import io

# Handle encoding issues on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from data_loader import DataLoader
from embeddings import EmbeddingManager
from config import ASSESSMENTS_CSV

def main():
    print("="*80)
    print("REGENERATING FAISS INDEX WITH ENRICHED CONTENT")
    print("="*80)
    
    # Load assessments
    print("\n1. Loading assessments...")
    data_loader = DataLoader()
    df = data_loader.load_assessments(ASSESSMENTS_CSV)
    print(f"   Loaded {len(df)} assessments")
    
    # Prepare documents with enriched content
    print("\n2. Preparing enriched documents...")
    documents = data_loader.prepare_documents(df)
    print(f"   Prepared {len(documents)} documents")
    
    # Show sample document
    print("\n3. Sample document content:")
    print("-"*40)
    print(documents[0].page_content[:500])
    print("-"*40)
    print("Metadata:", documents[0].metadata)
    
    # Create and save vector store
    print("\n4. Creating vector store (this may take a few minutes)...")
    embedding_manager = EmbeddingManager()
    vector_store = embedding_manager.create_and_save_vector_store(documents)
    
    print("\n" + "="*80)
    print("DONE! FAISS index has been regenerated.")
    print("="*80)

if __name__ == "__main__":
    main()
