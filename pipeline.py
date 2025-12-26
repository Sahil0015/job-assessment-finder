"""Main RAG pipeline - Aggressive Maximum Recall Strategy"""
from typing import List
from data_loader import DataLoader
from embeddings import EmbeddingManager
from retriever import FlexibleRetriever
from config import FINAL_RECOMMENDATIONS


class AssessmentRAGPipeline:
    """RAG pipeline with aggressive retrieval for maximum recall"""
    
    def __init__(self, assessments_csv: str):
        """Initialize the pipeline"""
        print("="*80)
        print("Initializing Assessment RAG Pipeline (AGGRESSIVE MODE)")
        print("="*80)
        
        # Load data
        self.data_loader = DataLoader()
        self.df = self.data_loader.load_assessments(assessments_csv)
        self.documents = self.data_loader.prepare_documents(self.df)
        print(f"✓ Loaded {len(self.documents)} assessments\n")
        
        # Setup embeddings and vector store
        self.embedding_manager = EmbeddingManager()
        try:
            self.vector_store = self.embedding_manager.load_vector_store()
        except:
            print("No saved embeddings found, creating new vector store...")
            self.vector_store = self.embedding_manager.create_and_save_vector_store(self.documents)
        print()
        
        # Setup retriever
        self.retriever = FlexibleRetriever(self.vector_store, self.documents)
        print()
    
    def recommend(self, query: str, top_n: int = None) -> List[str]:
        """
        Generate recommendations using AGGRESSIVE multi-strategy retrieval.
        NO LLM PROCESSING - use raw query directly to avoid losing information.
        
        Args:
            query: Job description or query (used as-is)
            top_n: Number of URLs to return (default: FINAL_RECOMMENDATIONS)
            
        Returns:
            List of assessment URLs
        """
        if top_n is None:
            top_n = FINAL_RECOMMENDATIONS
        
        print(f"\n{'='*80}")
        print(f"Processing Query (AGGRESSIVE MODE)")
        print(f"{'='*80}")
        print(f"Query: {query[:150]}{'...' if len(query) > 150 else ''}\n")
        
        # AGGRESSIVE RETRIEVAL: Use raw query directly with multiple strategies
        print("Running aggressive multi-strategy retrieval (no LLM processing)...")
        retrieved_docs = self.retriever.retrieve_aggressive(query)
        
        # Extract URLs from top results
        urls = []
        for doc in retrieved_docs[:top_n]:
            if hasattr(doc, 'metadata') and 'url' in doc.metadata:
                urls.append(doc.metadata['url'])
        
        # Fallback: If still no URLs, use hybrid search
        if not urls:
            print("  ⚠️ No URLs found, using fallback hybrid search...")
            fallback_docs = self.retriever.retrieve(query, mode="hybrid")
            urls = [doc.metadata['url'] for doc in fallback_docs[:top_n] if hasattr(doc, 'metadata') and 'url' in doc.metadata]
        
        print(f"  ✓ Returning {len(urls)} URLs\n")
        
        return urls


if __name__ == "__main__":
    from config import ASSESSMENTS_CSV
    
    pipeline = AssessmentRAGPipeline(ASSESSMENTS_CSV)
    
    # Test with example query
    test_query = "I am hiring for Java developers who can also collaborate effectively with my business teams. Looking for an assessment(s) that can be completed in 40 minutes."
    
    print("\n" + "="*80)
    print("TEST QUERY")
    print("="*80)
    
    urls = pipeline.recommend(test_query)
    
    print("\nRecommended Assessments:")
    for i, url in enumerate(urls, 1):
        print(f"  {i}. {url}")
