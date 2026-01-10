"""Cross-encoder based reranker for improving retrieval quality"""
from typing import List, Tuple, Set
from langchain.schema import Document
from sentence_transformers import CrossEncoder
import numpy as np
import re


class ReRanker:
    """
    Cross-encoder based reranker with keyword boosting for improved precision.
    Combines cross-encoder scores with keyword matching for better recall.
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize the reranker with a cross-encoder model.
        
        Args:
            model_name: HuggingFace model name for cross-encoder
        """
        print(f"Loading cross-encoder model: {model_name}")
        self.model = CrossEncoder(model_name, max_length=512)
        print(f"✓ Reranker initialized")
    
    def extract_query_keywords(self, query: str) -> Set[str]:
        """Extract important technical keywords from query"""
        keywords = set()
        query_lower = query.lower()
        
        # Technical terms to look for (ordered by specificity - most specific first)
        tech_terms = [
            # Most specific technical skills - should be weighted highest
            'selenium', 'automata', 'javascript', 'typescript', 'python', 'java', 
            'sql', 'html', 'css', 'css3', 'react', 'angular', 'vue', 'node',
            '.net', 'c#', 'c++', 'php', 'ruby', 'go', 'rust', 'kotlin', 'swift',
            'android', 'ios', 'flutter', 'react native',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'devops', 'ci/cd',
            'hadoop', 'spark', 'tensorflow', 'pytorch', 'machine learning', 'ml', 'ai',
            'excel', 'tableau', 'power bi', 'powerbi', 'word', 'powerpoint', 'outlook',
            'sap', 'salesforce', 'oracle', 'mysql', 'postgresql', 'mongodb',
            # Testing specific
            'qa', 'testing', 'automation', 'manual testing', 'test automation',
            # Leadership and executive roles
            'coo', 'ceo', 'cto', 'cfo', 'executive', 'director', 'president', 'vp',
            'leadership', 'enterprise leadership', 'senior leadership',
            # Job roles and domains
            'seo', 'content', 'marketing', 'sales', 'finance', 'accounting', 'banking',
            'communication', 'data', 'analyst', 'developer', 'engineer', 'consultant',
            'verbal', 'numerical', 'reasoning', 'cognitive', 'personality',
            'customer service', 'call center', 'administrative', 'administrative assistant',
            'agile', 'scrum', 'project management',
            # Additional assessment-related terms
            'opq', 'verify', 'competency', 'aptitude', 'profiling',
            'graduate', 'entry level', 'professional', 'managerial', 'senior',
            'english', 'comprehension', 'writing', 'inductive', 'deductive',
            'data warehouse', 'warehousing', 'business intelligence', 'bi',
        ]
        
        for term in tech_terms:
            if term in query_lower:
                keywords.add(term)
        
        return keywords
    
    def calculate_keyword_boost(self, query_keywords: Set[str], doc_content: str, doc_metadata: dict = None) -> float:
        """
        Calculate a boost score based on keyword matches.
        Heavily weights technical keyword matches in test names.
        
        Args:
            query_keywords: Keywords extracted from query
            doc_content: Document content
            doc_metadata: Document metadata (for test name matching)
            
        Returns:
            Boost score (0.0 to 3.0)
        """
        if not query_keywords:
            return 0.0
        
        doc_lower = doc_content.lower()
        test_name = (doc_metadata.get('test_name', '') if doc_metadata else '').lower()
        url = (doc_metadata.get('url', '') if doc_metadata else '').lower()
        
        # Count matches in content
        content_matches = sum(1 for kw in query_keywords if kw in doc_lower)
        
        # Count matches in test name (much higher value)
        name_matches = sum(1 for kw in query_keywords if kw in test_name)
        
        # Count matches in URL (also high value)
        url_matches = sum(1 for kw in query_keywords if kw in url)
        
        # Calculate weighted boost
        # Name/URL matches are worth 3x content matches
        total_score = content_matches + (name_matches * 3) + (url_matches * 3)
        max_possible = len(query_keywords) * 4  # Assume max if all keywords match in all places
        
        # Normalize to 0-3 range
        boost = min(3.0, (total_score / max(max_possible, 1)) * 3.0)
        
        return boost
    
    def rerank(
        self, 
        query: str, 
        documents: List[Document], 
        top_k: int = None,
        keyword_boost_weight: float = 0.5
    ) -> List[Document]:
        """
        Rerank documents using keyword matching as PRIMARY scorer for technical queries.
        Cross-encoder is used as a secondary tiebreaker.
        
        Args:
            query: The search query
            documents: List of documents to rerank
            top_k: Number of documents to return (default: all)
            keyword_boost_weight: Weight for keyword matching boost (0-1)
            
        Returns:
            Reranked list of documents
        """
        if not documents:
            return documents
        
        if top_k is None:
            top_k = len(documents)
        
        # Extract query keywords for boosting
        query_keywords = self.extract_query_keywords(query)
        
        # Create query-document pairs
        pairs = [(query, doc.page_content) for doc in documents]
        
        # Get cross-encoder scores
        raw_scores = self.model.predict(pairs, show_progress_bar=False)
        
        # Normalize scores to 0-1 range for combining
        score_min = np.min(raw_scores)
        score_max = np.max(raw_scores)
        score_range = score_max - score_min if score_max > score_min else 1.0
        normalized_scores = (raw_scores - score_min) / score_range
        
        # Calculate final scores - keyword matching is PRIMARY for technical queries
        final_scores = []
        for i, doc in enumerate(documents):
            base_score = normalized_scores[i]
            
            # Add keyword boost (uses metadata for test name matching)
            metadata = doc.metadata if hasattr(doc, 'metadata') else {}
            keyword_boost = self.calculate_keyword_boost(query_keywords, doc.page_content, metadata)
            
            # For technical queries (many keywords), keyword matching is PRIMARY
            # Cross-encoder becomes a small tiebreaker
            if len(query_keywords) >= 5:
                # Highly technical query - keyword is 85% of score
                final_score = 0.85 * (keyword_boost / 3.0) + 0.15 * base_score
            elif len(query_keywords) >= 3:
                # Moderately technical - keyword is 70% of score
                final_score = 0.70 * (keyword_boost / 3.0) + 0.30 * base_score
            else:
                # Generic query - more balanced
                final_score = 0.50 * (keyword_boost / 3.0) + 0.50 * base_score
            
            final_scores.append(final_score)
        
        # Sort by final score (descending)
        scored_docs = list(zip(final_scores, raw_scores, documents))
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        # Return top_k documents
        reranked = [doc for _, _, doc in scored_docs[:top_k]]
        
        return reranked
    
    def rerank_with_scores(
        self, 
        query: str, 
        documents: List[Document]
    ) -> List[Tuple[float, Document]]:
        """
        Rerank documents and return scores along with documents.
        
        Args:
            query: The search query
            documents: List of documents to rerank
            
        Returns:
            List of (score, document) tuples, sorted by score descending
        """
        if not documents:
            return []
        
        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.model.predict(pairs, show_progress_bar=False)
        
        scored_docs = list(zip(scores, documents))
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        return scored_docs


# Global reranker instance (lazy loaded)
_reranker = None

def get_reranker() -> ReRanker:
    """Get or create the global reranker instance"""
    global _reranker
    if _reranker is None:
        _reranker = ReRanker()
    return _reranker
