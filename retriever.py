"""Aggressive Multi-Strategy Retriever for Maximum Recall"""
from typing import List, Set, Dict
from langchain.schema import Document
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from config import RETRIEVAL_K
import re


class FlexibleRetriever:
    """
    Aggressive retriever designed for maximum recall.
    Uses multiple retrieval strategies and returns union of all results.
    """
    
    def __init__(self, vector_store, documents: List[Document]):
        """
        Initialize retrievers
        
        Args:
            vector_store: FAISS vector store for semantic search
            documents: List of Document objects for BM25
        """
        self.vector_store = vector_store
        self.documents = documents
        
        # Build URL to document index for fast lookup
        self.url_to_doc: Dict[str, Document] = {}
        for doc in documents:
            if hasattr(doc, 'metadata') and 'url' in doc.metadata:
                self.url_to_doc[doc.metadata['url']] = doc
        
        # Semantic retriever from vector store
        self.semantic_retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": RETRIEVAL_K}
        )
        
        # BM25 keyword retriever
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = RETRIEVAL_K
        
        # Hybrid retriever (ensemble)
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.semantic_retriever],
            weights=[0.5, 0.5]
        )
        
        print(f"✓ Retriever initialized with k={RETRIEVAL_K}")
    
    def extract_key_terms(self, query: str) -> List[str]:
        """Extract important keywords from query for targeted search"""
        # Common technical/role keywords to look for
        tech_patterns = [
            r'\bjava\b', r'\bpython\b', r'\b\.net\b', r'\bdotnet\b', r'\bsql\b',
            r'\bjavascript\b', r'\bjs\b', r'\breact\b', r'\bangular\b', r'\bvue\b',
            r'\bc\+\+\b', r'\bc#\b', r'\bcsharp\b', r'\bphp\b', r'\bruby\b',
            r'\bagile\b', r'\bscrum\b', r'\bdevops\b', r'\baws\b', r'\bazure\b',
            r'\bandroid\b', r'\bios\b', r'\bmobile\b', r'\bhadoop\b', r'\bspark\b',
            r'\bmachine learning\b', r'\bml\b', r'\bai\b', r'\bdata science\b',
            r'\baccounting\b', r'\bfinance\b', r'\bsales\b', r'\bmarketing\b',
            r'\bleadership\b', r'\bmanagement\b', r'\bexecutive\b', r'\bdirector\b',
            r'\bcoo\b', r'\bceo\b', r'\bcto\b', r'\bcfo\b', r'\bmanager\b',
            r'\bdeveloper\b', r'\bengineer\b', r'\banalyst\b', r'\bconsultant\b',
            r'\bcommunication\b', r'\binterpersonal\b', r'\bteamwork\b', r'\bcollaborate\b',
            r'\bcognitive\b', r'\bpersonality\b', r'\bbehavior\b', r'\bverbal\b',
            r'\bnumerical\b', r'\breasoning\b', r'\bentry.?level\b', r'\bgraduate\b',
            r'\bsenior\b', r'\bjunior\b', r'\bmid.?level\b', r'\bprofessional\b',
            r'\bcustomer service\b', r'\bcall center\b', r'\bcontact center\b',
            r'\bdata entry\b', r'\btyping\b', r'\badministrative\b', r'\bclerical\b',
            r'\bhealthcare\b', r'\bnursing\b', r'\bmedical\b', r'\bpharmacy\b',
            r'\bretail\b', r'\bbanking\b', r'\binsurance\b', r'\bhospitality\b',
            r'\bselenium\b', r'\btesting\b', r'\bqa\b', r'\bautomation\b',
            r'\bcss\b', r'\bhtml\b', r'\bexcel\b', r'\bword\b', r'\bpowerpoint\b',
            r'\btableau\b', r'\bpower bi\b', r'\bseo\b', r'\bcontent\b', r'\bwriter\b',
        ]
        
        terms = []
        query_lower = query.lower()
        for pattern in tech_patterns:
            if re.search(pattern, query_lower):
                match = re.search(pattern, query_lower)
                if match:
                    terms.append(match.group().strip())
        
        return list(set(terms))
    
    def retrieve(self, query: str, mode: str = "hybrid") -> List[Document]:
        """
        Single-mode retrieval
        
        Args:
            query: Search query
            mode: "keyword", "semantic", or "hybrid"
            
        Returns:
            Retrieved documents
        """
        if mode == "keyword":
            return self.bm25_retriever.invoke(query)
        elif mode == "semantic":
            return self.semantic_retriever.invoke(query)
        elif mode == "hybrid":
            return self.hybrid_retriever.invoke(query)
        else:
            raise ValueError(f"Invalid mode: {mode}. Must be 'keyword', 'semantic', or 'hybrid'")
    
    def retrieve_aggressive(self, query: str) -> List[Document]:
        """
        AGGRESSIVE retrieval for maximum recall.
        Runs multiple strategies and returns UNION of all results.
        
        Strategies:
        1. Semantic search on full query
        2. BM25 on full query
        3. BM25 on extracted key terms
        4. Hybrid search on full query
        5. Direct keyword matching in test names
        
        Args:
            query: Search query
            
        Returns:
            Union of all retrieved documents (deduplicated by URL)
        """
        print(f"  Running aggressive multi-strategy retrieval...")
        
        seen_urls: Set[str] = set()
        all_docs: List[Document] = []
        priority_docs: List[Document] = []  # Documents with direct keyword matches
        
        def add_docs(docs: List[Document], source: str, is_priority: bool = False):
            added = 0
            for doc in docs:
                if hasattr(doc, 'metadata') and 'url' in doc.metadata:
                    url = doc.metadata['url']
                    if url not in seen_urls:
                        seen_urls.add(url)
                        if is_priority:
                            priority_docs.append(doc)
                        else:
                            all_docs.append(doc)
                        added += 1
            print(f"    {source}: +{added} new (total: {len(all_docs) + len(priority_docs)})")
        
        # Strategy 1: Semantic search on full query
        try:
            semantic_docs = self.semantic_retriever.invoke(query)
            add_docs(semantic_docs, "Semantic (full query)")
        except Exception as e:
            print(f"    ⚠️ Semantic search failed: {e}")
        
        # Strategy 2: BM25 on full query
        try:
            bm25_docs = self.bm25_retriever.invoke(query)
            add_docs(bm25_docs, "BM25 (full query)")
        except Exception as e:
            print(f"    ⚠️ BM25 search failed: {e}")
        
        # Strategy 3: BM25 on extracted key terms
        key_terms = self.extract_key_terms(query)
        if key_terms:
            term_query = " ".join(key_terms)
            print(f"    Key terms extracted: {key_terms}")
            try:
                term_docs = self.bm25_retriever.invoke(term_query)
                add_docs(term_docs, f"BM25 (key terms)")
            except Exception as e:
                print(f"    ⚠️ Key terms BM25 failed: {e}")
        
        # Strategy 4: Hybrid search
        try:
            hybrid_docs = self.hybrid_retriever.invoke(query)
            add_docs(hybrid_docs, "Hybrid ensemble")
        except Exception as e:
            print(f"    ⚠️ Hybrid search failed: {e}")
        
        # Strategy 5: Direct test name matching for technical keywords
        if key_terms:
            matched_docs = self._find_docs_by_test_name(key_terms, seen_urls)
            if matched_docs:
                for doc in matched_docs:
                    seen_urls.add(doc.metadata['url'])
                    priority_docs.append(doc)
                print(f"    Direct name match: +{len(matched_docs)} priority docs")
        
        print(f"  Total unique candidates: {len(all_docs) + len(priority_docs)}")
        
        # Return priority docs first, then regular docs
        return priority_docs + all_docs
    
    def _find_docs_by_test_name(self, keywords: List[str], exclude_urls: Set[str]) -> List[Document]:
        """
        Find documents where the test name contains any of the keywords.
        This ensures technical skill tests are prioritized when relevant keywords are in query.
        """
        matched = []
        for doc in self.documents:
            url = doc.metadata.get('url', '')
            if url in exclude_urls:
                continue
            
            test_name = doc.metadata.get('test_name', '').lower()
            content_lower = doc.page_content.lower()
            
            for kw in keywords:
                kw_lower = kw.lower()
                # Check if keyword appears in test name or very prominently in content
                if kw_lower in test_name:
                    matched.append(doc)
                    break
                # Also check URL slug
                elif kw_lower in url.lower():
                    matched.append(doc)
                    break
        
        return matched
    
    def retrieve_parallel(self, technical_query: str, soft_query: str, role_query: str, k_per_aspect: int = 30) -> List[Document]:
        """
        Parallel retrieval strategy: search each aspect separately and union results.
        Now with BOTH BM25 and Semantic for each aspect.
        
        Args:
            technical_query: Technical skills query
            soft_query: Soft skills query  
            role_query: Role/seniority query
            k_per_aspect: Number of results per strategy
            
        Returns:
            Union of all retrieved documents
        """
        print(f"  Technical: {technical_query[:60] if technical_query else 'None'}...")
        print(f"  Soft: {soft_query[:60] if soft_query else 'None'}...")
        print(f"  Role: {role_query[:60] if role_query else 'None'}...")
        
        seen_urls: Set[str] = set()
        union_docs: List[Document] = []
        
        def add_docs(docs: List[Document]):
            for doc in docs:
                if hasattr(doc, 'metadata') and 'url' in doc.metadata:
                    url = doc.metadata['url']
                    if url not in seen_urls:
                        seen_urls.add(url)
                        union_docs.append(doc)
        
        # Set k for retrievers
        self.bm25_retriever.k = k_per_aspect
        
        # Technical: Both BM25 and Semantic
        if technical_query and technical_query.strip():
            try:
                add_docs(self.bm25_retriever.invoke(technical_query))
                add_docs(self.semantic_retriever.invoke(technical_query))
            except Exception as e:
                print(f"    ⚠️ Technical retrieval failed: {e}")
        
        # Soft skills: Both BM25 and Semantic
        if soft_query and soft_query.strip():
            try:
                add_docs(self.bm25_retriever.invoke(soft_query))
                add_docs(self.semantic_retriever.invoke(soft_query))
            except Exception as e:
                print(f"    ⚠️ Soft skills retrieval failed: {e}")
        
        # Role: Both BM25 and Semantic
        if role_query and role_query.strip():
            try:
                add_docs(self.bm25_retriever.invoke(role_query))
                add_docs(self.semantic_retriever.invoke(role_query))
            except Exception as e:
                print(f"    ⚠️ Role retrieval failed: {e}")
        
        print(f"  Retrieved: {len(union_docs)} unique candidates")
        return union_docs
