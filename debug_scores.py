"""Debug reranker scores for expected URLs"""
import pandas as pd
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from pipeline import AssessmentRAGPipeline
from reranker import get_reranker
from config import ASSESSMENTS_CSV

def normalize_url(url):
    if not url:
        return url
    url = url.strip().rstrip('/')
    url = url.replace('/solutions/products/', '/products/')
    return url.lower()

# Load train data
train_df = pd.read_csv("train.csv")
grouped = train_df.groupby("Query")["Assessment_url"].apply(list).reset_index()

# Initialize pipeline
print("Initializing...")
pipeline = AssessmentRAGPipeline(ASSESSMENTS_CSV, use_reranker=True)

first_query = grouped.iloc[0]['Query']
expected_urls = grouped.iloc[0]['Assessment_url']
expected_norm = {normalize_url(u) for u in expected_urls}

# Get retrieved docs
print("\nRetrieving...")
retrieved_docs = pipeline.retriever.retrieve_aggressive(first_query)
print(f"Retrieved {len(retrieved_docs)} docs")

# Get reranked docs with scores
print("\nReranking with scores...")
reranker = get_reranker()
scored_docs = reranker.rerank_with_scores(first_query, retrieved_docs)

print(f"\n{'='*80}")
print("CROSS-ENCODER SCORES FOR EXPECTED URLs")
print(f"{'='*80}")

# Find scores for expected URLs
for score, doc in scored_docs:
    url = doc.metadata.get('url', '')
    norm = normalize_url(url)
    if norm in expected_norm:
        # Find its rank
        rank = next((i+1 for i, (s, d) in enumerate(scored_docs) if normalize_url(d.metadata.get('url', '')) == norm), -1)
        print(f"\nExpected URL (rank {rank}): {norm}")
        print(f"  Score: {score:.4f}")
        print(f"  Test name: {doc.metadata.get('test_name', 'N/A')}")

print(f"\n{'='*80}")
print("TOP 10 BY CROSS-ENCODER SCORE")
print(f"{'='*80}")

for i, (score, doc) in enumerate(scored_docs[:10], 1):
    url = normalize_url(doc.metadata.get('url', ''))
    is_expected = "[EXPECTED]" if url in expected_norm else ""
    print(f"\n{i}. Score: {score:.4f} {is_expected}")
    print(f"   {doc.metadata.get('test_name', 'N/A')}")
    print(f"   {url}")
