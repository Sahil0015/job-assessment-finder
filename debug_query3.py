"""Debug specific failing queries"""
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

# Check which URLs exist in assessments
assessments_df = pd.read_csv("assessments.csv")
ass_urls_norm = {normalize_url(u) for u in assessments_df['url'].dropna().unique()}

# Initialize
pipeline = AssessmentRAGPipeline(ASSESSMENTS_CSV, use_reranker=True)
reranker = get_reranker()

# Look at Query 3 (0% recall, 8 in catalog)
print("="*80)
print("QUERY 3 ANALYSIS (0% recall)")
print("="*80)

query_idx = 2  # 0-indexed
query = grouped.iloc[query_idx]['Query']
expected_urls = grouped.iloc[query_idx]['Assessment_url']
expected_norm = {normalize_url(u) for u in expected_urls}
expected_in_catalog = expected_norm.intersection(ass_urls_norm)

print(f"\nQuery: {query[:200]}...")
print(f"\nExpected URLs in catalog ({len(expected_in_catalog)}):")
for url in expected_in_catalog:
    print(f"  {url}")

# Get retrieved docs
retrieved_docs = pipeline.retriever.retrieve_aggressive(query)

# Rerank and find expected URLs
scored_docs = reranker.rerank_with_scores(query, retrieved_docs)

print(f"\nRanks of expected URLs:")
for score, doc in scored_docs:
    url = normalize_url(doc.metadata.get('url', ''))
    if url in expected_in_catalog:
        rank = next((i+1 for i, (s, d) in enumerate(scored_docs) if normalize_url(d.metadata.get('url', '')) == url), -1)
        print(f"  Rank {rank}: {doc.metadata.get('test_name', 'N/A')} (score: {score:.4f})")

print(f"\nTop 5 predicted:")
for i, (score, doc) in enumerate(scored_docs[:5], 1):
    print(f"  {i}. {doc.metadata.get('test_name', 'N/A')} (score: {score:.4f})")
