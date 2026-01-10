"""Debug why specific queries have 0 recall"""
import pandas as pd
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from pipeline import AssessmentRAGPipeline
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

# Get query 3 (index 2)
query_idx = 4  # Change this to debug different queries (0-indexed)
query = grouped.iloc[query_idx]['Query']
expected_urls = grouped.iloc[query_idx]['Assessment_url']

print("="*80)
print(f"DEBUGGING QUERY {query_idx + 1}")
print("="*80)
print(f"\nQuery: {query[:500]}")
print(f"\n{'='*80}")
print("EXPECTED URLs:")
for url in expected_urls:
    print(f"  {url}")

# Initialize pipeline
print(f"\n{'='*80}")
print("Initializing pipeline...")
pipeline = AssessmentRAGPipeline(ASSESSMENTS_CSV, use_reranker=True)

# Get predictions
predicted_urls = pipeline.recommend(query, top_n=10)

print(f"\n{'='*80}")
print("PREDICTED URLs (Top 10):")
for i, url in enumerate(predicted_urls, 1):
    in_expected = "✓ MATCH" if normalize_url(url) in {normalize_url(e) for e in expected_urls} else ""
    print(f"  {i}. {url} {in_expected}")

print(f"\n{'='*80}")
print("COMPARISON:")
expected_norm = {normalize_url(e) for e in expected_urls}
predicted_norm = {normalize_url(p) for p in predicted_urls}
matches = expected_norm.intersection(predicted_norm)
print(f"Matches: {len(matches)} / {len(expected_urls)} expected")
print(f"Recall: {len(matches)/len(expected_urls)*100:.1f}%")

# Check which expected URLs are in assessments at all
assessments_df = pd.read_csv("assessments.csv")
ass_urls_norm = {normalize_url(u) for u in assessments_df['url'].dropna().unique()}

print(f"\n{'='*80}")
print("EXPECTED URLs IN CATALOG:")
for url in expected_urls:
    url_norm = normalize_url(url)
    exists = "✓ EXISTS" if url_norm in ass_urls_norm else "✗ NOT FOUND"
    print(f"  {url} - {exists}")

# Show what the retriever is finding for key terms
print(f"\n{'='*80}")
print("SEMANTIC SEARCH FOR KEY TERMS:")
from retriever import AssessmentRetriever
retriever = pipeline.retriever

# Check if selenium/automation tests appear anywhere in retrieval
key_tests = ['selenium', 'automation', 'sql', 'java', 'javascript', 'html', 'css']
from embeddings import get_vectorstore
vs = get_vectorstore()

for term in key_tests:
    docs = vs.similarity_search(term, k=3)
    print(f"\n  '{term}' top 3:")
    for doc in docs:
        test_name = doc.metadata.get('test_name', 'N/A')
        url = doc.metadata.get('url', 'N/A')
        print(f"    - {test_name}")
