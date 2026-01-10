"""Debug script to trace retrieval quality with reranking"""
import pandas as pd
import sys
import io

# Redirect stdout to handle encoding issues on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from pipeline import AssessmentRAGPipeline
from config import ASSESSMENTS_CSV

def normalize_url(url):
    """Normalize URL for comparison"""
    if not url:
        return url
    url = url.strip().rstrip('/')
    url = url.replace('/solutions/products/', '/products/')
    return url.lower()

# Load train data
train_df = pd.read_csv("train.csv")
grouped = train_df.groupby("Query")["Assessment_url"].apply(list).reset_index()

# Initialize pipeline (with reranker)
print("Initializing pipeline with reranker...")
pipeline = AssessmentRAGPipeline(ASSESSMENTS_CSV, use_reranker=True)

# Test first query
print("\n" + "=" * 80)
print("TESTING FIRST QUERY (WITH RERANKING)")
print("=" * 80)

first_query = grouped.iloc[0]['Query']
expected_urls = grouped.iloc[0]['Assessment_url']

print(f"\nQuery:\n{first_query[:500]}...")
print(f"\nExpected URLs ({len(expected_urls)}):")
for url in expected_urls:
    norm = normalize_url(url)
    print(f"  {norm}")

# Get predictions
predicted_urls = pipeline.recommend(first_query, top_n=50)

print(f"\nPredicted URLs (top 10 of {len(predicted_urls)}):")
for url in predicted_urls[:10]:
    norm = normalize_url(url)
    print(f"  {norm}")

# Check overlap
expected_norm = {normalize_url(u) for u in expected_urls}
predicted_norm = {normalize_url(u) for u in predicted_urls}

matches = expected_norm.intersection(predicted_norm)
print(f"\nMatches: {len(matches)} / {len(expected_urls)}")

if matches:
    print("Matched URLs:")
    for m in matches:
        print(f"  [OK] {m}")

missed = expected_norm - predicted_norm
if missed:
    print("\nMissed URLs (may not exist in catalog):")
    for m in missed:
        print(f"  [MISS] {m}")
