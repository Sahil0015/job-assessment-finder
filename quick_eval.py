"""Quick evaluation script to calculate overall recall@10"""
import pandas as pd
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from pipeline import AssessmentRAGPipeline
from config import ASSESSMENTS_CSV, FINAL_RECOMMENDATIONS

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

print("="*80)
print(f"RECALL@{FINAL_RECOMMENDATIONS} EVALUATION")
print("="*80)

# Initialize pipeline
print("\nInitializing pipeline...")
pipeline = AssessmentRAGPipeline(ASSESSMENTS_CSV, use_reranker=True)

total_matches = 0
total_expected = 0
total_expected_in_catalog = 0

print(f"\nEvaluating {len(grouped)} queries (top {FINAL_RECOMMENDATIONS} results)...")
print("-"*80)

for idx, row in grouped.iterrows():
    query = row['Query']
    expected_urls = row['Assessment_url']
    expected_norm = {normalize_url(u) for u in expected_urls}
    
    # Count how many expected URLs actually exist in catalog
    expected_in_catalog = expected_norm.intersection(ass_urls_norm)
    total_expected_in_catalog += len(expected_in_catalog)
    
    # Get predictions (top 10)
    predicted_urls = pipeline.recommend(query, top_n=FINAL_RECOMMENDATIONS)
    predicted_norm = {normalize_url(u) for u in predicted_urls}
    
    # Calculate matches
    matches = expected_norm.intersection(predicted_norm)
    
    total_matches += len(matches)
    total_expected += len(expected_urls)
    
    recall = len(matches) / len(expected_urls) * 100
    recall_adjusted = len(matches) / len(expected_in_catalog) * 100 if expected_in_catalog else 0
    
    print(f"\nQuery {idx+1}: {query[:60]}...")
    print(f"  Expected: {len(expected_urls)}, In catalog: {len(expected_in_catalog)}")
    print(f"  Matches: {len(matches)} / {FINAL_RECOMMENDATIONS} predicted")
    print(f"  Recall@{FINAL_RECOMMENDATIONS}: {recall:.1f}% (adjusted: {recall_adjusted:.1f}%)")
    
    if matches:
        print(f"  Matched: {list(matches)[:2]}")
    
    if len(expected_in_catalog) - len(matches) > 0:
        missed_in_catalog = expected_in_catalog - predicted_norm
        if missed_in_catalog:
            print(f"  Missed (in catalog): {list(missed_in_catalog)[:2]}")

print("\n" + "="*80)
print("SUMMARY")
print("="*80)

overall_recall = total_matches / total_expected * 100 if total_expected else 0
adjusted_recall = total_matches / total_expected_in_catalog * 100 if total_expected_in_catalog else 0

print(f"\nTotal matches: {total_matches}")
print(f"Total expected: {total_expected}")
print(f"Total expected (in catalog): {total_expected_in_catalog}")
print(f"\nOverall Recall@{FINAL_RECOMMENDATIONS}: {overall_recall:.1f}%")
print(f"Adjusted Recall@{FINAL_RECOMMENDATIONS} (only counting URLs in catalog): {adjusted_recall:.1f}%")
print(f"\nNote: {total_expected - total_expected_in_catalog} expected URLs don't exist in assessments.csv")
