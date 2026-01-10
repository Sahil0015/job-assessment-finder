"""Deep debug - check if expected URLs exist and where they rank"""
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

# Load assessments to check which expected URLs actually exist
assessments_df = pd.read_csv("assessments.csv")
ass_urls_norm = {normalize_url(u) for u in assessments_df['url'].dropna().unique()}

# Expected URLs for query 1
expected_urls = [
    "https://www.shl.com/solutions/products/product-catalog/view/shl-verify-interactive-numerical-calculation",
    "https://www.shl.com/solutions/products/product-catalog/view/administrative-professional-short-form/",
    "https://www.shl.com/solutions/products/product-catalog/view/verify-verbal-ability-next-generation",
    "https://www.shl.com/solutions/products/product-catalog/view/occupational-personality-questionnaire-opq32r/",
    "https://www.shl.com/solutions/products/product-catalog/view/professional-7-1-solution/"
]

print("=" * 80)
print("CHECKING WHICH EXPECTED URLS EXIST IN ASSESSMENTS.CSV")
print("=" * 80)

exists_count = 0
for url in expected_urls:
    norm = normalize_url(url)
    exists = norm in ass_urls_norm
    status = "[EXISTS]" if exists else "[MISSING]"
    print(f"{status} {norm}")
    if exists:
        exists_count += 1

print(f"\n{exists_count} / {len(expected_urls)} expected URLs exist in assessments.csv")

# Now let's search for those that exist and see where they rank
print("\n" + "=" * 80)
print("CHECKING RETRIEVAL RANKS FOR EXISTING URLs")
print("=" * 80)

# Load train data
train_df = pd.read_csv("train.csv")
grouped = train_df.groupby("Query")["Assessment_url"].apply(list).reset_index()

# Initialize pipeline
print("\nInitializing pipeline...")
pipeline = AssessmentRAGPipeline(ASSESSMENTS_CSV)

first_query = grouped.iloc[0]['Query']

# Get ALL retrieved docs
print("\nRetrieving...")
retrieved_docs = pipeline.retriever.retrieve_aggressive(first_query)

print(f"Total retrieved: {len(retrieved_docs)}")

# Check where expected URLs appear
expected_norm = {normalize_url(u) for u in expected_urls}
existing_expected = expected_norm.intersection(ass_urls_norm)

print(f"\nSearching for {len(existing_expected)} existing expected URLs in retrieved results...")

for rank, doc in enumerate(retrieved_docs, 1):
    url = doc.metadata.get('url', '')
    norm = normalize_url(url)
    if norm in existing_expected:
        print(f"  Found at rank {rank}: {norm}")
        print(f"    Test name: {doc.metadata.get('test_name', 'N/A')}")

# Let's also check if these assessments exist by searching by name
print("\n" + "=" * 80)
print("SEARCHING ASSESSMENTS BY NAME")
print("=" * 80)

search_terms = [
    "verify interactive numerical",
    "verify verbal ability",
    "occupational personality questionnaire",
    "opq32r",
    "opq"
]

for term in search_terms:
    matches = assessments_df[assessments_df['test_name'].str.lower().str.contains(term.lower())]
    if len(matches) > 0:
        print(f"\nSearch term: '{term}'")
        for idx, row in matches.iterrows():
            print(f"  - {row['test_name']}")
            print(f"    {row['url']}")
