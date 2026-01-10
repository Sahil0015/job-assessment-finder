"""Debug script to understand URL matching issues"""
import pandas as pd

# Load data
train_df = pd.read_csv("train.csv")
assessments_df = pd.read_csv("assessments.csv")

def normalize_url(url):
    """Normalize URL for comparison"""
    if not url:
        return url
    url = url.strip().rstrip('/')
    url = url.replace('/solutions/products/', '/products/')
    return url.lower()

# Test with a specific example
train_url = "https://www.shl.com/solutions/products/product-catalog/view/automata-fix-new/"
ass_url = "https://www.shl.com/products/product-catalog/view/automata-fix-new/"

print("=" * 80)
print("URL NORMALIZATION TEST")
print("=" * 80)
print(f"Train URL:      {train_url}")
print(f"Assessment URL: {ass_url}")
print(f"Normalized train:      {normalize_url(train_url)}")
print(f"Normalized assessment: {normalize_url(ass_url)}")
print(f"Match: {normalize_url(train_url) == normalize_url(ass_url)}")

print("\n" + "=" * 80)
print("FULL OVERLAP ANALYSIS")
print("=" * 80)

# Get all normalized URLs
train_urls_norm = {normalize_url(u): u for u in train_df['Assessment_url'].dropna().unique()}
ass_urls_norm = {normalize_url(u): u for u in assessments_df['url'].dropna().unique()}

print(f"Unique train URLs: {len(train_urls_norm)}")
print(f"Unique assessment URLs: {len(ass_urls_norm)}")

# Find overlap
overlap_norm = set(train_urls_norm.keys()).intersection(set(ass_urls_norm.keys()))
print(f"Overlap after normalization: {len(overlap_norm)}")

# Missing from assessments (after normalization)
missing = set(train_urls_norm.keys()) - set(ass_urls_norm.keys())
print(f"Missing from assessments: {len(missing)}")

print("\n" + "=" * 80)
print("MISSING URLS (in train but not in assessments)")
print("=" * 80)
for norm_url in sorted(missing):
    orig_url = train_urls_norm[norm_url]
    print(f"  {orig_url}")

print("\n" + "=" * 80)
print("OVERLAPPING URLS (exist in both)")
print("=" * 80)
for i, norm_url in enumerate(sorted(overlap_norm)[:10]):
    train_orig = train_urls_norm[norm_url]
    ass_orig = ass_urls_norm[norm_url]
    print(f"\n{i+1}. Normalized: {norm_url}")
    print(f"   Train:      {train_orig}")
    print(f"   Assessment: {ass_orig}")
