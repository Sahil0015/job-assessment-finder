"""Configuration and constants for RAG pipeline"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Model Configuration
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

# Retrieval Parameters
RETRIEVAL_K = 300  # Retrieve MANY candidates for maximum recall
RERANK_CANDIDATES = 300  # How many candidates to rerank with cross-encoder
SEARCH_MODE = "hybrid"  # Options: "keyword", "semantic", "hybrid"
FINAL_RECOMMENDATIONS = 10  # Return top 10 results for recall calculation

# Assessment Type Mapping
ASSESSMENT_TYPES = {
    'A': 'Ability & Aptitude',
    'B': 'Biodata & Situational Judgement',
    'C': 'Competencies',
    'D': 'Development & 360',
    'E': 'Assessment Exercises',
    'K': 'Knowledge & Skills',
    'P': 'Personality & Behavior',
    'S': 'Simulations'
}

# File Paths
ASSESSMENTS_CSV = "assessments.csv"
TRAIN_CSV = "train.csv"
TEST_CSV = "test.csv"
PREDICTIONS_CSV = "predictions.csv"


# =============================================================================
# URL NORMALIZATION UTILITIES
# =============================================================================
# Train.csv uses URLs like: https://www.shl.com/solutions/products/product-catalog/view/xxx
# Assessments.csv uses URLs like: https://www.shl.com/products/product-catalog/view/xxx
# We need to normalize and map between them

def extract_url_slug(url: str) -> str:
    """Extract the assessment slug from URL (the part after /view/)"""
    if not url:
        return ""
    url = url.strip().rstrip('/')
    if '/view/' in url:
        return url.split('/view/')[-1].lower()
    return url.lower()


def normalize_url(url: str) -> str:
    """
    Normalize URL to canonical form used in assessments.csv
    Converts /solutions/products/ -> /products/
    """
    if not url:
        return url
    url = url.strip().rstrip('/')
    # Convert solutions path to standard path
    url = url.replace('/solutions/products/product-catalog/', '/products/product-catalog/')
    return url


def to_solutions_url(url: str) -> str:
    """
    Convert URL to solutions format used in train.csv
    Converts /products/ -> /solutions/products/
    """
    if not url:
        return url
    url = url.strip().rstrip('/')
    # Only convert if not already in solutions format
    if '/solutions/products/' not in url and '/products/product-catalog/' in url:
        url = url.replace('/products/product-catalog/', '/solutions/products/product-catalog/')
    return url


def urls_match(url1: str, url2: str) -> bool:
    """Check if two URLs refer to the same assessment (slug-based comparison)"""
    return extract_url_slug(url1) == extract_url_slug(url2)

