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
RETRIEVAL_K = 200  # Retrieve MANY candidates for maximum recall
SEARCH_MODE = "hybrid"  # Options: "keyword", "semantic", "hybrid"
FINAL_RECOMMENDATIONS = 50  # Return more results for higher recall (378 total assessments)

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

