import pandas as pd
from typing import List
from langchain.schema import Document
from config import ASSESSMENT_TYPES, extract_url_slug, normalize_url, to_solutions_url


class DataLoader:
    """Handles loading and processing of CSV data"""

    @staticmethod
    def load_assessments(csv_path: str) -> pd.DataFrame:
        """Load assessment catalog from CSV"""
        df = pd.read_csv(csv_path)

        required_cols = [
            "test_name",
            "test_type",
            "Description",
            "url",
        ]

        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in assessments CSV: {missing}")
        
        # Add normalized URL and slug for matching
        df['url_normalized'] = df['url'].apply(normalize_url)
        df['url_solutions'] = df['url'].apply(to_solutions_url)
        df['url_slug'] = df['url'].apply(extract_url_slug)

        return df

    @staticmethod
    def load_train_data(csv_path: str) -> pd.DataFrame:
        """
        Load training data (long format)

        Expected columns:
            Query | Assessment_url
        """
        df = pd.read_csv(csv_path)
        
        # Group URLs per query
        df_grouped = df.groupby("Query")["Assessment_url"].apply(lambda x: list(x.dropna())).reset_index()
        df_grouped.columns = ["query", "urls"]
        df_grouped = df_grouped[df_grouped["urls"].str.len() > 0]
        
        return df_grouped

    @staticmethod
    def load_test_data(csv_path: str) -> pd.DataFrame:
        """
        Load test queries only

        Expected column:
            Query
        """
        df = pd.read_csv(csv_path)
        df = df.rename(columns={"Query": "query"})
        
        # Remove empty and duplicate queries
        df = df.dropna(subset=["query"])
        df = df[df["query"].astype(str).str.strip() != ""]
        df = df.drop_duplicates(subset=["query"]).reset_index(drop=True)
        
        return df

    @staticmethod
    def prepare_documents(df: pd.DataFrame) -> List[Document]:
        """Convert assessment DataFrame to LangChain documents with ENRICHED content for better retrieval"""
        documents = []

        for idx, row in df.iterrows():
            # Expand test_type codes to full names
            test_types = [ASSESSMENT_TYPES.get(code, code) 
                            for code in row['test_type'] if code in ASSESSMENT_TYPES]
            
            # Extract test name parts for better keyword matching
            test_name = str(row['test_name'])
            description = str(row['Description'])
            job_levels = str(row.get('Job levels', '')) if pd.notna(row.get('Job levels')) else ''
            assessment_length = str(row.get('Assessment length', '')) if pd.notna(row.get('Assessment length')) else ''
            
            # Extract keywords from test name for better matching
            # E.g., "Core Java (Entry Level) (New)" -> java, entry level
            name_keywords = test_name.lower().replace('(', ' ').replace(')', ' ').replace('-', ' ')
            
            # HEAVILY ENRICHED content for better retrieval matching
            # Include keywords multiple times and in different forms
            content = f"""
{test_name}

{description}

Assessment Type: {', '.join(test_types)}
Job Levels: {job_levels}
Duration: {assessment_length}

Keywords: {name_keywords}
Test Name: {test_name}
Category Codes: {row['test_type']}
Full Category Names: {', '.join(test_types)}
Suitable For: {job_levels}

This assessment measures: {description[:200]}
            """.strip()
            
            # Store multiple URL formats for flexible matching
            # url: original from assessments.csv
            # url_normalized: canonical form 
            # url_solutions: train.csv format with /solutions/
            # url_slug: just the assessment identifier for matching
            metadata = {
                'url': row['url'],
                'url_normalized': row.get('url_normalized', normalize_url(row['url'])),
                'url_solutions': row.get('url_solutions', to_solutions_url(row['url'])),
                'url_slug': row.get('url_slug', extract_url_slug(row['url'])),
                'test_name': test_name,
                'test_type': row['test_type'],
                'job_levels': job_levels,
                'assessment_length': assessment_length
            }
            
            documents.append(Document(page_content=content, metadata=metadata))

        return documents

        return documents

        return documents


    @staticmethod
    def extract_expected_urls(row: pd.Series) -> List[str]:
        """Extract expected URLs from a training row"""
        return [
            str(url).strip()
            for url in row["urls"]
            if pd.notna(url) and str(url).strip()
        ]
